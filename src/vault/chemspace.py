"""
Homología (Levenshtein + Biopython), vecinos k-NN, UMAP/t-SNE/PCA, Kohonen SOM y KDE + Convex Hull.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.models import NeighborHit, PeptideRecord, UnexploredHotspot
from src.vault.store_duckdb import DEFAULT_KNN_FEATURES, _safe_float

logger = logging.getLogger(__name__)

# Intentar importar umap-learn opcional
try:
    import umap

    HAS_UMAP = True
except Exception:
    umap = None
    HAS_UMAP = False


def _create_umap_reducer(
    n_neighbors: int,
    min_dist: float,
    random_state: int,
) -> Any:
    """Instancia `umap.UMAP` fijando `compatibility_layout=True` cuando está disponible."""
    kwargs: Dict[str, Any] = {
        "n_components": 2,
        "n_neighbors": int(n_neighbors),
        "min_dist": float(min_dist),
        "random_state": int(random_state),
        "n_jobs": 1,
    }
    try:
        sig_params = inspect.signature(umap.UMAP.__init__).parameters
        if "compatibility_layout" in sig_params:
            kwargs["compatibility_layout"] = True
    except Exception:
        logger.debug("No se pudo inspeccionar signature de umap.UMAP", exc_info=True)
    return umap.UMAP(**kwargs)

# Intentar importar MiniSom para mapas autoorganizados de Kohonen
try:
    from minisom import MiniSom

    HAS_MINISOM = True
except Exception:
    MiniSom = None
    HAS_MINISOM = False


def compute_levenshtein_distance(seq1: str, seq2: str) -> int:
    """Calcula la distancia exacta de edición de Levenshtein entre dos secuencias de aminoácidos."""
    if seq1 == seq2:
        return 0
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


_GLOBAL_IDENTITY_ALIGNER = PairwiseAligner()
_GLOBAL_IDENTITY_ALIGNER.mode = "global"
_GLOBAL_IDENTITY_ALIGNER.match_score = 1.0
_GLOBAL_IDENTITY_ALIGNER.mismatch_score = 0.0
_GLOBAL_IDENTITY_ALIGNER.open_gap_score = -0.5
_GLOBAL_IDENTITY_ALIGNER.extend_gap_score = -0.2


def compute_pairwise_identity_pct(seq1: str, seq2: str) -> float:
    """Calcula el porcentaje exacto de identidad mediante Needleman-Wunsch (Biopython)."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 100.0
    alignment = _GLOBAL_IDENTITY_ALIGNER.align(seq1, seq2)[0]
    aligned_len = max(alignment.shape[1], max(len(seq1), len(seq2)))
    matches = 0
    for (s1, e1), (s2, e2) in zip(*alignment.aligned, strict=False):
        seg_len = min(e1 - s1, e2 - s2)
        for k in range(seg_len):
            if seq1[s1 + k] == seq2[s2 + k]:
                matches += 1
    pct = min(100.0, max(0.0, (matches / max(aligned_len, 1)) * 100.0))
    return round(pct, 1)


def find_nearest_neighbors(
    query_record: PeptideRecord,
    db_df: pd.DataFrame,
    k: int = 10,
    feature_cols: Optional[Sequence[str]] = None,
    metric: str = "euclidean",
) -> List[NeighborHit]:
    """Busca los k vecinos más cercanos usando NearestNeighbors con StandardScaler ajustado sobre `db_df`."""
    if db_df.empty:
        return []

    features = [c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns]
    if not features:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    q_flat = query_record.to_flat_dict()
    q_vec = np.array([[float(q_flat.get(col, 0.0)) for col in features]], dtype=float)
    db_mat = db_df[features].fillna(0.0).to_numpy(dtype=float)

    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)
    q_scaled = scaler.transform(q_vec)

    n_neighbors = min(max(1, k), len(db_df))
    nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nn_model.fit(db_scaled)
    distances, indices = nn_model.kneighbors(q_scaled)

    hits: List[NeighborHit] = []
    q_seq = query_record.canonical_sequence

    for dist_val, row_idx in zip(distances[0], indices[0], strict=False):
        row = db_df.iloc[int(row_idx)]
        db_seq = str(row["sequence"])
        lev = compute_levenshtein_distance(q_seq, db_seq)
        ident_pct = compute_pairwise_identity_pct(q_seq, db_seq)

        hits.append(
            NeighborHit(
                query_name=query_record.name,
                db_id=str(row["db_id"]),
                neighbor_name=str(row["name"]),
                sequence=db_seq,
                source_db=str(row["source_db"]),
                activity_category=str(row["activity_category"]),
                target_organisms=str(row.get("target_organisms", "")),
                descriptor_distance=round(float(dist_val), 3),
                sequence_identity_pct=ident_pct,
                levenshtein_distance=int(lev),
                mw=round(float(row["mw"]), 2),
                net_charge_ph7_4=round(float(row["net_charge_ph7_4"]), 2),
                mu_h=round(float(row["mu_h"]), 3),
                hydrophobic_ratio=round(float(row["hydrophobic_ratio"]), 3),
                aliphatic_index=round(float(row["aliphatic_index"]), 2),
                boman_index=round(float(row["boman_index"]), 2),
                reported_mic_um=_safe_float(row.get("reported_mic_um")),
                reported_ic50_um=_safe_float(row.get("reported_ic50_um")),
                reported_hc50_um=_safe_float(row.get("reported_hc50_um")),
            )
        )

    return hits


def _stratified_subsample_vault_df(
    db_df: pd.DataFrame,
    max_rows: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Muestrea estratificadamente `db_df` hasta `max_rows` priorizando registros con evidencia cuantitativa."""
    if db_df.empty or len(db_df) <= max_rows or max_rows <= 0:
        return db_df

    rng = np.random.default_rng(random_state)
    has_quant = pd.Series(False, index=db_df.index)
    for col in ("reported_mic_um", "reported_ic50_um", "reported_hc50_um"):
        if col in db_df.columns:
            has_quant = has_quant | db_df[col].notna()
    is_wetlab = (
        db_df["source_db"].astype(str).str.startswith("WetLab")
        if "source_db" in db_df.columns
        else pd.Series(False, index=db_df.index)
    )
    priority_mask = has_quant | is_wetlab

    priority_df = db_df.loc[priority_mask]
    rest_df = db_df.loc[~priority_mask]

    priority_cap = max(1, int(max_rows * 0.65))
    chosen_parts: List[pd.DataFrame] = []
    if len(priority_df) <= priority_cap:
        chosen_parts.append(priority_df)
        rem = max_rows - len(priority_df)
    else:
        idx_p = rng.choice(priority_df.index.to_numpy(), size=priority_cap, replace=False)
        chosen_parts.append(priority_df.loc[idx_p])
        rem = max_rows - priority_cap

    if rem > 0 and not rest_df.empty:
        if len(rest_df) <= rem:
            chosen_parts.append(rest_df)
        elif "activity_category" in rest_df.columns:
            counts = rest_df["activity_category"].value_counts()
            total_rest = float(len(rest_df))
            for cat, cnt in counts.items():
                take = max(1, int(round(rem * (float(cnt) / total_rest))))
                sub = rest_df[rest_df["activity_category"] == cat]
                take = min(take, len(sub))
                sel = rng.choice(sub.index.to_numpy(), size=take, replace=False)
                chosen_parts.append(sub.loc[sel])
        else:
            sel = rng.choice(rest_df.index.to_numpy(), size=rem, replace=False)
            chosen_parts.append(rest_df.loc[sel])

    out_df = pd.concat(chosen_parts, axis=0).drop_duplicates(subset=["entry_key"] if "entry_key" in db_df.columns else None)
    if len(out_df) > max_rows:
        out_df = out_df.sample(n=max_rows, random_state=random_state)
    return out_df.reset_index(drop=True)


def compute_2d_manifold_projection(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    method: str = "umap",
    random_state: int = 42,
    max_db_points: int = 1500,
) -> Tuple[pd.DataFrame, str]:
    """Proyecta conjuntamente `db_df` y `pool_records` en un mapa 2D continuo (UMAP / t-SNE / PCA)."""
    db_proj_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=random_state)
    features = [c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_proj_df.columns]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    rows: List[Dict[str, Any]] = []
    for _, r in db_proj_df.iterrows():
        entry_dict: Dict[str, Any] = {
            "id": str(r["db_id"]),
            "name": str(r["name"]),
            "sequence": str(r["sequence"]),
            "source_db": str(r["source_db"]),
            "activity_category": str(r["activity_category"]),
            "group_type": "Database",
            "is_pool": False,
        }
        for f in features:
            entry_dict[f] = float(r.get(f, 0.0))
        rows.append(entry_dict)

    for rec in pool_records:
        flat = rec.to_flat_dict()
        entry_dict = {
            "id": rec.id,
            "name": rec.name,
            "sequence": rec.canonical_sequence,
            "source_db": f"Pool ({rec.generation})",
            "activity_category": (
                "Candidato Viable (Pool)"
                if rec.functional.passes_exclusion_filters
                else "Candidato Excluido (Pool)"
            ),
            "group_type": "ActivePool",
            "is_pool": True,
        }
        for f in features:
            entry_dict[f] = float(flat.get(f, 0.0))
        rows.append(entry_dict)

    combined_df = pd.DataFrame(rows)
    if combined_df.empty:
        return combined_df, "None"

    n_db = len(db_proj_df)
    n_pool = len(pool_records)
    db_mat = combined_df.iloc[:n_db][features].fillna(0.0).to_numpy(dtype=float)
    pool_mat = combined_df.iloc[n_db:][features].fillna(0.0).to_numpy(dtype=float) if n_pool > 0 else np.empty((0, len(features)))

    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat) if n_db > 0 else np.empty((0, len(features)))
    pool_scaled = scaler.transform(pool_mat) if n_pool > 0 else np.empty((0, len(features)))

    req_method = method.strip().lower()
    used_method = "PCA (2D)"

    if req_method == "umap" and HAS_UMAP and umap is not None and n_db >= 6:
        reducer = _create_umap_reducer(
            n_neighbors=min(12, max(2, n_db - 1)),
            min_dist=0.2,
            random_state=random_state,
        )
        db_coords = reducer.fit_transform(db_scaled)
        coords = np.vstack([db_coords, reducer.transform(pool_scaled)]) if n_pool > 0 else db_coords
        used_method = "UMAP (DB-fit congelado + transform)"
    elif req_method in ("umap", "tsne") and len(combined_df) >= 6:
        mat_scaled = np.vstack([db_scaled, pool_scaled]) if n_pool > 0 else db_scaled
        perplexity = min(15.0, max(2.0, float(len(combined_df) - 1) / 3.0))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        coords = tsne.fit_transform(mat_scaled)
        used_method = (
            "t-SNE Conjunto (Respaldo de UMAP)"
            if req_method == "umap"
            else "t-SNE (Proyección Conjunta)"
        )
    else:
        pca = PCA(n_components=2, random_state=random_state)
        db_coords = pca.fit_transform(db_scaled)
        coords = np.vstack([db_coords, pca.transform(pool_scaled)]) if n_pool > 0 else db_coords
        var_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)
        used_method = f"PCA DB-fit ({var_pct:.1f}% varianza explicada)"

    combined_df["proj_x"] = np.round(coords[:, 0], 3)
    combined_df["proj_y"] = np.round(coords[:, 1], 3)
    return combined_df, used_method


def _train_som_weights(
    db_scaled: np.ndarray,
    nx: int,
    ny: int,
    num_iterations: int,
    random_seed: int,
) -> Tuple[np.ndarray, Any]:
    n_feat = db_scaled.shape[1]
    if HAS_MINISOM and MiniSom is not None and len(db_scaled) >= 4:
        som = MiniSom(
            x=nx, y=ny, input_len=n_feat, sigma=1.2, learning_rate=0.45, random_seed=random_seed
        )
        som.pca_weights_init(db_scaled)
        som.train_random(db_scaled, num_iteration=num_iterations)
        weights_scaled = som.get_weights()

        def _get_som_bmu(vec_s: np.ndarray) -> Tuple[int, int]:
            w = som.winner(vec_s)
            return int(w[0]), int(w[1])

        return weights_scaled, _get_som_bmu

    pca = PCA(n_components=2, random_state=random_seed)
    pts = pca.fit_transform(db_scaled)
    x_bins = np.linspace(pts[:, 0].min() - 0.5, pts[:, 0].max() + 0.5, nx)
    y_bins = np.linspace(pts[:, 1].min() - 0.5, pts[:, 1].max() + 0.5, ny)
    weights_scaled = np.zeros((nx, ny, n_feat), dtype=float)
    for ix in range(nx):
        for iy in range(ny):
            weights_scaled[ix, iy, :] = pca.inverse_transform(np.array([[x_bins[ix], y_bins[iy]]]))[0]

    def _get_pca_bmu(vec_s: np.ndarray) -> Tuple[int, int]:
        diffs = np.linalg.norm(weights_scaled - vec_s, axis=2)
        idx = np.unravel_index(np.argmin(diffs), (nx, ny))
        return int(idx[0]), int(idx[1])

    return weights_scaled, _get_pca_bmu


def _som_target_profile(targeting_mode: str) -> Tuple[Dict[str, float], float, float, float]:
    if targeting_mode == "AMP_FOCUSED":
        return {"Dual AMP+ACP": 0.95, "AMP": 1.0, "ACP": 0.45, "Hemolytic/Toxic": -0.75}, 5.8, 4.8, 0.44
    if targeting_mode == "ACP_FOCUSED":
        return {"Dual AMP+ACP": 0.95, "ACP": 1.0, "AMP": 0.45, "Hemolytic/Toxic": -0.75}, 6.8, 4.5, 0.45
    return {"Dual AMP+ACP": 1.0, "ACP": 0.85, "AMP": 0.70, "Hemolytic/Toxic": -0.70}, 6.5, 5.0, 0.45


def _score_som_evidence_row(row_db: pd.Series, cat_weight_map: Dict[str, float]) -> float:
    ev_score = cat_weight_map.get(str(row_db["activity_category"]), 0.5)
    mic = _safe_float(row_db.get("reported_mic_um"))
    ic50 = _safe_float(row_db.get("reported_ic50_um"))
    hc50 = _safe_float(row_db.get("reported_hc50_um"))
    if mic is not None and mic <= 10.0:
        ev_score += 0.15
    if ic50 is not None and ic50 <= 15.0:
        ev_score += 0.15
    if hc50 is not None:
        ev_score += 0.15 if hc50 >= 120.0 else (-0.35 if hc50 < 60.0 else 0.0)
    return float(np.clip(ev_score, -1.0, 1.3))


def _compute_som_hotspots(
    weights_real: np.ndarray,
    occupancy_grid: np.ndarray,
    cat_score_accum: np.ndarray,
    node_peptides: Dict[Tuple[int, int], List[str]],
    features: Sequence[str],
    nx: int,
    ny: int,
    target_charge: float,
    charge_span: float,
    target_hr: float,
    targeting_mode: str,
    sparse_db_warning: bool,
) -> Tuple[np.ndarray, List[UnexploredHotspot]]:
    potential_grid = np.zeros((nx, ny), dtype=float)
    hotspots: List[UnexploredHotspot] = []

    for ix in range(nx):
        for iy in range(ny):
            real_vec = weights_real[ix, iy]
            desc_map = {features[i]: round(float(real_vec[i]), 3) for i in range(len(features))}
            charge = desc_map.get("net_charge_ph7_4", 6.0)
            mu_h = desc_map.get("mu_h", 0.60)
            hr = desc_map.get("hydrophobic_ratio", 0.45)

            intrinsic_potential = (
                0.38 * max(0.0, 1.0 - abs(charge - target_charge) / charge_span)
                + 0.34 * min(1.0, max(0.0, (mu_h - 0.25) / 0.50))
                + 0.28 * max(0.0, 1.0 - abs(hr - target_hr) / 0.24)
            )
            neighbor_bonus, n_count, nearest_names = 0.0, 0, []
            for nix in range(max(0, ix - 1), min(nx, ix + 2)):
                for niy in range(max(0, iy - 1), min(ny, iy + 2)):
                    occ = occupancy_grid[nix, niy]
                    if occ > 0:
                        neighbor_bonus += cat_score_accum[nix, niy] / occ
                        n_count += 1
                        nearest_names.extend(node_peptides[(nix, niy)][:2])
            if n_count > 0:
                neighbor_bonus /= n_count

            combined_pot = float(np.clip(0.55 * intrinsic_potential + 0.45 * max(0.0, neighbor_bonus), 0.0, 1.0))
            potential_grid[ix, iy] = round(combined_pot, 3)

            occ_here = int(occupancy_grid[ix, iy])
            if occ_here <= 1 and n_count >= 1 and combined_pot >= 0.52 and 3.0 <= charge <= 10.0 and mu_h >= 0.42:
                caveat = " [Nota: DB pequeña — validar contra vecindario]" if sparse_db_warning else ""
                rationale = (
                    f"Neurona SOM ({ix},{iy}) subexplorada (ocupación={occ_here}, vecinos={n_count}) "
                    f"[{targeting_mode}]: Carga~{charge:+.2f}, μH~{mu_h:.2f}, HR~{hr:.2f}, "
                    f"Alifático~{desc_map.get('aliphatic_index', 95.0):.1f}, "
                    f"Boman~{desc_map.get('boman_index', 0.3):.2f}.{caveat}"
                )
                hotspots.append(
                    UnexploredHotspot(
                        hotspot_id=f"HS-{ix}{iy}",
                        som_node=(ix, iy),
                        proj_x=float(ix),
                        proj_y=float(iy),
                        occupancy_count=occ_here,
                        potential_score=round(combined_pot, 3),
                        target_descriptors=desc_map,
                        nearest_known_peptides=list(dict.fromkeys(nearest_names))[:4],
                        rationale=rationale,
                    )
                )
    hotspots.sort(key=lambda h: (-h.potential_score, h.occupancy_count))
    return potential_grid, hotspots[:8]


def compute_som_grid_analysis(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    grid_size: Tuple[int, int] = (6, 6),
    num_iterations: int = 350,
    random_seed: int = 42,
    targeting_mode: str = "MIXED_DUAL",
    max_db_points: int = 1500,
    random_state: Optional[int] = None,
) -> Dict[str, Any]:
    """Entrena un Mapa Autoorganizado de Kohonen (MiniSom) sobre descriptores M1 estandarizados."""
    eff_seed = int(random_state if random_state is not None else random_seed)
    db_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=eff_seed)
    features = [c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    nx, ny = grid_size
    db_mat = db_df[features].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)
    weights_scaled, get_bmu = _train_som_weights(db_scaled, nx, ny, num_iterations, eff_seed)

    occupancy_grid = np.zeros((nx, ny), dtype=int)
    cat_score_accum = np.zeros((nx, ny), dtype=float)
    node_peptides: Dict[Tuple[int, int], List[str]] = {(ix, iy): [] for ix in range(nx) for iy in range(ny)}
    cat_weight_map, target_charge, charge_span, target_hr = _som_target_profile(targeting_mode)

    for idx, vec_s in enumerate(db_scaled):
        bmu = get_bmu(vec_s)
        occupancy_grid[bmu[0], bmu[1]] += 1
        row_db = db_df.iloc[idx]
        cat_score_accum[bmu[0], bmu[1]] += _score_som_evidence_row(row_db, cat_weight_map)
        node_peptides[bmu].append(str(row_db["name"]))

    pool_bmus: List[Dict[str, Any]] = []
    for rec in pool_records:
        flat = rec.to_flat_dict()
        vec = np.array([[float(flat.get(f, 0.0)) for f in features]], dtype=float)
        bmu = get_bmu(scaler.transform(vec)[0])
        pool_bmus.append(
            {
                "id": rec.id,
                "name": rec.name,
                "bmu_x": bmu[0],
                "bmu_y": bmu[1],
                "passes_filters": rec.functional.passes_exclusion_filters,
            }
        )

    weights_real = scaler.inverse_transform(weights_scaled.reshape(-1, len(features))).reshape(nx, ny, len(features))
    sparse_db_warning = len(db_df) < (nx * ny * 3)
    potential_grid, hotspots = _compute_som_hotspots(
        weights_real,
        occupancy_grid,
        cat_score_accum,
        node_peptides,
        features,
        nx,
        ny,
        target_charge,
        charge_span,
        target_hr,
        targeting_mode,
        sparse_db_warning,
    )

    return {
        "grid_size": grid_size,
        "features": features,
        "occupancy_grid": occupancy_grid,
        "potential_grid": potential_grid,
        "weights_real": weights_real,
        "node_peptides": node_peptides,
        "pool_bmus": pool_bmus,
        "hotspots": hotspots,
        "sparse_db_warning": sparse_db_warning,
        "targeting_mode": targeting_mode,
    }


def _compute_experimental_evidence_weight(
    row: pd.Series,
    targeting_mode: str = "MIXED_DUAL",
) -> float:
    """Calcula un peso de evidencia experimental real en [-1.0, 1.35]."""
    if targeting_mode in ("AMP_FOCUSED", "ACP_FOCUSED"):
        cat_map = {
            "Dual AMP+ACP": 0.95,
            "AMP": 1.00 if targeting_mode == "AMP_FOCUSED" else 0.45,
            "ACP": 0.45 if targeting_mode == "AMP_FOCUSED" else 1.00,
            "Hemolytic/Toxic": -0.80,
        }
    else:
        cat_map = {"Dual AMP+ACP": 1.00, "ACP": 0.85, "AMP": 0.72, "Hemolytic/Toxic": -0.75}

    score = float(cat_map.get(str(row.get("activity_category", "AMP")), 0.50))
    mic = _safe_float(row.get("reported_mic_um"))
    ic50 = _safe_float(row.get("reported_ic50_um"))
    hc50 = _safe_float(row.get("reported_hc50_um"))

    if mic is not None:
        if mic <= 8.0:
            score += 0.18
        elif mic <= 25.0:
            score += 0.08
        elif mic > 100.0:
            score -= 0.15
    if ic50 is not None:
        if ic50 <= 15.0:
            score += 0.18
        elif ic50 <= 40.0:
            score += 0.08
        elif ic50 > 120.0:
            score -= 0.15
    if hc50 is not None:
        if hc50 >= 120.0:
            score += 0.20
        elif hc50 < 60.0:
            score -= 0.40

    return float(np.clip(score, -1.0, 1.35))


def _prepare_kde_feature_matrices(
    db_df: pd.DataFrame,
    pool_valid: Sequence[PeptideRecord],
    features: Sequence[str],
    use_plm_embeddings: bool,
    engine: Optional[Any],
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, str]:
    db_phys = db_df[list(features)].fillna(0.0).to_numpy(dtype=float)
    if pool_valid:
        pool_flats = [r.to_flat_dict() for r in pool_valid]
        pool_phys = np.array([[float(fl.get(f, 0.0)) for f in features] for fl in pool_flats], dtype=float)
    else:
        pool_phys = np.empty((0, len(features)), dtype=float)

    if not use_plm_embeddings:
        return db_phys, db_phys, pool_phys, False, ""

    try:
        from src.embeddings_plm import get_default_plm_engine

        plm_eng = engine or get_default_plm_engine()
        db_emb, backend_lbl = plm_eng.embed_sequences([str(s) for s in db_df["sequence"].tolist()])
        n_pca_plm = max(2, min(16, db_emb.shape[0] - 2, db_emb.shape[1]))
        plm_pca = PCA(n_components=n_pca_plm, random_state=random_state)
        db_mat = np.hstack([db_phys, plm_pca.fit_transform(db_emb)])
        if pool_valid:
            pool_emb, _ = plm_eng.embed_sequences([r.canonical_sequence for r in pool_valid])
            pool_mat = np.hstack([pool_phys, plm_pca.transform(pool_emb)])
        else:
            pool_mat = np.empty((0, db_mat.shape[1]), dtype=float)
        return db_phys, db_mat, pool_mat, True, f" + {backend_lbl}"
    except Exception:
        logger.debug("PLM embeddings unavailable for KDE hotspots; using physchem only", exc_info=True)
        return db_phys, db_phys, pool_phys, False, ""


def _project_kde_2d_coords(
    db_mat: np.ndarray,
    pool_mat: np.ndarray,
    method: str,
    plm_label: str,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    scaler = StandardScaler()
    db_scaled = scaler.fit_transform(db_mat)
    pool_scaled = scaler.transform(pool_mat) if len(pool_mat) > 0 else np.empty((0, db_scaled.shape[1]))

    if method.strip().lower() == "umap" and HAS_UMAP and umap is not None and len(db_scaled) >= 8:
        reducer = _create_umap_reducer(
            n_neighbors=min(15, max(4, len(db_scaled) // 4)),
            min_dist=0.22,
            random_state=random_state,
        )
        db_coords = reducer.fit_transform(db_scaled)
        pool_coords = reducer.transform(pool_scaled) if len(pool_scaled) > 0 else np.empty((0, 2))
        return db_coords, pool_coords, f"UMAP DB-fit{plm_label} + KDE/ConvexHull"

    pca2 = PCA(n_components=2, random_state=random_state)
    db_coords = pca2.fit_transform(db_scaled)
    pool_coords = pca2.transform(pool_scaled) if len(pool_scaled) > 0 else np.empty((0, 2))
    var_pct = float(np.sum(pca2.explained_variance_ratio_) * 100.0)
    return db_coords, pool_coords, f"PCA DB-fit ({var_pct:.1f}% var){plm_label} + KDE/ConvexHull"


def _build_kde_proj_df(
    db_df: pd.DataFrame,
    pool_valid: Sequence[PeptideRecord],
    features: Sequence[str],
    db_coords: np.ndarray,
    pool_coords: np.ndarray,
    targeting_mode: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    db_rows: List[Dict[str, Any]] = []
    ev_weights = np.zeros(len(db_df), dtype=float)
    for idx, (_, row) in enumerate(db_df.iterrows()):
        ev_w = _compute_experimental_evidence_weight(row, targeting_mode=targeting_mode)
        ev_weights[idx] = ev_w
        entry = {
            "id": str(row["db_id"]),
            "name": str(row["name"]),
            "sequence": str(row["sequence"]),
            "source_db": str(row["source_db"]),
            "activity_category": str(row["activity_category"]),
            "is_pool": False,
            "evidence_weight": round(ev_w, 3),
            "proj_x": round(float(db_coords[idx, 0]), 4),
            "proj_y": round(float(db_coords[idx, 1]), 4),
        }
        for col in features:
            entry[col] = float(row.get(col, 0.0))
        db_rows.append(entry)

    pool_rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(pool_valid):
        fl = rec.to_flat_dict()
        entry = {
            "id": rec.id,
            "name": rec.name,
            "sequence": rec.canonical_sequence,
            "source_db": f"Pool (Gen_{rec.generation})",
            "activity_category": (
                "Pool Activo (Viable)" if rec.functional.passes_exclusion_filters else "Pool Activo (Excluido)"
            ),
            "is_pool": True,
            "evidence_weight": float(rec.functional.desirability_score),
            "proj_x": round(float(pool_coords[idx, 0]), 4),
            "proj_y": round(float(pool_coords[idx, 1]), 4),
        }
        for col in features:
            entry[col] = float(fl.get(col, 0.0))
        pool_rows.append(entry)
    return pd.DataFrame(db_rows + pool_rows), ev_weights


def _select_kde_hotspots_from_candidates(
    candidates: Sequence[Tuple[float, int, np.ndarray, np.ndarray]],
    grid_pts: np.ndarray,
    db_phys: np.ndarray,
    db_df: pd.DataFrame,
    features: Sequence[str],
    dens_flat: np.ndarray,
    support_radius: float,
    median_knn_dist: float,
    res: int,
    max_hotspots: int,
    targeting_mode: str,
) -> List[UnexploredHotspot]:
    min_sep = max(0.20, 0.65 * median_knn_dist)
    selected_coords: List[np.ndarray] = []
    hotspots: List[UnexploredHotspot] = []
    db_names_arr = db_df["name"].astype(str).tolist()

    for pot, gi, dists, idxs in candidates:
        pt = grid_pts[gi]
        if any(float(np.linalg.norm(pt - prev)) < min_sep for prev in selected_coords):
            continue
        w_idw = 1.0 / (dists + 1e-3)
        w_idw = w_idw / float(np.sum(w_idw))
        interp_vec = np.sum(w_idw[:, None] * db_phys[idxs], axis=0)
        desc_map = {features[j]: round(float(interp_vec[j]), 3) for j in range(len(features))}

        charge = desc_map.get("net_charge_ph7_4", 6.0)
        mu_h = desc_map.get("mu_h", 0.60)
        if not (2.0 <= charge <= 11.0 and mu_h >= 0.32):
            continue

        selected_coords.append(pt)
        nearest_names = [db_names_arr[int(k)] for k in idxs[:4]]
        row_g, col_g = divmod(gi, res)
        hotspots.append(
            UnexploredHotspot(
                hotspot_id=f"KDE-{len(hotspots) + 1:02d}",
                som_node=(int(col_g), int(row_g)),
                proj_x=round(float(pt[0]), 3),
                proj_y=round(float(pt[1]), 3),
                occupancy_count=0,
                potential_score=round(float(pot), 3),
                target_descriptors=desc_map,
                nearest_known_peptides=list(dict.fromkeys(nearest_names))[:4],
                rationale=(
                    f"Bolsillo KDE dentro del Convex Hull (densidad={float(dens_flat[gi]):.2f}, "
                    f"soporte AD={int(np.sum(dists <= support_radius))} vecinos reales) "
                    f"[{targeting_mode}]: Carga~{charge:+.2f}, μH~{mu_h:.2f}, HR~{desc_map.get('hydrophobic_ratio', 0.45):.2f}, "
                    f"Alifático~{desc_map.get('aliphatic_index', 95.0):.1f}, Boman~{desc_map.get('boman_index', 0.30):.2f}."
                ),
            )
        )
        if len(hotspots) >= max_hotspots:
            break
    return hotspots


def compute_kde_embedding_hotspots(
    db_df: pd.DataFrame,
    pool_records: Sequence[PeptideRecord],
    method: str = "umap",
    feature_cols: Optional[Sequence[str]] = None,
    use_plm_embeddings: bool = False,
    engine: Optional[Any] = None,
    targeting_mode: str = "MIXED_DUAL",
    grid_resolution: int = 32,
    min_neighbors: int = 3,
    max_hotspots: int = 8,
    random_state: int = 42,
    max_db_points: int = 1500,
) -> Dict[str, Any]:
    """Estimación continua KDE + Convex Hull (AD) sobre proyección UMAP/PCA."""
    db_df = _stratified_subsample_vault_df(db_df, max_rows=max_db_points, random_state=random_state)
    features = [c for c in (feature_cols or DEFAULT_KNN_FEATURES) if c in db_df.columns]
    if len(features) < 2:
        features = ["net_charge_ph7_4", "mu_h", "hydrophobic_ratio", "aliphatic_index"]

    if db_df.empty or len(db_df) < 4:
        return {
            "proj_df": pd.DataFrame(),
            "method_label": "Sin datos suficientes (n < 4)",
            "grid_x": np.array([]),
            "grid_y": np.array([]),
            "density_grid": np.array([[]]),
            "potential_grid": np.array([[]]),
            "hull_mask": np.array([[]], dtype=bool),
            "hull_xy": np.empty((0, 2)),
            "hotspots": [],
            "features": features,
            "targeting_mode": targeting_mode,
            "used_plm": False,
        }

    pool_valid = [r for r in pool_records if r.canonical_sequence]
    db_phys, db_mat, pool_mat, used_plm, plm_label = _prepare_kde_feature_matrices(
        db_df, pool_valid, features, use_plm_embeddings, engine, random_state
    )
    db_coords, pool_coords, method_label = _project_kde_2d_coords(
        db_mat, pool_mat, method, plm_label, random_state
    )
    proj_df, ev_weights = _build_kde_proj_df(
        db_df, pool_valid, features, db_coords, pool_coords, targeting_mode
    )

    pts_2d = np.asarray(db_coords, dtype=float)
    pts_jitter = pts_2d + np.random.default_rng(random_state).normal(0.0, 1e-6, size=pts_2d.shape)
    hull_xy = np.empty((0, 2), dtype=float)
    delaunay: Optional[Delaunay] = None
    try:
        hull = ConvexHull(pts_jitter)
        hull_verts = pts_2d[hull.vertices]
        hull_xy = np.vstack([hull_verts, hull_verts[0]])
        delaunay = Delaunay(pts_jitter[hull.vertices])
    except Exception:
        logger.debug("ConvexHull failed on 2D projection; skipping AD boundary", exc_info=True)

    res = max(12, int(grid_resolution))
    pad_x = max(0.15, 0.08 * float(pts_2d[:, 0].max() - pts_2d[:, 0].min()))
    pad_y = max(0.15, 0.08 * float(pts_2d[:, 1].max() - pts_2d[:, 1].min()))
    gx = np.linspace(float(pts_2d[:, 0].min()) - pad_x, float(pts_2d[:, 0].max()) + pad_x, res)
    gy = np.linspace(float(pts_2d[:, 1].min()) - pad_y, float(pts_2d[:, 1].max()) + pad_y, res)
    xx, yy = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    in_hull = (delaunay.find_simplex(grid_pts) >= 0).reshape(xx.shape) if delaunay is not None else np.ones(xx.shape, dtype=bool)

    try:
        raw_dens = gaussian_kde(pts_jitter.T)(grid_pts.T).reshape(xx.shape)
    except Exception:
        logger.debug("Gaussian KDE failed; using zero density grid", exc_info=True)
        raw_dens = np.zeros(xx.shape, dtype=float)

    dens_in = raw_dens[in_hull]
    d_max = float(np.max(dens_in)) if dens_in.size > 0 and float(np.max(dens_in)) > 0 else 1.0
    density_norm = np.clip(raw_dens / d_max, 0.0, 1.0)

    k_eff = min(max(3, int(min_neighbors)), len(pts_2d))
    nn_2d = NearestNeighbors(n_neighbors=min(max(5, k_eff + 1), len(pts_2d)), metric="euclidean").fit(pts_2d)
    db_self_d, _ = nn_2d.kneighbors(pts_2d, n_neighbors=min(k_eff + 1, len(pts_2d)))
    median_knn_dist = float(np.median(db_self_d[:, -1])) if db_self_d.shape[1] > 1 else 1.0
    support_radius = max(0.25, 2.25 * median_knn_dist)

    grid_dists, grid_idxs = nn_2d.kneighbors(grid_pts, n_neighbors=min(max(5, k_eff), len(pts_2d)))
    potential_flat = np.full(grid_pts.shape[0], np.nan, dtype=float)
    candidates: List[Tuple[float, int, np.ndarray, np.ndarray]] = []
    in_hull_flat, dens_flat = in_hull.ravel(), density_norm.ravel()

    for gi in range(grid_pts.shape[0]):
        if not in_hull_flat[gi]:
            continue
        dists, idxs = grid_dists[gi], grid_idxs[gi]
        if int(np.sum(dists <= support_radius)) < min_neighbors:
            potential_flat[gi] = 0.0
            continue
        w_idw = 1.0 / (dists + 1e-3)
        w_idw /= float(np.sum(w_idw))
        local_ev = float(np.sum(w_idw * ev_weights[idxs]))
        ev_norm = float(np.clip((local_ev + 0.4) / 1.6, 0.0, 1.0))
        min_d_ratio = float(min(1.0, dists[0] / max(0.15, 0.55 * median_knn_dist)))
        sparsity = float(np.clip(1.0 - dens_flat[gi], 0.0, 1.0))
        pot = float(np.clip(0.40 * sparsity + 0.15 * min_d_ratio + 0.45 * ev_norm, 0.0, 1.0))
        if local_ev <= 0.15:
            pot *= 0.35
        potential_flat[gi] = round(pot, 4)
        if pot >= 0.50 and dens_flat[gi] <= 0.65 and dists[0] >= 0.18 * median_knn_dist:
            candidates.append((pot, gi, dists, idxs))

    candidates.sort(key=lambda t: -t[0])
    hotspots = _select_kde_hotspots_from_candidates(
        candidates, grid_pts, db_phys, db_df, features, dens_flat, support_radius, median_knn_dist, res, max_hotspots, targeting_mode
    )

    return {
        "proj_df": proj_df,
        "method_label": method_label,
        "grid_x": gx,
        "grid_y": gy,
        "density_grid": np.where(in_hull, np.round(density_norm, 4), np.nan),
        "potential_grid": potential_flat.reshape(xx.shape),
        "hull_mask": in_hull,
        "hull_xy": hull_xy,
        "hotspots": hotspots,
        "features": features,
        "targeting_mode": targeting_mode,
        "used_plm": used_plm,
        "support_radius": round(float(support_radius), 4),
    }
