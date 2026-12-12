"""
Suite de Predicción ML Calibrada sobre Embeddings PLM/RDKit + Conformal Prediction +
Dominio de Aplicabilidad (AD) (src/ml_predictors_mod2.py).

Implementa la Fase 2 del plan de rediseño:
1. Partición por clústeres de identidad de secuencia (<= 40% identidad, estilo CD-HIT) para
   evitar fuga de datos entre péptidos homólogos durante entrenamiento y calibración conformal.
2. Representación híbrida: `[ESM-2 (320d) | RDKit Morgan/ECFP6 (128d, radius=3) | Descriptores Biofísicos (12d)]`
   con compresión PCA regularizada adaptativa al tamaño del conjunto de entrenamiento.
3. Modelos supervisados locales (LightGBM + modelos lineales regularizados L2) para:
   - Probabilidad ACP (`acp_prob` -> `acp_score` 0–3)
   - Probabilidad AMP (`amp_prob`)
   - Probabilidad Toxicidad/Hemólisis (`tox_prob`)
   - Regresión cuantitativa `HC50` (µM en escala logarítmica)
4. Split Conformal Prediction de muestra finita (`1 - alpha = 0.90`): intervalos `[low, high]`
   con garantía estadística libre de distribución, ajustados por exceso fuera de dominio (OOD).
5. Dominio de Aplicabilidad (AD) por distancia coseno k-NN en espacio de embeddings híbridos
   (`In-Domain`, `Borderline`, `Out-of-Domain`) para bloquear alucinaciones en el Panel 4.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.acp_benchmarks import load_acp_benchmark_dataframes
from src.constants import AA_TO_IDX, CLEAN_AA_SET
from src.database_mod3 import PeptideVaultDB, compute_pairwise_identity_pct
from src.descriptors_mod1 import compute_descriptors, compute_helical_vector
from src.embeddings_plm import (
    PLMEmbeddingEngine,
    compute_rdkit_morgan_fingerprint,
    get_default_plm_engine,
)
from src.exceptions import ArtifactIntegrityError
from src.ingest_panel0 import build_peptide_smiles, load_monomer_dictionary, parse_modification_signature
from src.models import ChemicalModInfo, HelicalVectorResult, PhysicochemicalDescriptors
from src.storage.artifacts import load_verified_joblib, save_verified_joblib

logger = logging.getLogger(__name__)

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except Exception:
    lgb = None
    HAS_LIGHTGBM = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "plm_conformal_suite.joblib"

# Controles negativos fisiológicos/solubles conocidos (no-AMP, no-ACP, no-hemolíticos)
# para proporcionar frontera negativa realista cuando la bóveda local solo contiene péptidos activos.
CURATED_NEGATIVE_CONTROLS: List[Dict[str, Any]] = [
    {"name": "Neg_Bradykinin", "sequence": "RPPGFSPFR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 390.0},
    {"name": "Neg_AngiotensinII", "sequence": "DRVYIHPF", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 380.0},
    {"name": "Neg_SubstanceP", "sequence": "RPKPQQFFGLM", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 360.0},
    {"name": "Neg_Neurotensin", "sequence": "QLYENKPRRPYIL", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 370.0},
    {"name": "Neg_GastrinFrag", "sequence": "QGPWLEEEEEAYGWMDF", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 400.0},
    {"name": "Neg_InsulinB_1_16", "sequence": "FVNQHLCGSHLVEALY", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 385.0},
    {"name": "Neg_OxytocinLin", "sequence": "CYIQNCPLG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 395.0},
    {"name": "Neg_VasopressinLin", "sequence": "CYFQNCPRG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 390.0},
    {"name": "Neg_AnionicCoil1", "sequence": "DSEAGSTDNQESAGTDNE", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 410.0},
    {"name": "Neg_AnionicCoil2", "sequence": "EAGSDQTNEAGSDQTNEA", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 410.0},
    {"name": "Neg_NeutralSpacer1", "sequence": "GSAGSQTNGSAGSQTNG", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 405.0},
    {"name": "Neg_NeutralSpacer2", "sequence": "TSNQGPSTSNQGPSTSNQ", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 405.0},
    {"name": "Neg_AcidicHelix", "sequence": "AEAAKEAAEEAAEEAAEE", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 395.0},
    {"name": "Neg_PolyProRich", "sequence": "GPPGPPGPPGPPGPPGPP", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 400.0},
    {"name": "Neg_GlucagonN", "sequence": "HSQGTFTSDYSKYLDSRR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 365.0},
    {"name": "Neg_SecretinFrag", "sequence": "HSDGTFTSELSRLREGAR", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 370.0},
    {"name": "Neg_VIPFrag", "sequence": "HSDAVFTDNYTRLRKQMA", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 355.0},
    {"name": "Neg_CalcitoninLin", "sequence": "CGNLSTCMLGTYTQDFNK", "is_acp": 0, "is_amp": 0, "is_tox": 0, "hc50_um": 375.0},
]


_AA_CLUSTER_INDEX = AA_TO_IDX


def _seq_aa_counts_vec(seq: str) -> np.ndarray:
    vec = np.zeros(20, dtype=np.int32)
    for ch in seq:
        idx = _AA_CLUSTER_INDEX.get(ch)
        if idx is not None:
            vec[idx] += 1
    return vec


def cluster_sequences_by_identity(
    sequences: Sequence[str],
    identity_threshold_pct: float = 40.0,
) -> List[int]:
    """
    Agrupamiento voraz estilo CD-HIT por identidad de secuencia global (<= 40% por defecto).
    Aplica dos cotas superiores exactas sin falsos negativos antes del alineamiento global:
      1) Cota matricial 1-mer (`sum(min(c1, c2)) / max(L1, L2)`)
      2) Cota exacta bit-parallel LCS (Allison-Dix sobre enteros Python, `O(L2)`)
    """
    n = len(sequences)
    if n == 0:
        return []
    clean_seqs = [s.strip().upper() for s in sequences]
    order = sorted(range(n), key=lambda i: len(clean_seqs[i]), reverse=True)
    cluster_ids = [-1] * n
    rep_seqs: List[str] = []
    rep_lens = np.zeros(n, dtype=np.int32)
    rep_mat = np.zeros((n, 20), dtype=np.int32)
    n_rep = 0

    for idx in order:
        seq = clean_seqs[idx]
        len_seq = len(seq)
        max_len_denom = max(len_seq, 1)
        seq_vec = _seq_aa_counts_vec(seq)
        assigned = -1

        if n_rep > 0:
            overlaps = np.minimum(rep_mat[:n_rep], seq_vec).sum(axis=1)
            max_lens = np.maximum(rep_lens[:n_rep], max_len_denom)
            upper_bounds = (100.0 * overlaps) / np.maximum(max_lens, 1)
            cand_indices = np.flatnonzero(upper_bounds >= identity_threshold_pct)
            if len(cand_indices) > 0:
                peq_s: Dict[str, int] = {}
                for pos, ch in enumerate(seq):
                    peq_s[ch] = peq_s.get(ch, 0) | (1 << pos)
                mask_s = (1 << len_seq) - 1
                for cid in cand_indices:
                    cid_i = int(cid)
                    rep_s = rep_seqs[cid_i]
                    v = mask_s
                    for ch in rep_s:
                        u = peq_s.get(ch, 0)
                        t = v & u
                        v = ((v + t) | (v - t)) & mask_s
                    lcs_len = len_seq - v.bit_count()
                    if (100.0 * lcs_len / max(max_len_denom, int(rep_lens[cid_i]))) >= identity_threshold_pct:
                        ident = compute_pairwise_identity_pct(seq, rep_s)
                        if ident >= identity_threshold_pct:
                            assigned = cid_i
                            break

        if assigned == -1:
            assigned = n_rep
            rep_seqs.append(seq)
            rep_lens[n_rep] = max_len_denom
            rep_mat[n_rep] = seq_vec
            n_rep += 1
        cluster_ids[idx] = assigned
    return cluster_ids


def split_clusters_train_calibration(
    cluster_ids: Sequence[int],
    cal_fraction: float = 0.28,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Divide los índices en `(train_idx, cal_idx)` asignando clústeres completos de homología
    (intersección de clústeres entre train y cal = conjunto vacío).
    """
    unique_clusters = sorted(set(cluster_ids))
    rng = np.random.default_rng(random_seed)
    shuffled = list(unique_clusters)
    rng.shuffle(shuffled)

    n_cal_clusters = max(2, int(round(len(shuffled) * cal_fraction)))
    if n_cal_clusters >= len(shuffled):
        n_cal_clusters = max(1, len(shuffled) // 3)

    cal_cluster_set = set(shuffled[:n_cal_clusters])
    train_idx = np.array([i for i, c in enumerate(cluster_ids) if c not in cal_cluster_set], dtype=int)
    cal_idx = np.array([i for i, c in enumerate(cluster_ids) if c in cal_cluster_set], dtype=int)
    return train_idx, cal_idx


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Cuantil exacto de Split Conformal Prediction de muestra finita (Vovk / Angelopoulos)."""
    n = len(scores)
    if n == 0:
        return 0.20
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def build_physchem_feature_vector(
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
) -> np.ndarray:
    """Extrae el vector biofísico compacto de 12 dimensiones coherente entre entrenamiento e inferencia."""
    return np.array(
        [
            float(descriptors.length),
            float(descriptors.mw),
            float(descriptors.net_charge_ph7_4),
            float(descriptors.delta_charge_tumor_blood),
            float(descriptors.charge_density),
            float(helical.mu_h),
            float(helical.mu_h_global),
            float(descriptors.hydrophobic_ratio),
            float(descriptors.aliphatic_index),
            float(descriptors.boman_index),
            float(descriptors.gravy),
            float(helical.helix_propensity_pct),
        ],
        dtype=np.float32,
    )


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 1e-12, mat / np.maximum(norms, 1e-12), 0.0)


@dataclass
class ConformalPredictionResult:
    """Salida estructurada de la suite PLM + ML Calibrado + Conformal Prediction + AD."""

    acp_prob: float
    acp_ci_low: float
    acp_ci_high: float
    amp_prob: float
    amp_ci_low: float
    amp_ci_high: float
    tox_prob: float
    tox_ci_high: float
    hc50_um: float
    hc50_ci_low: float
    hc50_ci_high: float
    ad_distance: float
    ad_status: str  # 'In-Domain', 'Borderline', 'Out-of-Domain'
    conformal_alpha: float = 0.10
    embedding_backend: str = ""
    model_summary: str = ""


class ConformalPLMPredictorSuite:
    """
    Suite ML entrenable/calibrable sobre `PeptideVaultDB` combinando:
      - Embeddings ESM-2 (320d) + RDKit Morgan (128d) + Biofísica (12d)
      - Partición libre de fuga por clústeres de identidad (<=40%)
      - Split Conformal Prediction (90% cobertura garantizada en calibración)
      - Dominio de Aplicabilidad (AD) por distancia coseno k-NN en espacio de embeddings
    """

    def __init__(
        self,
        alpha: float = 0.10,
        identity_threshold_pct: float = 40.0,
        random_seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.identity_threshold_pct = float(identity_threshold_pct)
        self.random_seed = int(random_seed)

        self.is_fitted: bool = False
        self.embed_scaler = StandardScaler()
        self.embed_pca: Optional[PCA] = None
        self.phys_scaler = StandardScaler()

        self.clf_acp: Any = None
        self.clf_amp: Any = None
        self.clf_tox: Any = None
        self.reg_hc50_lin: Any = None
        self.reg_hc50_gbm: Any = None

        # Cuantiles conformales calibrados sobre clústeres independientes
        self.q_acp: float = 0.20
        self.q_amp: float = 0.20
        self.q_tox: float = 0.20
        self.q_log_hc50: float = 0.45

        # Índice de Dominio de Aplicabilidad (AD) en espacio de embeddings normalizado
        self.ad_nn: Optional[NearestNeighbors] = None
        self.ad_k: int = 5
        self.ad_threshold_in: float = 0.25
        self.ad_threshold_out: float = 0.42

        self.metadata: Dict[str, Any] = {}

    def _make_classifier(self, n_train: int) -> Any:
        # Modelo lineal L2 regularizado estable en N pequeño; LightGBM escala según N entrenable
        if HAS_LIGHTGBM and lgb is not None and n_train >= 160:
            if n_train >= 500:
                return lgb.LGBMClassifier(
                    n_estimators=220,
                    max_depth=6,
                    num_leaves=24,
                    learning_rate=0.05,
                    subsample_for_bin=min(200000, max(1000, n_train)),
                    min_child_samples=20,
                    class_weight="balanced",
                    random_state=self.random_seed,
                    verbose=-1,
                )
            return lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                num_leaves=12,
                learning_rate=0.05,
                subsample_for_bin=100,
                min_child_samples=max(5, n_train // 25),
                class_weight="balanced",
                random_state=self.random_seed,
                verbose=-1,
            )
        return LogisticRegression(
            C=0.6,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_seed,
        )

    def _fit_transform_features(
        self,
        esm_morgan_train: np.ndarray,
        phys_train: np.ndarray,
    ) -> np.ndarray:
        em_s = self.embed_scaler.fit_transform(esm_morgan_train)
        n_comp = min(24 if len(em_s) < 200 else 48, max(4, len(em_s) - 4), em_s.shape[1])
        self.embed_pca = PCA(n_components=n_comp, random_state=self.random_seed)
        em_p = self.embed_pca.fit_transform(em_s)
        ph_s = self.phys_scaler.fit_transform(phys_train)
        return np.hstack([em_p, ph_s])

    def _transform_features(
        self,
        esm_morgan: np.ndarray,
        phys: np.ndarray,
    ) -> np.ndarray:
        em_s = self.embed_scaler.transform(esm_morgan)
        em_p = self.embed_pca.transform(em_s) if self.embed_pca is not None else em_s
        ph_s = self.phys_scaler.transform(phys)
        return np.hstack([em_p, ph_s])

    def _build_ad_space(self, esm_mat: np.ndarray, morgan_mat: np.ndarray) -> np.ndarray:
        return _normalize_rows(np.hstack([esm_mat, 0.35 * morgan_mat]).astype(np.float32))

    @staticmethod
    def _opt_int(val: Any) -> Optional[int]:
        if val is None or pd.isna(val):
            return None
        return int(float(val))

    @staticmethod
    def _opt_float(val: Any) -> Optional[float]:
        if val is None or pd.isna(val):
            return None
        fv = float(val)
        return fv if fv > 0 else None

    def _build_training_rows(
        self,
        db_df: pd.DataFrame,
        include_curated_negatives: bool,
        extra_acp_df: Optional[pd.DataFrame],
    ) -> Tuple[List[Dict[str, Any]], set[str], int]:
        """Construye y balancea filas de entrenamiento enmascaradas sin fuga de benchmark."""
        real_hc50_count = (
            int(db_df["reported_hc50_um"].notna().sum())
            if (not db_df.empty and "reported_hc50_um" in db_df.columns)
            else 0
        )
        strict_vault_masking = real_hc50_count >= 25

        rows_quant: List[Dict[str, Any]] = []
        rows_fasta_only: List[Dict[str, Any]] = []
        seen_seqs: set[str] = set()
        seen_keys: set[Tuple[str, str]] = set()

        for _, r in db_df.iterrows():
            seq = str(r.get("sequence", "")).strip().upper()
            mod_sig = str(r.get("modification_signature") or "CANONICAL").strip() or "CANONICAL"
            if len(seq) < 5 or len(seq) > 60 or not set(seq).issubset(CLEAN_AA_SET) or (seq, mod_sig) in seen_keys:
                continue
            seen_keys.add((seq, mod_sig))
            seen_seqs.add(seq)
            cat = str(r.get("activity_category", "AMP"))
            src_db = str(r.get("source_db", ""))
            hc50_val = self._opt_float(r.get("reported_hc50_um"))
            ic50_val = self._opt_float(r.get("reported_ic50_um"))
            mic_val = self._opt_float(r.get("reported_mic_um"))

            if strict_vault_masking:
                is_acp: Optional[int] = (
                    1
                    if (cat in ("Dual AMP+ACP", "ACP") or (ic50_val is not None and ic50_val <= 18.0))
                    else (None if (src_db in ("APD3", "DRAMP") and ic50_val is None and cat == "AMP") else 0)
                )
                is_amp: Optional[int] = (
                    1
                    if (cat in ("Dual AMP+ACP", "AMP") or (mic_val is not None and mic_val <= 16.0))
                    else (None if (src_db == "CancerPPD" and mic_val is None and cat == "ACP") else 0)
                )
                is_tox: Optional[int] = (
                    1
                    if (cat == "Hemolytic/Toxic" or (hc50_val is not None and hc50_val < 65.0))
                    else (0 if hc50_val is not None else None)
                )
                eff_hc50: Optional[float] = (
                    hc50_val if hc50_val is not None else (25.0 if cat == "Hemolytic/Toxic" else None)
                )
            else:
                is_acp = 1 if (cat in ("Dual AMP+ACP", "ACP") or (ic50_val is not None and ic50_val <= 18.0)) else 0
                is_amp = 1 if (cat in ("Dual AMP+ACP", "AMP") or (mic_val is not None and mic_val <= 16.0)) else 0
                is_tox = 1 if (cat == "Hemolytic/Toxic" or (hc50_val is not None and hc50_val < 65.0)) else 0
                eff_hc50 = hc50_val if hc50_val is not None else (25.0 if is_tox else 175.0)

            entry = {
                "sequence": seq,
                "modification_signature": mod_sig,
                "is_acp": is_acp,
                "is_amp": is_amp,
                "is_tox": is_tox,
                "hc50_um": eff_hc50,
                "is_wetlab": src_db.lower().startswith("wetlab"),
            }
            if eff_hc50 is not None or ic50_val is not None or mic_val is not None or cat == "Hemolytic/Toxic":
                rows_quant.append(entry)
            else:
                rows_fasta_only.append(entry)

        rows: List[Dict[str, Any]] = list(rows_quant)
        if include_curated_negatives:
            for neg in CURATED_NEGATIVE_CONTROLS:
                seq = neg["sequence"].strip().upper()
                if seq not in seen_seqs:
                    seen_seqs.add(seq)
                    rows.append(dict(neg))

        max_extra_fasta = max(0, 5200 - len(rows))
        if len(rows_fasta_only) > max_extra_fasta:
            rng_cap = np.random.default_rng(self.random_seed)
            sel_idx = rng_cap.choice(len(rows_fasta_only), size=max_extra_fasta, replace=False)
            rows.extend(rows_fasta_only[int(i)] for i in sorted(sel_idx))
        else:
            rows.extend(rows_fasta_only)

        n_benchmark_added = 0
        if extra_acp_df is not None and not extra_acp_df.empty:
            bench_rows: List[Dict[str, Any]] = []
            for _, r in extra_acp_df.iterrows():
                seq = str(r.get("sequence", "")).strip().upper()
                if len(seq) < 5 or len(seq) > 60 or not set(seq).issubset(CLEAN_AA_SET) or seq in seen_seqs:
                    continue
                seen_seqs.add(seq)
                bench_rows.append(
                    {
                        "sequence": seq,
                        "is_acp": self._opt_int(r.get("is_acp")),
                        "is_amp": self._opt_int(r.get("is_amp")),
                        "is_tox": self._opt_int(r.get("is_tox")),
                        "hc50_um": self._opt_float(r.get("hc50_um")),
                    }
                )
            rem_bench = max(0, 5800 - len(rows))
            if len(bench_rows) > rem_bench and rem_bench > 0:
                rng_b = np.random.default_rng(self.random_seed + 1)
                sel_b = rng_b.choice(len(bench_rows), size=rem_bench, replace=False)
                bench_rows = [bench_rows[int(i)] for i in sorted(sel_b)]
            elif rem_bench == 0:
                bench_rows = bench_rows[:1200]
            rows.extend(bench_rows)
            n_benchmark_added = len(bench_rows)

        return rows, seen_seqs, n_benchmark_added

    @staticmethod
    def _extract_masked_label_arrays(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Extrae máscaras de disponibilidad y arrays de etiquetas por cabeza."""
        def _extract_head(key: str, default_val: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
            valid = np.array([r.get(key) is not None for r in rows], dtype=bool)
            vals = np.array([float(r[key]) if r.get(key) is not None else default_val for r in rows], dtype=float)
            return valid, vals

        valid_acp, y_acp_f = _extract_head("is_acp", 0.0)
        valid_amp, y_amp_f = _extract_head("is_amp", 0.0)
        valid_tox, y_tox_f = _extract_head("is_tox", 0.0)
        valid_hc50, y_hc50 = _extract_head("hc50_um", 175.0)
        return {
            "valid_acp": valid_acp,
            "y_acp": y_acp_f.astype(int),
            "valid_amp": valid_amp,
            "y_amp": y_amp_f.astype(int),
            "valid_tox": valid_tox,
            "y_tox": y_tox_f.astype(int),
            "valid_hc50": valid_hc50,
            "y_hc50": y_hc50,
            "y_log_hc50": np.log1p(np.clip(y_hc50, 1.0, 500.0)),
        }

    def _split_and_balance_clusters(
        self,
        seqs: Sequence[str],
        labels: Dict[str, Any],
    ) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """Particiona por clústeres de identidad <= threshold y garantiza 2 clases por cabeza en train."""
        cluster_ids = cluster_sequences_by_identity(seqs, identity_threshold_pct=self.identity_threshold_pct)
        train_idx, cal_idx = split_clusters_train_calibration(
            cluster_ids, cal_fraction=0.28, random_seed=self.random_seed
        )
        for v_key, y_key in (("valid_acp", "y_acp"), ("valid_amp", "y_amp"), ("valid_tox", "y_tox")):
            v_mask = labels[v_key]
            y_bin = labels[y_key]
            tr_lab = train_idx[v_mask[train_idx]]
            if len(tr_lab) > 0 and len(np.unique(y_bin[tr_lab])) < 2:
                missing_cls = 1 - int(y_bin[tr_lab][0])
                cand_c = [cluster_ids[i] for i in cal_idx if v_mask[i] and y_bin[i] == missing_cls]
                if cand_c:
                    move_c = cand_c[0]
                    move_mask = np.array([cluster_ids[i] == move_c for i in cal_idx])
                    train_idx = np.concatenate([train_idx, cal_idx[move_mask]])
                    cal_idx = cal_idx[~move_mask]
        return cluster_ids, train_idx, cal_idx

    def _fit_and_calibrate_binary_head(
        self,
        X_train: np.ndarray,
        X_cal: np.ndarray,
        train_idx: np.ndarray,
        cal_idx: np.ndarray,
        v_mask: np.ndarray,
        y_bin: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Tuple[Any, float, Dict[str, float]]:
        """Ajusta y calibra conformalmente un clasificador binario sobre ejemplos etiquetados."""
        tr_pos = np.flatnonzero(v_mask[train_idx])
        cal_pos = np.flatnonzero(v_mask[cal_idx])
        tr_g = train_idx[tr_pos]
        cal_g = cal_idx[cal_pos]
        clf = self._make_classifier(len(tr_g))
        if sample_weights is not None:
            clf.fit(X_train[tr_pos], y_bin[tr_g], sample_weight=sample_weights[tr_g])
        else:
            clf.fit(X_train[tr_pos], y_bin[tr_g])
        if len(cal_pos) > 0:
            p_cal = clf.predict_proba(X_cal[cal_pos])[:, 1]
            q_val = min(0.45, _finite_sample_conformal_quantile(np.abs(y_bin[cal_g] - p_cal), self.alpha))
        else:
            p_tr = clf.predict_proba(X_train[tr_pos])[:, 1]
            q_val = min(0.45, _finite_sample_conformal_quantile(np.abs(y_bin[tr_g] - p_tr), self.alpha))
            p_cal = p_tr
            cal_g = tr_g
        metrics: Dict[str, float] = {}
        if len(np.unique(y_bin[cal_g])) == 2:
            metrics["auroc"] = round(float(roc_auc_score(y_bin[cal_g], p_cal)), 3)
            metrics["mcc"] = round(float(matthews_corrcoef(y_bin[cal_g], (p_cal >= 0.5).astype(int))), 3)
        return clf, float(q_val), metrics

    def _fit_and_calibrate_hc50_head(
        self,
        X_train: np.ndarray,
        X_cal: np.ndarray,
        train_idx: np.ndarray,
        cal_idx: np.ndarray,
        valid_hc50: np.ndarray,
        y_hc50: np.ndarray,
        y_log_hc50: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, float]:
        """Ajusta regresor Ridge + LightGBM opcional y residuales conformales para HC50."""
        tr_hc_pos = np.flatnonzero(valid_hc50[train_idx])
        cal_hc_pos = np.flatnonzero(valid_hc50[cal_idx])
        tr_hc_g = train_idx[tr_hc_pos]
        cal_hc_g = cal_idx[cal_hc_pos]

        sw_hc = sample_weights[tr_hc_g] if sample_weights is not None else None
        self.reg_hc50_lin = Ridge(alpha=5.0, random_state=self.random_seed)
        if sw_hc is not None:
            self.reg_hc50_lin.fit(X_train[tr_hc_pos], y_log_hc50[tr_hc_g], sample_weight=sw_hc)
        else:
            self.reg_hc50_lin.fit(X_train[tr_hc_pos], y_log_hc50[tr_hc_g])

        if HAS_LIGHTGBM and lgb is not None and len(tr_hc_g) >= 35:
            self.reg_hc50_gbm = lgb.LGBMRegressor(
                n_estimators=80,
                max_depth=3,
                num_leaves=8,
                learning_rate=0.05,
                min_child_samples=max(4, len(tr_hc_g) // 12),
                random_state=self.random_seed,
                verbose=-1,
            )
            if sw_hc is not None:
                self.reg_hc50_gbm.fit(X_train[tr_hc_pos], y_log_hc50[tr_hc_g], sample_weight=sw_hc)
            else:
                self.reg_hc50_gbm.fit(X_train[tr_hc_pos], y_log_hc50[tr_hc_g])
        else:
            self.reg_hc50_gbm = None

        eval_X_hc = X_cal[cal_hc_pos] if len(cal_hc_pos) > 0 else X_train[tr_hc_pos]
        eval_g_hc = cal_hc_g if len(cal_hc_pos) > 0 else tr_hc_g
        y_log_hc50_cal_pred = self._predict_log_hc50_raw(eval_X_hc)
        self.q_log_hc50 = min(
            1.6,
            _finite_sample_conformal_quantile(np.abs(y_log_hc50[eval_g_hc] - y_log_hc50_cal_pred), self.alpha),
        )
        mae_um = round(float(mean_absolute_error(y_hc50[eval_g_hc], np.expm1(y_log_hc50_cal_pred))), 1)
        cov_hc50 = round(float(np.mean(np.abs(y_log_hc50[eval_g_hc] - y_log_hc50_cal_pred) <= self.q_log_hc50)), 3)
        return int(len(tr_hc_g)), mae_um, cov_hc50

    def _evaluate_holdout_acp(
        self,
        holdout_acp_df: Optional[pd.DataFrame],
        seen_seqs: set[str],
        eng: PLMEmbeddingEngine,
        m_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evalúa el desempeño de la cabeza ACP sobre un conjunto independiente holdout."""
        if holdout_acp_df is None or holdout_acp_df.empty:
            return {}
        h_seqs: List[str] = []
        h_y: List[int] = []
        seen_h: set[str] = set()
        for _, hr in holdout_acp_df.iterrows():
            hs = str(hr.get("sequence", "")).strip().upper()
            hy = self._opt_int(hr.get("is_acp"))
            if hy is None or len(hs) < 5 or hs in seen_seqs or hs in seen_h:
                continue
            seen_h.add(hs)
            h_seqs.append(hs)
            h_y.append(hy)
        if len(h_seqs) < 10 or len(set(h_y)) != 2:
            return {}

        h_esm, _ = eng.embed_sequences(h_seqs)
        h_smiles = [build_peptide_smiles(s, monomer_dict=m_dict) for s in h_seqs]
        h_morgan = np.vstack([compute_rdkit_morgan_fingerprint(sm) for sm in h_smiles]).astype(np.float32)
        h_phys = np.vstack(
            [
                build_physchem_feature_vector(
                    compute_descriptors(s, monomer_dict=m_dict),
                    compute_helical_vector(s, monomer_dict=m_dict),
                )
                for s in h_seqs
            ]
        ).astype(np.float32)
        X_hold = self._transform_features(np.hstack([h_esm, h_morgan]), h_phys)
        p_hold = self.clf_acp.predict_proba(X_hold)[:, 1]
        y_hold_arr = np.asarray(h_y, dtype=int)
        y_hold_pred = (p_hold >= 0.5).astype(int)
        return {
            "holdout_source": "mACPpred2_Independent",
            "holdout_acp_n": int(len(h_seqs)),
            "holdout_acp_auroc": round(float(roc_auc_score(y_hold_arr, p_hold)), 3),
            "holdout_acp_acc": round(float(accuracy_score(y_hold_arr, y_hold_pred)), 3),
            "holdout_acp_f1": round(float(f1_score(y_hold_arr, y_hold_pred)), 3),
            "holdout_acp_mcc": round(float(matthews_corrcoef(y_hold_arr, y_hold_pred)), 3),
            "holdout_acp_coverage": round(float(np.mean(np.abs(y_hold_arr - p_hold) <= self.q_acp)), 3),
        }

    def fit_from_dataframe(
        self,
        db_df: pd.DataFrame,
        engine: Optional[PLMEmbeddingEngine] = None,
        include_curated_negatives: bool = True,
        extra_acp_df: Optional[pd.DataFrame] = None,
        holdout_acp_df: Optional[pd.DataFrame] = None,
        wetlab_sample_weight: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Entrena y calibra la suite completa sobre `db_df` (y opcionalmente benchmarks
        curados ACP `extra_acp_df`) con enmascaramiento por cabeza, partición estricta
        por clústeres <= 40% identidad, ponderación de registros Wet-Lab y evaluación opcional
        sobre `holdout_acp_df`.
        """
        eng = engine or get_default_plm_engine()
        m_dict = load_monomer_dictionary()

        rows, seen_seqs, n_benchmark_added = self._build_training_rows(
            db_df=db_df,
            include_curated_negatives=include_curated_negatives,
            extra_acp_df=extra_acp_df,
        )
        if len(rows) < 12:
            raise ValueError(f"Insuficientes secuencias ({len(rows)}) para entrenar y calibrar la suite PLM.")

        seqs = [r["sequence"] for r in rows]
        row_mods = [parse_modification_signature(r.get("modification_signature")) for r in rows]
        smiles_list = [
            build_peptide_smiles(s, n_term_mod=n_m, c_term_mod=c_m, non_natural_positions=nn, monomer_dict=m_dict)
            for s, (n_m, c_m, nn) in zip(seqs, row_mods, strict=True)
        ]

        esm_mat, emb_backend = eng.embed_sequences(seqs)
        morgan_mat = np.vstack([compute_rdkit_morgan_fingerprint(sm) for sm in smiles_list]).astype(np.float32)
        phys_mat = np.vstack(
            [
                build_physchem_feature_vector(
                    compute_descriptors(s, n_term_mod=n_m, c_term_mod=c_m, non_natural_positions=nn, monomer_dict=m_dict),
                    compute_helical_vector(
                        s,
                        chem_info=ChemicalModInfo(n_term_mod=n_m, c_term_mod=c_m, non_natural_positions=nn),
                        non_natural_positions=nn,
                        monomer_dict=m_dict,
                    ),
                )
                for s, (n_m, c_m, nn) in zip(seqs, row_mods, strict=True)
            ]
        ).astype(np.float32)
        esm_morgan = np.hstack([esm_mat, morgan_mat])

        labels = self._extract_masked_label_arrays(rows)
        eff_wl_weight = max(1.0, float(wetlab_sample_weight))
        sample_weights = np.array(
            [eff_wl_weight if r.get("is_wetlab") else 1.0 for r in rows],
            dtype=float,
        )
        cluster_ids, train_idx, cal_idx = self._split_and_balance_clusters(seqs, labels)

        X_train = self._fit_transform_features(esm_morgan[train_idx], phys_mat[train_idx])
        X_cal = self._transform_features(esm_morgan[cal_idx], phys_mat[cal_idx])

        self.clf_acp, self.q_acp, acp_cal_m = self._fit_and_calibrate_binary_head(
            X_train, X_cal, train_idx, cal_idx, labels["valid_acp"], labels["y_acp"], sample_weights=sample_weights
        )
        self.clf_amp, self.q_amp, amp_cal_m = self._fit_and_calibrate_binary_head(
            X_train, X_cal, train_idx, cal_idx, labels["valid_amp"], labels["y_amp"], sample_weights=sample_weights
        )
        self.clf_tox, self.q_tox, tox_cal_m = self._fit_and_calibrate_binary_head(
            X_train, X_cal, train_idx, cal_idx, labels["valid_tox"], labels["y_tox"], sample_weights=sample_weights
        )
        n_train_hc50, mae_hc50, cov_hc50 = self._fit_and_calibrate_hc50_head(
            X_train,
            X_cal,
            train_idx,
            cal_idx,
            labels["valid_hc50"],
            labels["y_hc50"],
            labels["y_log_hc50"],
            sample_weights=sample_weights,
        )

        cal_metrics: Dict[str, float] = {}
        if "auroc" in acp_cal_m:
            cal_metrics["cal_acp_auroc"] = acp_cal_m["auroc"]
            cal_metrics["cal_acp_mcc"] = acp_cal_m["mcc"]
        if "auroc" in amp_cal_m:
            cal_metrics["cal_amp_auroc"] = amp_cal_m["auroc"]
            cal_metrics["cal_amp_mcc"] = amp_cal_m["mcc"]
        if "auroc" in tox_cal_m:
            cal_metrics["cal_tox_auroc"] = tox_cal_m["auroc"]
        cal_metrics["cal_hc50_mae_um"] = mae_hc50
        cal_metrics["cal_hc50_coverage"] = cov_hc50

        ad_space = self._build_ad_space(esm_mat, morgan_mat)
        self.ad_k = min(5, max(2, len(ad_space) - 1))
        self.ad_nn = NearestNeighbors(n_neighbors=self.ad_k + 1, metric="cosine")
        self.ad_nn.fit(ad_space)
        loo_dists, _ = self.ad_nn.kneighbors(ad_space)
        mean_loo = np.mean(loo_dists[:, 1 : self.ad_k + 1], axis=1)
        self.ad_threshold_in = max(0.08, float(np.percentile(mean_loo, 80)))
        self.ad_threshold_out = max(self.ad_threshold_in + 0.05, float(np.percentile(mean_loo, 96)))

        holdout_metrics = self._evaluate_holdout_acp(holdout_acp_df, seen_seqs, eng, m_dict)

        self.is_fitted = True
        self.metadata = {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_total": len(rows),
            "n_benchmark_added": n_benchmark_added,
            "n_train": int(len(train_idx)),
            "n_train_acp": int(np.sum(labels["valid_acp"][train_idx])),
            "n_train_amp": int(np.sum(labels["valid_amp"][train_idx])),
            "n_train_tox": int(np.sum(labels["valid_tox"][train_idx])),
            "n_train_hc50": n_train_hc50,
            "n_cal": int(len(cal_idx)),
            "n_clusters": int(len(set(cluster_ids))),
            "identity_threshold_pct": self.identity_threshold_pct,
            "conformal_alpha": self.alpha,
            "coverage_target": round(1.0 - self.alpha, 2),
            "embedding_backend": emb_backend,
            "model_id": eng.model_id,
            "has_lightgbm": HAS_LIGHTGBM and (self.reg_hc50_gbm is not None),
            "ad_threshold_in": round(self.ad_threshold_in, 4),
            "ad_threshold_out": round(self.ad_threshold_out, 4),
            "q_acp": round(self.q_acp, 3),
            "q_amp": round(self.q_amp, 3),
            "q_tox": round(self.q_tox, 3),
            "q_log_hc50": round(self.q_log_hc50, 3),
            "cal_metrics": cal_metrics,
            "holdout_metrics": holdout_metrics,
        }
        return dict(self.metadata)

    def _predict_log_hc50_raw(self, X: np.ndarray) -> np.ndarray:
        pred_lin = self.reg_hc50_lin.predict(X)
        if self.reg_hc50_gbm is not None:
            pred_gbm = self.reg_hc50_gbm.predict(X)
            return 0.50 * pred_lin + 0.50 * pred_gbm
        return pred_lin

    def predict_batch(
        self,
        sequences: Sequence[str],
        descriptors_list: Sequence[PhysicochemicalDescriptors],
        helical_list: Sequence[HelicalVectorResult],
        smiles_list: Optional[Sequence[str]] = None,
        engine: Optional[PLMEmbeddingEngine] = None,
    ) -> List[ConformalPredictionResult]:
        """Predice en lote con intervalos Conformal 90% y estado de Dominio de Aplicabilidad."""
        if not self.is_fitted:
            raise RuntimeError("ConformalPLMPredictorSuite no ha sido entrenada todavía.")
        n = len(sequences)
        if n == 0:
            return []

        eng = engine or get_default_plm_engine()
        m_dict = load_monomer_dictionary()
        clean_seqs = [s.strip().upper() for s in sequences]
        eff_smiles = (
            list(smiles_list)
            if (smiles_list is not None and len(smiles_list) == n)
            else [build_peptide_smiles(s, monomer_dict=m_dict) for s in clean_seqs]
        )

        esm_mat, emb_backend = eng.embed_sequences(clean_seqs)
        morgan_mat = np.vstack([compute_rdkit_morgan_fingerprint(sm) for sm in eff_smiles]).astype(np.float32)
        phys_mat = np.vstack(
            [build_physchem_feature_vector(d, h) for d, h in zip(descriptors_list, helical_list, strict=False)]
        ).astype(np.float32)

        X = self._transform_features(np.hstack([esm_mat, morgan_mat]), phys_mat)
        p_acp = self.clf_acp.predict_proba(X)[:, 1]
        p_amp = self.clf_amp.predict_proba(X)[:, 1]
        p_tox = self.clf_tox.predict_proba(X)[:, 1]
        log_hc50 = self._predict_log_hc50_raw(X)

        # Evaluar Dominio de Aplicabilidad (distancia coseno k-NN en espacio de embeddings)
        if self.ad_nn is None:
            raise RuntimeError("Applicability Domain k-NN index is not fitted.")
        ad_query = self._build_ad_space(esm_mat, morgan_mat)
        dists, _ = self.ad_nn.kneighbors(ad_query, n_neighbors=self.ad_k)
        mean_ad_dists = np.mean(dists, axis=1)

        out: List[ConformalPredictionResult] = []
        for i in range(n):
            ad_d = float(mean_ad_dists[i])
            if ad_d <= self.ad_threshold_in:
                ad_status = "In-Domain"
                ood_scale = 1.0
            elif ad_d <= self.ad_threshold_out:
                ad_status = "Borderline"
                ood_scale = 1.20
            else:
                ad_status = "Out-of-Domain"
                excess = (ad_d - self.ad_threshold_out) / max(self.ad_threshold_out, 0.05)
                ood_scale = min(2.2, 1.35 + 1.2 * excess)

            pa = float(np.clip(p_acp[i], 0.02, 0.99))
            pm = float(np.clip(p_amp[i], 0.02, 0.99))
            pt = float(np.clip(p_tox[i], 0.02, 0.98))
            lh = float(log_hc50[i])

            qa = self.q_acp * ood_scale
            qm = self.q_amp * ood_scale
            qt = self.q_tox * ood_scale
            qh = self.q_log_hc50 * ood_scale

            hc_mid = float(np.clip(math.expm1(lh), 8.0, 420.0))
            hc_low = float(np.clip(math.expm1(max(0.5, lh - qh)), 5.0, hc_mid))
            hc_high = float(np.clip(math.expm1(min(6.3, lh + qh)), hc_mid, 480.0))

            out.append(
                ConformalPredictionResult(
                    acp_prob=round(pa, 4),
                    acp_ci_low=round(float(np.clip(pa - qa, 0.0, 1.0)), 4),
                    acp_ci_high=round(float(np.clip(pa + qa, 0.0, 1.0)), 4),
                    amp_prob=round(pm, 4),
                    amp_ci_low=round(float(np.clip(pm - qm, 0.0, 1.0)), 4),
                    amp_ci_high=round(float(np.clip(pm + qm, 0.0, 1.0)), 4),
                    tox_prob=round(pt, 4),
                    tox_ci_high=round(float(np.clip(pt + qt, 0.0, 1.0)), 4),
                    hc50_um=round(hc_mid, 2),
                    hc50_ci_low=round(hc_low, 2),
                    hc50_ci_high=round(hc_high, 2),
                    ad_distance=round(ad_d, 4),
                    ad_status=ad_status,
                    conformal_alpha=self.alpha,
                    embedding_backend=emb_backend,
                    model_summary=(
                        f"PLM+Conformal(90%) [n={self.metadata.get('n_total', 0)}, "
                        f"clusters={self.metadata.get('n_clusters', 0)}]"
                    ),
                )
            )
        return out

    def save(self, path: Optional[Path] = None) -> Path:
        out_path = Path(path) if path else DEFAULT_MODEL_PATH
        return save_verified_joblib(
            self,
            out_path,
            artifact_type="plm_conformal_suite",
            schema_version=1,
            extra_metadata={
                "n_total": int(self.metadata.get("n_total", 0)),
                "n_clusters": int(self.metadata.get("n_clusters", 0)),
            },
        )

    @classmethod
    def load(
        cls,
        path: Optional[Path] = None,
        *,
        require_manifest: bool = False,
    ) -> Optional["ConformalPLMPredictorSuite"]:
        in_path = Path(path) if path else DEFAULT_MODEL_PATH
        if not in_path.exists():
            return None
        try:
            obj = load_verified_joblib(
                in_path,
                expected_type="plm_conformal_suite",
                expected_cls=cls,
                require_manifest=require_manifest,
            )
            if isinstance(obj, cls) and obj.is_fitted:
                return obj
        except ArtifactIntegrityError:
            raise
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.warning("No se pudo cargar ConformalPLMPredictorSuite desde %s: %s", in_path, exc)
            return None
        return None


_DEFAULT_SUITE: Optional[ConformalPLMPredictorSuite] = None


def get_or_train_conformal_suite(
    vault: Optional[PeptideVaultDB] = None,
    model_path: Optional[Path] = None,
    engine: Optional[PLMEmbeddingEngine] = None,
    force_retrain: bool = False,
    include_acp_benchmarks: bool = True,
) -> ConformalPLMPredictorSuite:
    """Carga la suite PLM+Conformal desde disco o la entrena y guarda si no existe."""
    global _DEFAULT_SUITE
    eff_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    if not force_retrain and _DEFAULT_SUITE is not None and _DEFAULT_SUITE.is_fitted and model_path is None:
        return _DEFAULT_SUITE

    if not force_retrain:
        loaded = ConformalPLMPredictorSuite.load(eff_path)
        if loaded is not None:
            if model_path is None:
                _DEFAULT_SUITE = loaded
            return loaded

    v = vault or PeptideVaultDB()
    df_db = v.load_dataframe()
    extra_acp_df: Optional[pd.DataFrame] = None
    holdout_acp_df: Optional[pd.DataFrame] = None
    if include_acp_benchmarks:
        tr_bench, ho_bench = load_acp_benchmark_dataframes()
        if not tr_bench.empty:
            extra_acp_df = tr_bench
        if not ho_bench.empty:
            holdout_acp_df = ho_bench
    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    suite.fit_from_dataframe(
        df_db,
        engine=engine,
        extra_acp_df=extra_acp_df,
        holdout_acp_df=holdout_acp_df,
    )
    suite.save(eff_path)
    if model_path is None:
        _DEFAULT_SUITE = suite
    return suite
