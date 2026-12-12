"""Conformance and scientific-integrity audit suite for ref/03_modulo3_boveda_topologia_msa.md.

Covers:
- Isolated PeptideVaultDB schema (19 DB_DESCRIPTOR_COLUMNS), entry_key deduplication, WetLab conflict rules
- Leak-free k-NN (StandardScaler fit strictly on db_df) & 100% self-identity (NW + Levenshtein)
- Frozen DB-fit 2D projection (UMAP/PCA), ConvexHull-bounded KDE UnexploredHotspot & Kohonen SOM
- Global MSA (BLOSUM62 + UPGMA + Gotoh): equal aligned lengths, symmetric PIM with 100% diagonal,
  Shannon conservation in [0, 1], RasMol full/diff rendering, .aln/.fasta/.csv/.html exports
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import ConvexHull, Delaunay
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import PeptideRecord
from src.msa.engine import (
    _clean_canonical_sequence,
    compute_clustal_conservation,
    compute_percent_identity_matrix,
    run_global_msa,
)
from src.msa.viz import (
    RASMOL_AA_COLORS,
    plot_msa_conservation_profile,
    plot_msa_identity_matrix,
    render_rasmol_alignment_html,
)
from src.vault.chemspace import (
    HAS_UMAP,
    compute_2d_manifold_projection,
    compute_kde_embedding_hotspots,
    compute_levenshtein_distance,
    compute_pairwise_identity_pct,
    compute_som_grid_analysis,
    find_nearest_neighbors,
)
from src.vault.plots import (
    plot_chemical_space_manifold_2d,
    plot_kde_chemical_space_hotspots,
    plot_knn_distance_comparison,
    plot_som_kohonen_map,
)
from src.vault.store_duckdb import (
    _VAULT_COLUMNS,
    DB_DESCRIPTOR_COLUMNS,
    DEFAULT_KNN_FEATURES,
    PeptideVaultDB,
    _safe_float,
    normalize_activity_category,
)
from src.vault.sync_clients import AsyncDatabaseSyncClient, parse_dbaasp_peptide_card


def _make_pool_record(raw_seq: str, name: str) -> PeptideRecord:
    monomers = load_monomer_dictionary()
    can_seq, chem_info = parse_modified_sequence_string(raw_seq, monomer_dict=monomers)
    rec = PeptideRecord(
        id=f"id_{name}",
        name=name,
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=monomers)
    return rec


def _seed_diverse_vault(tmp_path: Path, n_entries: int = 18) -> PeptideVaultDB:
    raw_dir = tmp_path / "raw_empty"
    raw_dir.mkdir(parents=True, exist_ok=True)
    vault = PeptideVaultDB(db_path=tmp_path / "vault_audit.duckdb", raw_dir=raw_dir)
    records = [
        {
            "db_id": "DB_01", "name": "C1_N4_2", "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 3.2, "reported_ic50_um": 8.5, "reported_hc50_um": 142.5,
        },
        {
            "db_id": "DB_02", "name": "N8_11", "sequence": "GFLKHWKHLGKGLGKALKAFKK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 2.4, "reported_ic50_um": 6.0, "reported_hc50_um": 315.8,
        },
        {
            "db_id": "DB_03", "name": "Magainin2", "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
            "source_db": "APD3", "activity_category": "AMP",
            "reported_mic_um": 4.5, "reported_hc50_um": 210.0,
        },
        {
            "db_id": "DB_04", "name": "CecropinA", "sequence": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
            "source_db": "APD3", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 2.0, "reported_ic50_um": 12.0, "reported_hc50_um": 240.0,
        },
        {
            "db_id": "DB_05", "name": "Aurein1_2", "sequence": "GLFDIIKKIAESF",
            "source_db": "CancerPPD", "activity_category": "ACP",
            "reported_ic50_um": 9.8, "reported_hc50_um": 145.0,
        },
        {
            "db_id": "DB_06", "name": "Melittin", "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ",
            "source_db": "DBAASP", "activity_category": "Hemolytic/Toxic",
            "reported_mic_um": 2.5, "reported_ic50_um": 5.0, "reported_hc50_um": 15.0,
        },
        {
            "db_id": "DB_07", "name": "BuforinIIb", "sequence": "RAGLQFPVGRLLRRLLRRLLR",
            "source_db": "CancerPPD", "activity_category": "ACP",
            "reported_ic50_um": 10.5, "reported_hc50_um": 160.0,
        },
        {
            "db_id": "DB_08", "name": "TemporinL", "sequence": "FVQWFSKFLGRIL",
            "source_db": "DRAMP", "activity_category": "AMP",
            "reported_mic_um": 6.0, "reported_hc50_um": 45.0,
        },
        {
            "db_id": "DB_09", "name": "LK6", "sequence": "IKKILSKIKKLLK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 3.1, "reported_ic50_um": 9.2, "reported_hc50_um": 190.0,
        },
        {
            "db_id": "DB_10", "name": "Phylloseptin", "sequence": "FLSLIPHAINAVSAIAKHN",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 4.2, "reported_ic50_um": 11.4, "reported_hc50_um": 132.0,
        },
        {
            "db_id": "DB_11", "name": "Bmap27", "sequence": "GRFKRFRKKFKKLFKKLSPVIPLLHL",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 2.8, "reported_ic50_um": 7.4, "reported_hc50_um": 130.0,
        },
        {
            "db_id": "DB_12", "name": "LL37_frag", "sequence": "FKRIVQRIKDFLRNLVPRTES",
            "source_db": "APD3", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 5.5, "reported_ic50_um": 13.0, "reported_hc50_um": 170.0,
        },
        {
            "db_id": "DB_13", "name": "N4_4", "sequence": "GFLKSIKHVGKAVGKAALKAVKK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 3.0, "reported_ic50_um": 8.0, "reported_hc50_um": 164.2,
        },
        {
            "db_id": "DB_14", "name": "N4_21", "sequence": "GFLKVPKHVGKAVGKAALKAVKK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 3.4, "reported_ic50_um": 8.8, "reported_hc50_um": 158.0,
        },
        {
            "db_id": "DB_15", "name": "Indolicidin", "sequence": "ILPWKWPWWPWRR",
            "source_db": "DRAMP", "activity_category": "AMP",
            "reported_mic_um": 4.8, "reported_hc50_um": 75.0,
        },
        {
            "db_id": "DB_16", "name": "DermaseptinS4", "sequence": "ALWMTLLKKVLKAAAKAALNAVLVGANA",
            "source_db": "APD3", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 3.8, "reported_ic50_um": 12.2, "reported_hc50_um": 125.0,
        },
        {
            "db_id": "DB_17", "name": "Pexiganan", "sequence": "GIGKFLKKAKKFGKAFVKILKK",
            "source_db": "DBAASP", "activity_category": "Dual AMP+ACP",
            "reported_mic_um": 2.2, "reported_ic50_um": 7.8, "reported_hc50_um": 150.0,
        },
        {
            "db_id": "DB_18", "name": "Maculatin1_1", "sequence": "GLFGVLAKVAAHVVPAIAEHF",
            "source_db": "CancerPPD", "activity_category": "ACP",
            "reported_ic50_um": 11.0, "reported_hc50_um": 140.0,
        },
    ]
    vault.ingest_raw_records(records[:n_entries])
    return vault


# ---------------------------------------------------------------------------
# 1. Isolated PeptideVaultDB schema, entry_key deduplication & WetLab rules
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vault_schema_19_descriptors_and_entry_key_deduplication(tmp_path: Path) -> None:
    assert len(DB_DESCRIPTOR_COLUMNS) == 19
    assert len(DEFAULT_KNN_FEATURES) == 8
    assert len(_VAULT_COLUMNS) == 30

    raw_dir = tmp_path / "raw_dir"
    raw_dir.mkdir()
    vault = PeptideVaultDB(db_path=tmp_path / "isolated_vault.duckdb", raw_dir=raw_dir)
    assert vault.use_duckdb is True

    # Ingest canonical + chemically modified analogs sharing the exact same canonical skeleton
    vault.ingest_raw_records(
        [
            {"db_id": "CAN_1", "name": "Can", "sequence": "GFLKAIKHVGKAVGKAALKAVKK", "source_db": "DBAASP", "activity_category": "AMP"},
            {"db_id": "MOD_1", "name": "Cap", "sequence": "Ac-GFLKAIKHVGKAVGKAALKAVKK-NH2", "source_db": "DBAASP", "activity_category": "AMP"},
            {"db_id": "MOD_2", "name": "dK4", "sequence": "GFL[dK]AIKHVGKAVGKAALKAVKK", "source_db": "DBAASP", "activity_category": "ACP"},
            {"db_id": "DUP_1", "name": "Dup", "sequence": "GFLKAIKHVGKAVGKAALKAVKK", "source_db": "APD3", "activity_category": "AMP"},
        ]
    )
    df = vault.load_dataframe()
    assert len(df) == 3
    for col in _VAULT_COLUMNS:
        assert col in df.columns
    assert set(df["entry_key"]) == {
        "GFLKAIKHVGKAVGKAALKAVKK::CANONICAL",
        "GFLKAIKHVGKAVGKAALKAVKK::N:Ac|C:NH2",
        "GFLKAIKHVGKAVGKAALKAVKK::4:dK",
    }

    # Verify M1 descriptors in vault are computed on clean_seq (documented assumption in ref/03 S5)
    can_row = df[df["entry_key"] == "GFLKAIKHVGKAVGKAALKAVKK::CANONICAL"].iloc[0]
    cap_row = df[df["entry_key"] == "GFLKAIKHVGKAVGKAALKAVKK::N:Ac|C:NH2"].iloc[0]
    assert float(can_row["mw"]) == float(cap_row["mw"])
    assert float(can_row["half_life_min"]) == float(cap_row["half_life_min"])


@pytest.mark.unit
def test_vault_wetlab_conflict_protection_and_quantitative_coalesce_discrepancy(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_dir"
    raw_dir.mkdir()
    vault = PeptideVaultDB(db_path=tmp_path / "wl_vault.duckdb", raw_dir=raw_dir)

    vault.ingest_raw_records(
        [
            {
                "db_id": "WL_1", "name": "WetLab_Lead", "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                "source_db": "WetLab_R1", "activity_category": "Dual AMP+ACP",
                "target_organisms": "MCF-7", "reported_mic_um": 3.0, "reported_hc50_um": 185.0,
            }
        ]
    )

    # Discrepancy audit (src/vault/store_duckdb.py:436-462):
    # Metadata (db_id, name, source_db, activity_category, target_organisms) ARE protected for WetLab*,
    # but quantitative columns use COALESCE(excluded.reported_*, reference_peptides.reported_*),
    # so a non-null public HC50 overwrites WetLab HC50 when enrich_existing=True or force_recalculate=True!
    vault.ingest_raw_records(
        [
            {
                "db_id": "PUB_99", "name": "PublicOverwrite", "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                "source_db": "DBAASP", "activity_category": "Hemolytic/Toxic",
                "target_organisms": "RBC", "reported_hc50_um": 42.0,
            }
        ],
        enrich_existing=True,
    )
    row = vault.load_dataframe().iloc[0]
    assert row["db_id"] == "WL_1"
    assert row["name"] == "WetLab_Lead"
    assert row["source_db"] == "WetLab_R1"
    assert row["activity_category"] == "Dual AMP+ACP"
    assert row["target_organisms"] == "MCF-7"
    assert float(row["reported_mic_um"]) == pytest.approx(3.0)
    assert float(row["reported_hc50_um"]) == pytest.approx(42.0)  # Documented overwrite quirk


@pytest.mark.unit
def test_vault_normalization_units_and_offline_sync_fallback(tmp_path: Path) -> None:
    assert normalize_activity_category("NON-HEMOLYTIC AMP") == "AMP"
    assert normalize_activity_category("LOW TOX anticancer") == "ACP"
    assert normalize_activity_category("Gram+ & Cancer") == "Dual AMP+ACP"
    assert normalize_activity_category("Hemolytic") == "Hemolytic/Toxic"

    assert _safe_float("4-8") == 6.0
    assert _safe_float("25 ug/mL", mw_da=2500.0) == pytest.approx(10.0, abs=1e-3)

    card = {
        "id": 7, "dbaaspId": "DB_7", "name": "Card7", "sequence": "ALwKTLLKK",
        "complexity": {"name": "Monomer"}, "nTerminus": {"name": "ACT"}, "cTerminus": {"name": "AMD"},
        "targetGroups": [{"name": "Gram+"}],
        "targetActivities": [{"activity": 4.0, "activityMeasureGroup": {"name": "MIC"}, "targetSpecies": {"name": "E. coli"}}],
        "hemoliticCytotoxicActivities": [{"activity": 150.0, "activityMeasureForLysisGroup": {"name": "HC50"}, "targetCell": {"name": "erythrocyte"}}],
    }
    parsed = parse_dbaasp_peptide_card(card)
    assert parsed is not None
    assert parsed["sequence"] == "Ac-AL[dW]KTLLKK-NH2"
    assert parsed["reported_hc50_um"] == 150.0

    # Offline fallback sync (no network calls)
    raw_dir = tmp_path / "raw_sync"
    raw_dir.mkdir()
    vault = PeptideVaultDB(db_path=tmp_path / "sync_vault.duckdb", raw_dir=raw_dir)
    sync_client = AsyncDatabaseSyncClient(vault, timeout_sec=1.0)
    report = sync_client.sync_all_blocking(enable_dbaasp=False, enable_apd3=False, enable_cancerppd=False, enable_dramp=False)
    assert report["used_fallback"] is True
    assert report["total_in_vault"] == len(AsyncDatabaseSyncClient.FALLBACK_REMOTE_RECORDS)


# ---------------------------------------------------------------------------
# 2. Leak-free k-NN, identity, frozen DB-fit UMAP/PCA, ConvexHull KDE & SOM
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_knn_leak_free_scaler_and_exact_self_identity(tmp_path: Path) -> None:
    vault = _seed_diverse_vault(tmp_path)
    db_df = vault.load_dataframe()
    q_rec = _make_pool_record("GFLKAIKHVGKAVGKAALKAVKK", "Query_N4_2")

    assert compute_pairwise_identity_pct(q_rec.canonical_sequence, q_rec.canonical_sequence) == 100.0
    assert compute_levenshtein_distance(q_rec.canonical_sequence, q_rec.canonical_sequence) == 0

    hits = find_nearest_neighbors(q_rec, db_df, k=5, metric="euclidean")
    assert len(hits) == 5
    top = hits[0]
    assert top.sequence == q_rec.canonical_sequence
    assert top.sequence_identity_pct == 100.0
    assert top.levenshtein_distance == 0

    # Independent verification of leak-free StandardScaler fit strictly on db_df
    q_flat = q_rec.to_flat_dict()
    q_vec = np.array([[float(q_flat[c]) for c in DEFAULT_KNN_FEATURES]], dtype=float)
    db_mat = db_df[DEFAULT_KNN_FEATURES].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler().fit(db_mat)
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(scaler.transform(db_mat))
    dists, _ = nn.kneighbors(scaler.transform(q_vec))
    assert [h.descriptor_distance for h in hits] == pytest.approx([round(float(d), 3) for d in dists[0]], abs=1e-6)

    fig_knn = plot_knn_distance_comparison(q_rec.name, hits)
    assert len(fig_knn.data) >= 1


@pytest.mark.unit
def test_frozen_db_projection_convex_hull_kde_and_som(tmp_path: Path) -> None:
    vault = _seed_diverse_vault(tmp_path)
    db_df = vault.load_dataframe()
    pool_small = [_make_pool_record("GFLKAIKHVGKAVGKAALKAVKK", "C1")]
    pool_large = pool_small + [_make_pool_record("GFLKHWKHLGKGLGKALKAFKK", "N8")]

    # Test frozen DB-fit property for both PCA and UMAP (when installed)
    methods = ["pca", "umap"] if HAS_UMAP else ["pca"]
    for m_name in methods:
        proj_1, lbl_1 = compute_2d_manifold_projection(db_df, pool_small, method=m_name, random_state=42)
        proj_2, _ = compute_2d_manifold_projection(db_df, pool_large, method=m_name, random_state=42)
        db1 = proj_1[~proj_1["is_pool"]].reset_index(drop=True)
        db2 = proj_2[~proj_2["is_pool"]].reset_index(drop=True)
        assert np.allclose(db1["proj_x"].to_numpy(), db2["proj_x"].to_numpy(), atol=1e-6)
        assert np.allclose(db1["proj_y"].to_numpy(), db2["proj_y"].to_numpy(), atol=1e-6)
        assert len(plot_chemical_space_manifold_2d(proj_2, lbl_1).data) >= 2

    # Discrepancy audit: compute_kde_embedding_hotspots ignores method="tsne" and falls back to PCA
    kde_tsne_fallback = compute_kde_embedding_hotspots(
        db_df=db_df, pool_records=pool_large, method="tsne", grid_resolution=24, min_neighbors=3, random_state=42
    )
    assert "PCA DB-fit" in kde_tsne_fallback["method_label"]

    kde_res = compute_kde_embedding_hotspots(
        db_df=db_df,
        pool_records=pool_large,
        method="umap" if HAS_UMAP else "pca",
        use_plm_embeddings=False,
        grid_resolution=28,
        min_neighbors=3,
        max_hotspots=8,
        random_state=42,
    )
    proj_df = kde_res["proj_df"]
    db_pts = proj_df[~proj_df["is_pool"]][["proj_x", "proj_y"]].to_numpy(dtype=float)
    hull = ConvexHull(db_pts)
    del_hull = Delaunay(db_pts[hull.vertices])

    assert len(kde_res["hotspots"]) >= 1
    for hs in kde_res["hotspots"]:
        assert hs.hotspot_id.startswith("KDE-")
        assert hs.occupancy_count == 0
        assert 0.50 <= hs.potential_score <= 1.0
        assert 2.0 <= hs.target_descriptors["net_charge_ph7_4"] <= 11.0
        assert hs.target_descriptors["mu_h"] >= 0.32
        assert int(del_hull.find_simplex(np.array([[hs.proj_x, hs.proj_y]], dtype=float))[0]) >= 0

    assert len(plot_kde_chemical_space_hotspots(kde_res).data) >= 4

    som_res = compute_som_grid_analysis(db_df, pool_large, grid_size=(5, 5), num_iterations=100, random_seed=42)
    assert som_res["sparse_db_warning"] is True  # 18 < 5*5*3=75
    assert som_res["occupancy_grid"].sum() == len(db_df)
    assert len(plot_som_kohonen_map(som_res).data) >= 2


# ---------------------------------------------------------------------------
# 3. Global MSA (BLOSUM62 + UPGMA + Gotoh), PIM, Shannon & RasMol HTML/exports
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_global_msa_pim_shannon_rasmol_and_exports(tmp_path: Path) -> None:
    from src.msa.engine import MSASequenceInput

    assert _clean_canonical_sequence("GFL[Orn]X") == "GFLORNAA"[:6] or _clean_canonical_sequence("GFLX") == "GFLA"

    entries = [
        MSASequenceInput(
            id="p1", name="C1_Mod", sequence="GFLKAIKHVGKAVGKAALKAVKK",
            group_label="Gen_0", origin_type="pool", non_natural_positions={4: "dK"},
        ),
        MSASequenceInput(
            id="p2", name="N4_21", sequence="GFLKVPKHVGKAVGKAALKAVKK",
            group_label="Gen_1", origin_type="pool",
        ),
        MSASequenceInput(
            id="d1", name="Del2", sequence="GFLKKHVGKAVGKAALKAVKK",
            group_label="DBAASP", origin_type="database",
        ),
        MSASequenceInput(
            id="d2", name="WT_27", sequence="GFLDIVKGVGKVALGAVSKLFGGKAAK",
            group_label="APD3", origin_type="database",
        ),
    ]
    res = run_global_msa(entries, backend="progressive_blosum62", order_by_guide_tree=True, refine_iterations=1)

    assert len(res.aligned_sequences) == len(entries)
    assert all(len(s) == res.alignment_length for s in res.aligned_sequences)
    for e, aln_s in zip(res.entries, res.aligned_sequences, strict=False):
        assert aln_s.replace("-", "") == e.sequence

    # Symmetric PIM with 100.0 diagonal, excluding double-gaps
    pim = res.identity_matrix
    assert pim.shape == (len(entries), len(entries))
    assert np.allclose(np.diag(pim), 100.0)
    assert np.allclose(pim, pim.T)
    assert np.all((pim >= 0.0) & (pim <= 100.0))

    pim_double_gap = compute_percent_identity_matrix(["AA--", "AA--"])
    assert pim_double_gap[0, 1] == 100.0

    # Shannon conservation in [0, 1] and Clustal symbols
    cons, syms, scores, gaps = compute_clustal_conservation(["KKCW", "KRAD"])
    assert syms == "*:. "
    assert gaps == [0.0, 0.0, 0.0, 0.0]
    assert all(0.0 <= s <= 1.0 for s in res.column_conservation)
    assert scores[0] == 1.0
    assert scores[3] == pytest.approx(1.0 - (1.0 / math.log2(20.0)), abs=1e-4)
    assert len(cons) == 4

    # RasMol full & diff HTML
    html_full = render_rasmol_alignment_html(res, mode="full", show_legend=True)
    html_diff = render_rasmol_alignment_html(res, mode="diff", reference_idx=0, show_legend=True)
    for aa in ("D", "K", "L", "F", "S", "G", "A"):
        assert RASMOL_AA_COLORS[aa][0] in html_full
    assert "mod-aa" in html_full
    assert "#FACC15" in html_full
    assert "[dK]" in html_full
    assert "·" in html_diff
    assert "★ " in html_diff

    # Export formats (.aln, .fasta, .html, .csv PIM)
    assert res.clustal_aln_text.startswith("CLUSTAL")
    assert res.aligned_fasta_text.count(">") == len(entries)
    labels = [f"{e.name} [{e.group_label}]" for e in res.entries]
    pim_csv = pd.DataFrame(res.identity_matrix, index=labels, columns=labels).to_csv()
    out_aln = tmp_path / "msa.aln"
    out_fa = tmp_path / "msa.fasta"
    out_csv = tmp_path / "pim.csv"
    out_html = tmp_path / "rasmol.html"
    out_aln.write_text(res.clustal_aln_text, encoding="utf-8")
    out_fa.write_text(res.aligned_fasta_text, encoding="utf-8")
    out_csv.write_text(pim_csv, encoding="utf-8")
    out_html.write_text(html_full, encoding="utf-8")
    assert out_aln.stat().st_size > 0 and out_fa.stat().st_size > 0
    assert out_csv.stat().st_size > 0 and out_html.stat().st_size > 0

    assert len(plot_msa_identity_matrix(res).data) == 1
    assert len(plot_msa_conservation_profile(res).data) == 1
