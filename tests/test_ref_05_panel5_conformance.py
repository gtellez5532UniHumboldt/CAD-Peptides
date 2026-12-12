"""Documentation-conformance & scientific-integrity audit suite for Panel 5 (`ref/05_panel5_validacion_3d_active_learning.md`).

Audited modules:
- `src/structure/folding.py`
- `src/structure/geometry.py`
- `src/structure/viewer.py`
- `src/al/csv_ingest.py`
- `src/al/wetlab_log.py`
- `src/al/acquisition.py`
- `src/al/bayesian_bo.py`

Verified discrepancies / audit notes against `ref/05_panel5_validacion_3d_active_learning.md`:
1. `src/al/bayesian_bo.py:138`: Bounds use `max(p5 + 0.5, p95)` in raw unscaled feature units,
   so bounded features like `hydrophobic_ratio` (`[0, 1]`) or `mu_h` can exceed physical range
   (e.g., `hydrophobic_ratio > 1.0` when `p5 > 0.5`).
2. `src/al/csv_ingest.py:470-562` vs `ref/05` §2.5: `ingest_wetlab_results_to_vault(retrain_suite=True)`
   only retrains `ConformalPLMSuite` and does not update `peptide_pool`; pool reconciliation is
   separated into `apply_wetlab_evidence_to_pool`, which overwrites `hc50_um` with `safety_ceil`
   (`min(HC50, CC50_healthy)`) and calls `apply_viability_filters_to_pool` while still evaluating
   predicted `acp_score`, `amp_ensemble_prob`, and `tox_hemo_sum`.
3. `src/al/csv_ingest.py:207`: Wide-format CSV ingestion stores `is_censored=True` if any column
   is censored, but `value_operator` only keeps the first non-None column's operator (`primary_op`).
4. `ui/sections/p5_active_learning.py:67-69`: Calls `rank_candidates_active_learning` without
   `engine`, so UI MaxMin diversity uses the 6 standardized M1 descriptors fallback rather than
   `ESM-2` embeddings described as primary in `ref/05` §2.4.
5. `src/structure/geometry.py:168-172` & `190-198`: Idealized builder places a single pseudo-`CB`
   atom at `_SIDECHAIN_RADIAL_OFFSET_A` (up to `3.55 Å` for Arg, unphysical for a `Cα–Cβ` bond
   but acting as sidechain centroid proxy), and resets `kink_origin = ca_local.copy()` per Proline,
   producing a spatial jump if a sequence contains >= 2 internal Prolines.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.al.acquisition import plot_active_learning_pareto, rank_candidates_active_learning
from src.al.bayesian_bo import suggest_bayesian_descriptor_targets
from src.al.csv_ingest import (
    _parse_censored_value,
    apply_wetlab_evidence_to_pool,
    generate_wetlab_assay_template_csv,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    summarize_wetlab_by_peptide,
)
from src.al.wetlab_log import AL_STRATEGIES, BAYESIAN_TARGET_FEATURES, WetLabAssayLog
from src.database_mod3 import PeptideVaultDB, compute_entry_m1_descriptors
from src.descriptors.scales import EISENBERG_SCALE
from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import load_monomer_dictionary, parse_batch_input
from src.models import PeptideRecord
from src.structure.folding import LocalESMFoldEngine, attach_structure_3d_to_record, predict_structure_3d
from src.structure.geometry import (
    AA3_TO_AA1,
    analyze_pdb_structure,
    build_idealized_alpha_helix_pdb,
)
from src.structure.viewer import HAS_PY3DMOL, build_3dmol_viewer_html, plot_structure_3d_plotly


@pytest.fixture(scope="module")
def monomer_dict() -> dict:
    return load_monomer_dictionary()


def _make_record(name: str, raw_seq: str, monomer_dict: dict) -> PeptideRecord:
    rec = parse_batch_input(f">{name}\n{raw_seq}")[0]
    enrich_peptide_record(rec, monomer_dict=monomer_dict)
    return rec


def _independent_pdb_geometry(pdb_text: str) -> Tuple[float, float, float]:
    """Independent NumPy verification of Rg, d_EE, and 3D-HM from PDB ATOM lines."""
    res_atoms: Dict[int, Tuple[str, np.ndarray, List[np.ndarray]]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        aname = line[12:16].strip()
        res_name = line[17:20].strip()
        res_seq = int(line[22:26].strip())
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        if res_seq not in res_atoms:
            res_atoms[res_seq] = (AA3_TO_AA1.get(res_name, "X"), xyz, [])
        if aname == "CA":
            res_atoms[res_seq] = (res_atoms[res_seq][0], xyz, res_atoms[res_seq][2])
        elif aname not in ("N", "C", "O", "OXT") and not aname.startswith("H"):
            res_atoms[res_seq][2].append(xyz)

    ordered = [res_atoms[k] for k in sorted(res_atoms)]
    ca = np.array([item[1] for item in ordered], dtype=float)
    sc = np.array([np.mean(item[2], axis=0) if item[2] else item[1] for item in ordered], dtype=float)
    hydro = np.array([EISENBERG_SCALE.get(item[0], 0.0) for item in ordered], dtype=float)

    ca_mean = np.mean(ca, axis=0)
    rg = float(np.sqrt(np.mean(np.sum((ca - ca_mean) ** 2, axis=1))))
    d_ee = float(np.linalg.norm(ca[-1] - ca[0]))

    _, svals, vt = np.linalg.svd(ca - ca_mean, full_matrices=False)
    axis = vt[0] / np.linalg.norm(vt[0]) if svals[0] > 1.3 * (svals[1] + 1e-6) else None
    mu = np.zeros(3, dtype=float)
    for i in range(len(ordered)):
        rel = sc[i] - ca_mean
        rad = rel - np.dot(rel, axis) * axis if axis is not None else rel
        if np.linalg.norm(rad) > 1e-6:
            mu += hydro[i] * (rad / np.linalg.norm(rad))
    hm_3d = float(np.linalg.norm(mu / len(ordered)))
    return rg, d_ee, hm_3d


def test_idealized_alpha_helix_independent_numpy_geometry_and_3dhm(monomer_dict: dict) -> None:
    """Independent analytical check of Rg, d_EE, 3D-HM > 0, and ~100% geometric helicity."""
    amp_rec = _make_record("C1_Amp", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)
    rep_amp = predict_structure_3d(amp_rec, backend="idealized", allow_network=False)

    rg_ref, dee_ref, hm3d_ref = _independent_pdb_geometry(rep_amp.pdb_text)
    assert abs(rep_amp.radius_of_gyration_a - rg_ref) < 0.02
    assert abs(rep_amp.end_to_end_distance_a - dee_ref) < 0.02
    assert abs(rep_amp.hydrophobic_moment_3d - hm3d_ref) < 0.01
    assert rep_amp.hydrophobic_moment_3d > 0.40
    assert rep_amp.helix_content_3d_pct == pytest.approx(100.0, abs=0.1)

    # Symmetric poly-Ala should have near-zero 3D-HM
    ala_pdb = build_idealized_alpha_helix_pdb("AAAAAAAAAAAAAAAAAAAAAAA")
    rep_ala = analyze_pdb_structure(ala_pdb, sequence="AAAAAAAAAAAAAAAAAAAAAAA", is_fallback=True)
    assert rep_ala.hydrophobic_moment_3d < 0.12
    assert rep_amp.hydrophobic_moment_3d > rep_ala.hydrophobic_moment_3d + 0.35

    # Internal Proline kink bends helix (reduces end-to-end distance relative to non-Proline)
    pro_pdb = build_idealized_alpha_helix_pdb("AAAAAAAAAAAAPAAAAAAAAAA")
    rep_pro = analyze_pdb_structure(pro_pdb, sequence="AAAAAAAAAAAAPAAAAAAAAAA", is_fallback=True)
    assert rep_pro.end_to_end_distance_a < rep_ala.end_to_end_distance_a

    # P1 fix: >= 2 internal Prolines preserve continuous CA(i)-CA(i+1) bond lengths (< 4.5 A)
    multi_pro_pdb = build_idealized_alpha_helix_pdb("AAAAAPAAAAAAAPAAAAAAA")
    ca_coords = [
        np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        for ln in multi_pro_pdb.splitlines()
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA"
    ]
    ca_steps = [float(np.linalg.norm(ca_coords[i + 1] - ca_coords[i])) for i in range(len(ca_coords) - 1)]
    assert all(3.0 <= d <= 4.5 for d in ca_steps), f"Discontinuous CA bond step across multi-Proline helix: {ca_steps}"


def test_idealized_fallback_honest_labeling_and_non_canonical_probe(
    monomer_dict: dict, tmp_path: Path
) -> None:
    """Verifies explicit non-ESMFold fallback labeling, [dK]/[Orn] boundary, >400 aa guard, and viewers."""
    mod_rec = _make_record("ModProbe", "Ac-GFLK[Orn]IKHVGKAVGKAAL[dK]AVKK-NH2", monomer_dict)
    rep = predict_structure_3d(
        mod_rec,
        backend="auto",
        cache_dir=tmp_path / "cache_3d",
        allow_network=False,
        allow_local_esmfold=False,
    )
    assert rep.is_fallback is True
    assert rep.source_backend == "Idealized_AlphaHelix_3D_Fallback"
    assert rep.mean_plddt is None
    assert "NOT AN ESMFOLD OR PEP-FOLD4 DE NOVO FOLDING PREDICTION" in rep.pdb_text
    assert any("respaldo" in w.lower() or "idealizado" in w.lower() for w in rep.warnings)
    assert any("l-aminoácidos estándar" in w.lower() or "no canónica" in w.lower() for w in rep.warnings)

    # Canonicalized L-aa PDB representation: `[Orn]`/`[dK]` map to canonical L-aa residue names (`LYS` or `ALA`)
    atom_lines = [ln for ln in rep.pdb_text.splitlines() if ln.startswith("ATOM")]
    res_names_by_pos = {int(ln[22:26]): ln[17:20].strip() for ln in atom_lines}
    assert all(len(rname) == 3 and rname in AA3_TO_AA1 for rname in res_names_by_pos.values())

    # Synchronize into record.helical
    attach_structure_3d_to_record(mod_rec, rep)
    assert mod_rec.helical.structure_3d_is_fallback is True
    assert mod_rec.helical.mean_plddt_3d is None
    assert mod_rec.helical.hydrophobic_moment_3d == rep.hydrophobic_moment_3d

    # Local ESMFold length boundary (> 400 residues) checked without model download
    eng = LocalESMFoldEngine()
    pdb_401, msg_401, _ = eng.fold_sequence("A" * 401, cache_dir=tmp_path / "cache_3d")
    assert pdb_401 is None
    assert "400" in msg_401

    fig = plot_structure_3d_plotly(rep, color_by="hydrophobicity")
    assert isinstance(fig, go.Figure) and len(fig.data) >= 3
    if HAS_PY3DMOL:
        html = build_3dmol_viewer_html(rep, color_scheme="hydrophobicity")
        assert "<div" in html or "3Dmol" in html


def test_wetlab_csv_censored_operators_gmmic_and_isolated_duckdb(
    monomer_dict: dict, tmp_path: Path
) -> None:
    """Verifies censored operators (>, >=, <, <=), independent GM-MIC, safety ceiling, and isolated DuckDB."""
    # Unit test all 4 censored operators + exact
    assert _parse_censored_value(">128") == (128.0, ">", True)
    assert _parse_censored_value(">=256 uM") == (256.0, ">", True)
    assert _parse_censored_value("<0.25") == (0.25, "<", True)
    assert _parse_censored_value("<=0.5") == (0.5, "<", True)
    assert _parse_censored_value("4-8") == (6.0, "=", False)

    seq1 = "GFLKAIKHVGKAVGKAALKAVKK"
    long_csv = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        f"DBTL-T1,CandA,{seq1},MIC,E. coli ATCC 25922,<=2.0,uM,Strain 1\n"
        f"DBTL-T1,CandA,{seq1},MIC,S. aureus ATCC 29213,8.0,uM,Strain 2\n"
        f"DBTL-T1,CandA,{seq1},MIC,P. aeruginosa PAO1,>=32.0,uM,Strain 3\n"
        f"DBTL-T1,CandA,{seq1},IC50_TUMOR,MCF-7,<10.0,uM,Tumor\n"
        f"DBTL-T1,CandA,{seq1},CC50_HEALTHY,PBMCs,>128,uM,Healthy cells\n"
        f"DBTL-T1,CandA,{seq1},HC50,hRBC,160.0,uM,Hemolysis\n"
    )
    recs, warns = parse_wetlab_assay_csv(long_csv, default_batch_id="DBTL-T1")
    assert len(recs) == 6
    assert not warns
    assert [r.value_operator for r in recs] == ["<", "=", ">", "<", ">", "="]
    assert [r.is_censored for r in recs] == [True, False, True, True, True, False]

    # Isolated DuckDB persistence & independent GM-MIC / safety ceiling verification
    assay_db_path = tmp_path / "wetlab_assays.duckdb"
    vault_db_path = tmp_path / "vault.duckdb"
    vault = PeptideVaultDB(db_path=vault_db_path)

    res = ingest_wetlab_results_to_vault(
        assay_records=recs,
        vault=vault,
        assay_log_path=assay_db_path,
        retrain_suite=False,
    )
    assert res["logged_count"] == 6
    assert res["consolidated_peptides"] == 1
    assert vault.count_entries() == 1

    log_df = WetLabAssayLog(db_path=assay_db_path).load_dataframe()
    assert len(log_df) == 6
    summary_df = summarize_wetlab_by_peptide(log_df)
    assert len(summary_df) == 1

    expected_gm_mic = math.exp((math.log(2.0) + math.log(8.0) + math.log(32.0)) / 3.0)
    row = summary_df.iloc[0]
    assert row["GM-MIC (µM)"] == pytest.approx(expected_gm_mic, rel=1e-2)
    assert row["Techo Seguridad (µM)"] == pytest.approx(128.0, abs=0.01)  # min(160.0, 128.0)
    assert row["SI Experimental"] == pytest.approx(128.0 / expected_gm_mic, abs=0.05)

    # Reconcile into peptide_pool preserving prediction_snapshot_pre_wetlab
    pool_rec = _make_record("CandA", seq1, monomer_dict)
    pre_hc50 = pool_rec.functional.hc50_um
    n_updated = apply_wetlab_evidence_to_pool([pool_rec], recs)
    assert n_updated == 1
    assert pool_rec.functional.is_experimental_ref is True
    assert pool_rec.functional.prediction_snapshot_pre_wetlab is not None
    assert pool_rec.functional.prediction_snapshot_pre_wetlab["hc50_um"] == pre_hc50
    assert pool_rec.functional.hc50_um == pytest.approx(128.0, abs=0.1)

    # Template generation works for both wide and long formats
    assert "mic_um,ic50_um" in generate_wetlab_assay_template_csv([pool_rec], template_format="wide")
    assert "assay_type,target_name" in generate_wetlab_assay_template_csv([pool_rec], template_format="long")

    # P1 fix: Wide CSV preserves per-endpoint censoring operators and highlights censored primary_op
    mixed_wide = (
        "batch_id,name,raw_sequence,mic_um,hc50_um,target_organisms,notes\n"
        f"DBTL-W,CandW,{seq1},8.0,>128,E. coli,Mixed censoring\n"
    )
    w_recs, _ = parse_wetlab_assay_csv(mixed_wide, default_batch_id="DBTL-W")
    assert len(w_recs) == 1
    assert w_recs[0].is_censored is True
    assert w_recs[0].value_operator == ">"
    assert w_recs[0].endpoint_operators == {"mic": "=", "hc50": ">"}


def test_active_learning_maxmin_beats_redundant_clustering(monomer_dict: dict) -> None:
    """Verifies MaxMin diverse batch selection avoids cluster collapse compared to greedy top-K."""
    assert set(AL_STRATEGIES.keys()) == {"balanced", "exploitation", "exploration"}

    # Cluster A: 4 near-identical lysine/leucine peptides with highest individual acquisition (~0.88)
    cluster_seqs = [
        "GFLKAIKHVGKAVGKAALKAVKK",
        "GFLKAIKHVGKAVGKAALKAVKR",
        "GFLKAIKHVGKAVGKAALRAVKK",
        "GFLKAIKHVGKAVGKAALRAVKR",
    ]
    # Cluster B: 2 chemically distinct shorter/arginine-tryptophan-rich peptides with slightly lower score (~0.76)
    diverse_seqs = [
        "RRWWRRWRRWWK",
        "KWKWKWKWKWRR",
    ]

    def _configure_al_fields(rec: PeptideRecord, desirability: float) -> None:
        rec.developability.developability_pass = True
        rec.developability.max_aggregation_window = 0.5
        rec.developability.solubility_score = 0.75
        rec.developability.spps_difficulty_score = 20.0
        rec.functional.plm_model_id = "stub_conformal"
        rec.functional.acp_ci_low = 2.4
        rec.functional.acp_ci_high = 2.7
        rec.functional.amp_ci_low = 0.70
        rec.functional.amp_ci_high = 0.90
        rec.functional.hc50_ci_low = 140.0
        rec.functional.hc50_ci_high = 200.0
        rec.functional.epistemic_disagreement = 0.05
        rec.functional.desirability_score = desirability
        rec.functional.conservative_desirability = desirability
        rec.functional.passes_exclusion_filters = True
        rec.functional.ad_status = "In-Domain"

    pool: List[PeptideRecord] = []
    for idx, seq in enumerate(cluster_seqs):
        rec = _make_record(f"ClusterA_{idx}", seq, monomer_dict)
        _configure_al_fields(rec, 0.90 - 0.002 * idx)
        pool.append(rec)

    for idx, seq in enumerate(diverse_seqs):
        rec = _make_record(f"DiverseB_{idx}", seq, monomer_dict)
        _configure_al_fields(rec, 0.78 - 0.005 * idx)
        pool.append(rec)

    ranked = rank_candidates_active_learning(pool, batch_size=3, strategy="balanced")
    selected = [c for c in ranked if c.selected_for_batch]
    assert len(selected) == 3

    # Greedy top-3 by raw acquisition_score alone would pick 3 ClusterA clones.
    greedy_top3_names = {
        c.name for c in sorted(ranked, key=lambda x: x.acquisition_score, reverse=True)[:3]
    }
    assert all(name.startswith("ClusterA_") for name in greedy_top3_names)

    # MaxMin diverse selection MUST pull in at least one DiverseB candidate
    selected_names = {c.name for c in selected}
    assert any(name.startswith("DiverseB_") for name in selected_names), (
        f"MaxMin failed to diversify beyond ClusterA: {selected_names}"
    )
    assert selected[0].batch_rank == 1 and selected[0].diversity_gain == 1.0
    assert any(c.diversity_gain > 0.5 for c in selected[1:])
    assert isinstance(plot_active_learning_pareto(ranked), go.Figure)


def test_optuna_bo_minimum_sample_boundaries_and_wetlab_surrogate(monomer_dict: dict) -> None:
    """Verifies Optuna NSGA-II minimum sample thresholds (n<8, hc50<6, n>=8) and BO output schema."""
    seqs = [
        "GFLKAIKHVGKAVGKAALKAVKK",
        "GFLKVPKHVGKAVGKAALKAVKK",
        "GFLKSIKHVGKAVGKAALKAVKK",
        "GFLKHWKHLGKGLGKALKAFKK",
        "KLAKLAKKLAKLAK",
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
        "ILPWKWPWWPWRR",
        "GFLGSLLKTGLKVGSNLL",
        "AKRHHGYKRKFH",
    ]
    rng = np.random.default_rng(42)
    entries = []
    for idx, seq in enumerate(seqs):
        is_wl = idx < 3
        hc50_val = float(rng.uniform(70.0, 220.0)) if idx < 7 else None
        ent = compute_entry_m1_descriptors(
            db_id=f"BO-{idx}",
            name=f"Pep_{idx}",
            sequence=seq,
            source_db="WetLab_R1" if is_wl else "DBAASP",
            activity_category="Dual AMP+ACP" if idx % 2 == 0 else "AMP",
            reported_mic_um=float(rng.uniform(2.0, 16.0)),
            reported_ic50_um=float(rng.uniform(4.0, 20.0)),
            reported_hc50_um=hc50_val,
        )
        entries.append(ent.__dict__)

    full_df = pd.DataFrame(entries)

    # Boundary 1: n < 8 rows
    res_small = suggest_bayesian_descriptor_targets(full_df.iloc[:7].copy(), n_trials=20)
    assert res_small["suggestions"] == []
    assert "n < 8" in res_small["optimizer_backend"]

    # Boundary 2: < 3 BAYESIAN_TARGET_FEATURES columns
    res_few_cols = suggest_bayesian_descriptor_targets(
        full_df[["net_charge_ph7_4", "mu_h", "activity_category", "source_db"]].copy()
    )
    assert res_few_cols["suggestions"] == []

    # Boundary 3: n >= 8 rows but < 6 non-null HC50 values -> triggers linear HC50 fallback heuristic
    df_low_hc = full_df.copy()
    df_low_hc.loc[4:, "reported_hc50_um"] = np.nan
    res_low_hc = suggest_bayesian_descriptor_targets(df_low_hc, n_trials=20, n_suggestions=3, random_seed=42)
    assert len(res_low_hc["suggestions"]) >= 1

    # Boundary 4: Full Optuna NSGAIISampler path (n=10, >=6 HC50, 3 WetLab rows)
    res_ok = suggest_bayesian_descriptor_targets(
        full_df,
        targeting_mode="MIXED_DUAL",
        n_trials=25,
        n_suggestions=4,
        random_seed=42,
    )
    assert res_ok["n_experimental_rows"] == 10
    assert res_ok["n_wetlab_rows"] == 3
    sugs = res_ok["suggestions"]
    assert 1 <= len(sugs) <= 4
    for i, sug in enumerate(sugs, start=1):
        assert sug.suggestion_id == f"BO-{i:02d}"
        assert 0.0 <= sug.predicted_potency <= 1.0
        assert 10.0 <= sug.predicted_hc50_um <= 420.0
        assert 0.0 <= sug.ad_support_score <= 1.0
        assert set(sug.target_descriptors.keys()) == set(BAYESIAN_TARGET_FEATURES)
        assert 0.0 <= float(sug.target_descriptors["hydrophobic_ratio"]) <= 1.0
        assert 0.0 <= float(sug.target_descriptors["mu_h"]) <= 1.6

    # Physical domain clamping even when all rows share hydrophobic_ratio > 0.5
    high_hr_df = full_df.copy()
    high_hr_df["hydrophobic_ratio"] = 0.85
    res_clamped = suggest_bayesian_descriptor_targets(
        high_hr_df, targeting_mode="MIXED_DUAL", n_trials=20, n_suggestions=3, random_seed=42
    )
    for sug in res_clamped["suggestions"]:
        assert 0.0 <= float(sug.target_descriptors["hydrophobic_ratio"]) <= 1.0
