"""Conformance and scientific-integrity audit suite for ref/02_modulo2_prediccion_funcional_plm_conformal.md.

Covers:
- First-principles verification of Cavaco serum half-life (t1/2) & chemical stabilization multipliers
- Derringer-Suich desirability (D and D_cons), TARGETING_PROFILES weights, Selectivity Index, FilterConfig
- Cluster-aware splitting (<=40% identity, zero cluster leakage) & Split Conformal Prediction + AD
- Chiral ECFP6 sensitivity (dK vs K) vs training-time canonicalization bias probe
- Anti-reward-hacking guard on degenerate poly-K / poly-W / poly-R sequences
- CONNECTOR_METADATA web-only honesty & 12-vs-13 connector count discrepancy audit
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.acp_benchmarks import load_acp_benchmark_dataframes
from src.descriptors_mod1 import enrich_peptide_record
from src.developability import PROTEASE_BLOCKING_NNAAS
from src.embeddings_plm import (
    ESM2_EMBED_DIM,
    HAS_RDKIT_FP,
    PLMEmbeddingEngine,
    compute_rdkit_morgan_fingerprint,
    extract_hybrid_feature_matrix,
)
from src.external_predictors import (
    CONNECTOR_METADATA,
    CONNECTOR_ORDER,
    get_external_predictors_status,
)
from src.functional.connectors import (
    _IMPLEMENTED_EXTERNAL_ADAPTERS,
    CAVACO_NON_POLAR_SET,
    HemoPI2Connector,
    _compute_anti_reward_hack_penalty,
    compute_cavaco_half_life_detailed,
)
from src.functional.fusion import (
    TARGETING_PROFILES,
    apply_conformal_plm_result_to_record,
    apply_viability_filters_to_pool,
    compute_derringer_suich_desirability,
    evaluate_peptide_functional,
    evaluate_pool_with_plm_conformal,
    evaluate_viability_rules,
    fuse_functional_predictions,
    get_targeting_weights,
)
from src.functional.plots import (
    HAS_PLOTLY,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
)
from src.ingest_panel0 import build_peptide_smiles, load_monomer_dictionary, parse_modified_sequence_string
from src.ml_predictors_mod2 import (
    CURATED_NEGATIVE_CONTROLS,
    ConformalPLMPredictorSuite,
    ConformalPredictionResult,
    _finite_sample_conformal_quantile,
    build_physchem_feature_vector,
    cluster_sequences_by_identity,
    split_clusters_train_calibration,
)
from src.models import DevelopabilityReport, FilterConfig, PeptideRecord
from src.vault.chemspace import compute_pairwise_identity_pct


def _build_enriched_record(raw_seq: str, name: str = "TestPep") -> PeptideRecord:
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


def _make_offline_plm_engine(tmp_path: Path) -> PLMEmbeddingEngine:
    return PLMEmbeddingEngine(
        model_id="offline/nonexistent-esm2-audit",
        cache_path=tmp_path / "esm2_audit_cache.duckdb",
        prefer_cuda=False,
        allow_download=False,
    )


def _make_synthetic_vault_df(n_per_group: int = 12) -> pd.DataFrame:
    """Builds a diverse multi-cluster synthetic DataFrame with >=25 HC50 rows for strict masking."""
    templates = [
        ("Dual", "Dual AMP+ACP", "DBAASP", "GFLKAIKHVGKAVGKAALKAVKK", 3.5, 9.0, 185.0),
        ("ACP", "ACP", "CancerPPD", "KWKLFKKIEKVGQNIRDGIIKAGP", 14.0, 7.5, 165.0),
        ("AMP", "AMP", "APD3", "GIGKFLHSAKKFGKAFVGEIMNS", 4.0, None, 210.0),
        ("Tox", "Hemolytic/Toxic", "DBAASP", "GIGAVLKVLTTGLPALISWIKRKRQQ", 12.0, 18.0, 22.0),
        ("Neg", "AMP", "DRAMP", "RPPGFSPFRGSAGSQTNG", None, None, 350.0),
    ]
    aa_pool = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(2026)
    rows = []
    for idx in range(n_per_group):
        for tag, cat, src, base, mic, ic50, hc50 in templates:
            chars = list(base)
            pos = (idx * 3) % len(chars)
            chars[pos] = aa_pool[(idx + pos) % len(aa_pool)]
            if idx >= 1:
                pos2 = (idx * 5 + 1) % len(chars)
                chars[pos2] = aa_pool[(idx * 7 + 3) % len(aa_pool)]
            seq = "".join(chars)
            noise = float(rng.uniform(-3.0, 3.0))
            rows.append(
                {
                    "db_id": f"{tag}_{idx}",
                    "name": f"{tag}_{idx}",
                    "sequence": seq,
                    "source_db": "WetLab_Audit" if (idx == 0 and tag == "Dual") else src,
                    "activity_category": cat,
                    "reported_mic_um": mic,
                    "reported_ic50_um": ic50,
                    "reported_hc50_um": max(10.0, hc50 + noise) if hc50 is not None else None,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Cavaco serum half-life equation (first-principles + stabilization)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seq", "pi_val", "expected_w", "expected_y", "expected_ip"),
    [
        ("GFLKAIKHVGKAVGKAALKAVKK", 11.58, 0, 0, 1),
        ("GFLKHWKHLGKGLGKALKAFKK", 11.58, 1, 0, 1),
        ("YYAAKKDD", 8.50, 0, 1, 0),
        ("YAAKKDD", 10.00, 0, 0, 0),  # Boundary: pI == 10.0 is NOT > 10.0; 1 Tyr is NOT >= 2
        ("WYYAAAA", 10.01, 1, 1, 1),  # Boundary: pI > 10.0, W >= 1, Y >= 2
    ],
)
def test_cavaco_half_life_first_principles(
    seq: str, pi_val: float, expected_w: int, expected_y: int, expected_ip: int
) -> None:
    res = compute_cavaco_half_life_detailed(seq, pi_value=pi_val)
    np_pct = 100.0 * sum(1 for aa in seq if aa in CAVACO_NON_POLAR_SET) / len(seq)
    expected_ln = (
        2.226
        + 0.053 * np_pct
        - 1.515 * expected_w
        + 1.290 * expected_y
        - 1.052 * expected_ip
    )
    expected_t = math.exp(expected_ln)

    assert res["w_flag"] == expected_w
    assert res["y_flag"] == expected_y
    assert res["ip_flag"] == expected_ip
    assert res["np_pct"] == pytest.approx(np_pct, abs=1e-9)
    assert res["ln_t_half"] == pytest.approx(expected_ln, abs=1e-9)
    assert res["t_half_min"] == pytest.approx(expected_t, rel=1e-9)
    assert res["t_half_modified_min"] == pytest.approx(expected_t, rel=1e-9)


@pytest.mark.unit
def test_cavaco_stabilization_multipliers_and_case_sensitivity_quirk() -> None:
    seq = "GFLKAIKHVGKAVGKAALKAVKK"  # length = 23
    base = compute_cavaco_half_life_detailed(seq, pi_value=11.58)["t_half_min"]

    nnaas = {4: "dK", 8: "Orn", 12: "dK"}
    prot_pct = 60.0
    detailed = compute_cavaco_half_life_detailed(
        seq,
        pi_value=11.58,
        n_term_mod="Ac",
        c_term_mod="NH2",
        non_natural_positions=nnaas,
        proteolysis_protection_pct=prot_pct,
    )
    d_mult = 1.0 + 2.5 * min(1.0, 2 / len(seq)) + 0.10 * (min(2, 3) / 3.0)
    nnaa_mult = 1.0 + 1.15 * min(1.0, 1 / len(seq))
    prot_mult = 1.0 + 0.25 * (prot_pct / 100.0)
    expected = base * 1.35 * 1.25 * d_mult * nnaa_mult * prot_mult
    assert detailed["t_half_modified_min"] == pytest.approx(expected, rel=1e-9)

    bool_d = compute_cavaco_half_life_detailed(seq, pi_value=11.58, has_d_amino_acids=True)
    assert bool_d["t_half_modified_min"] == pytest.approx(base * 1.35, rel=1e-9)

    # P1 fix: connectors.py uses case-insensitive str(mod).lower().startswith("d"), matching fusion.py
    upper_d = compute_cavaco_half_life_detailed(seq, pi_value=11.58, non_natural_positions={4: "DK"})
    assert upper_d["t_half_modified_min"] > base
    assert "Orn" in PROTEASE_BLOCKING_NNAAS


# ---------------------------------------------------------------------------
# 2. Derringer-Suich (D, D_cons), TARGETING_PROFILES, SI & FilterConfig
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_filter_config_and_targeting_profiles_conformance() -> None:
    cfg = FilterConfig()
    assert cfg.min_acp_score == 2.5
    assert cfg.min_amp_prob == 0.75
    assert cfg.max_tox_hemo_sum == 0.7
    assert cfg.min_hc50_um == 120.0
    assert cfg.targeting_mode == "MIXED_DUAL"
    assert cfg.exclude_out_of_domain is True

    expected_profiles = {
        "MIXED_DUAL": {"acp": 0.25, "amp": 0.25, "safety_tox_hemo": 0.20, "hc50": 0.20, "half_life": 0.10},
        "AMP_FOCUSED": {"amp": 0.35, "safety_tox_hemo": 0.25, "hc50": 0.25, "half_life": 0.10, "acp": 0.05},
        "ACP_FOCUSED": {"acp": 0.38, "safety_tox_hemo": 0.25, "hc50": 0.25, "half_life": 0.07, "amp": 0.05},
    }
    assert set(TARGETING_PROFILES.keys()) == set(expected_profiles.keys())
    for mode, expected_w in expected_profiles.items():
        w = get_targeting_weights(mode)
        assert w == expected_w
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.unit
def test_derringer_suich_desirability_and_selectivity_first_principles() -> None:
    acp_val, tox_hemo_val, hc50_val, amp_val, t_half = 2.60, 0.35, 180.0, 0.88, 22.0
    d_val, indiv = compute_derringer_suich_desirability(
        acp_score=acp_val,
        tox_hemo_sum=tox_hemo_val,
        hc50_um=hc50_val,
        amp_prob=amp_val,
        half_life_min=t_half,
        targeting_mode="MIXED_DUAL",
    )

    d_acp = max(0.02, ((acp_val - 1.80) / (2.85 - 1.80)) ** 1.2)
    d_saf = max(0.02, ((0.85 - tox_hemo_val) / (0.85 - 0.20)) ** 1.2)
    d_hc = max(0.02, (hc50_val - 80.0) / (280.0 - 80.0))
    d_amp = max(0.02, (amp_val - 0.50) / (0.95 - 0.50))
    d_hl = max(0.02, ((t_half - 5.0) / (40.0 - 5.0)) ** 0.8)
    weights = get_targeting_weights("MIXED_DUAL")
    expected_d = math.exp(
        weights["acp"] * math.log(d_acp)
        + weights["safety_tox_hemo"] * math.log(d_saf)
        + weights["hc50"] * math.log(d_hc)
        + weights["amp"] * math.log(d_amp)
        + weights["half_life"] * math.log(d_hl)
    )
    assert indiv["acp"] == pytest.approx(d_acp, rel=1e-9)
    assert indiv["safety_tox_hemo"] == pytest.approx(d_saf, rel=1e-9)
    assert d_val == pytest.approx(expected_d, rel=1e-9)

    # Boundary saturation: worst <= low -> 0.02; ideal >= target -> 1.0
    d_floor, _ = compute_derringer_suich_desirability(1.0, 1.5, 20.0, 0.1, 1.0)
    assert d_floor == pytest.approx(0.02, rel=1e-9)
    d_ceil, _ = compute_derringer_suich_desirability(3.0, 0.1, 350.0, 0.99, 60.0)
    assert d_ceil == pytest.approx(1.0, rel=1e-9)

    # Targeting modes in evaluate_viability_rules + Selectivity Index
    pass_amp, _ = evaluate_viability_rules(
        acp_score=1.2, tox_hemo_sum=0.3, hc50_um=150.0, filter_cfg=FilterConfig(targeting_mode="AMP_FOCUSED"), amp_prob=0.85
    )
    assert pass_amp is True
    pass_acp, _ = evaluate_viability_rules(
        acp_score=2.7, tox_hemo_sum=0.3, hc50_um=150.0, filter_cfg=FilterConfig(targeting_mode="ACP_FOCUSED"), amp_prob=0.20
    )
    assert pass_acp is True
    pass_dual, reasons = evaluate_viability_rules(
        acp_score=2.5, tox_hemo_sum=0.7, hc50_um=120.0, filter_cfg=FilterConfig(targeting_mode="MIXED_DUAL"), amp_prob=0.75
    )
    assert pass_dual is False and len(reasons) == 4  # strict inequalities (< / >)


@pytest.mark.unit
def test_conformal_conservative_desirability_ad_gate_and_plots() -> None:
    rec_in = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="InDom")
    rec_ood = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="OOD")

    conf_in = ConformalPredictionResult(
        acp_prob=0.92, acp_ci_low=0.80, acp_ci_high=0.98,
        amp_prob=0.90, amp_ci_low=0.78, amp_ci_high=0.97,
        tox_prob=0.12, tox_ci_high=0.22,
        hc50_um=210.0, hc50_ci_low=140.0, hc50_ci_high=310.0,
        ad_distance=0.09, ad_status="In-Domain", conformal_alpha=0.10, embedding_backend="Fallback_320d",
    )
    conf_ood = ConformalPredictionResult(
        acp_prob=0.92, acp_ci_low=0.70, acp_ci_high=0.99,
        amp_prob=0.90, amp_ci_low=0.68, amp_ci_high=0.99,
        tox_prob=0.12, tox_ci_high=0.30,
        hc50_um=210.0, hc50_ci_low=110.0, hc50_ci_high=360.0,
        ad_distance=0.65, ad_status="Out-of-Domain", conformal_alpha=0.10, embedding_backend="Fallback_320d",
    )

    cfg = FilterConfig()
    apply_conformal_plm_result_to_record(rec_in, conf_in, filter_cfg=cfg)
    apply_conformal_plm_result_to_record(rec_ood, conf_ood, filter_cfg=cfg)

    assert rec_in.functional.passes_exclusion_filters is True
    assert rec_ood.functional.passes_exclusion_filters is False
    assert any("Fuera de Dominio" in r for r in rec_ood.functional.filter_reasons)
    assert rec_in.functional.conservative_desirability <= rec_in.functional.desirability_score
    assert rec_ood.functional.conservative_desirability < rec_in.functional.conservative_desirability

    # Selectivity Index first-principles check: HC50 / min(MIC_est, IC50_est)
    eff_pot = min(rec_in.functional.estimated_mic_um, rec_in.functional.estimated_ic50_um)
    assert rec_in.functional.selectivity_index == pytest.approx(rec_in.functional.hc50_um / max(0.5, eff_pot), abs=0.05)

    # exclude_out_of_domain=False lifts the AD exclusion gate
    viable, _ = apply_viability_filters_to_pool([rec_ood], FilterConfig(exclude_out_of_domain=False))
    assert len(viable) == 1

    # Fusion priority: published > PLM
    rec_in.functional.channel_predictions["anticp2_acp"] = 0.91
    rec_in.functional.channel_predictions["hemopi2_hc50"] = 250.0
    rec_in.functional.channel_predictions["hemopi2_hemo"] = 0.15
    rec_in.functional.channel_predictions["macrel_amp"] = 0.94
    rec_in.functional.channel_predictions["toxinpred3_tox"] = 0.08
    fuse_functional_predictions(rec_in, filter_cfg=cfg)
    assert rec_in.functional.hc50_um == pytest.approx(250.0, abs=0.1)
    assert rec_in.functional.prediction_source == "Published_Local_Models_Batch+Conformal"

    if HAS_PLOTLY:
        assert len(plot_viability_quadrants([rec_in, rec_ood], cfg).data) >= 1
        assert len(plot_multiobjective_radar([rec_in, rec_ood]).data) == 2
        assert len(plot_redundant_predictors_comparison([rec_in], "ACP").data) == 6
        assert len(plot_redundant_predictors_comparison([rec_in], "AMP").data) == 6
        assert len(plot_xdeep_acpep_tissues_heatmap([rec_in]).data) == 1
        assert len(plot_pyampa_strain_heatmap([rec_in]).data) == 1
        assert len(plot_cavaco_halflife_breakdown([rec_in]).data) == 1


# ---------------------------------------------------------------------------
# 3. Cluster-aware splitting (<= 40% identity, zero leakage) & Conformal AD
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cluster_aware_split_zero_leakage_below_40_pct() -> None:
    seqs = [
        "GFLKAIKHVGKAVGKAALKAVKK",
        "GFLKVPKHVGKAVGKAALKAVKK",
        "GFLKSIKHVGKAVGKAALKAVKK",
        "KWKLFKKIEKVGQNIRDGIIKAGP",
        "KWKVFKKIEKMGRNIRNGIVKAGP",
        "RPPGFSPFRGSAGSQTNG",
        "QGPWLEEEEEAYGWMDF",
        "CYIQNCPLGAKAKAK",
        "DSEAGSTDNQESAGTDNE",
        "GPPGPPGPPGPPGPPGPP",
    ]
    cids = cluster_sequences_by_identity(seqs, identity_threshold_pct=40.0)
    assert cids[0] == cids[1] == cids[2]
    assert cids[3] == cids[4]

    train_idx, cal_idx = split_clusters_train_calibration(cids, cal_fraction=0.28, random_seed=42)
    assert set(cids[i] for i in train_idx).isdisjoint({cids[i] for i in cal_idx})
    for ti in train_idx:
        for ci in cal_idx:
            assert compute_pairwise_identity_pct(seqs[ti], seqs[ci]) < 40.0

    # Finite-sample conformal quantile check
    scores = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    q_90 = _finite_sample_conformal_quantile(scores, alpha=0.10)
    assert q_90 == pytest.approx(0.50, abs=1e-9)  # ceil(11*0.9)/10 = 1.0 -> max element


@pytest.mark.unit
def test_conformal_suite_offline_training_and_benchmark_dedup(tmp_path: Path) -> None:
    db_df = _make_synthetic_vault_df(n_per_group=10)
    eng = _make_offline_plm_engine(tmp_path)
    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    meta = suite.fit_from_dataframe(db_df, engine=eng, include_curated_negatives=True)

    assert suite.is_fitted is True
    assert meta["coverage_target"] == 0.90
    assert meta["n_clusters"] >= 4
    assert len(CURATED_NEGATIVE_CONTROLS) == 18

    # Evaluate pool through evaluate_pool_with_plm_conformal (no HF download)
    rec = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="C1")
    rec_ood = _build_enriched_record("CCCCCCCCCCCCCCCCCCCC", name="PolyC")
    evaluate_pool_with_plm_conformal([rec, rec_ood], conformal_suite=suite, filter_cfg=FilterConfig(), engine=eng)
    assert rec.functional.ad_status in ("In-Domain", "Borderline", "Out-of-Domain")
    assert rec_ood.functional.ad_distance > rec.functional.ad_distance

    # Verify benchmark loader leak-free deduplication using tmp_path fixtures
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    (bench_dir / "macppred2_train.fasta").write_text(">positive_1\nGFLKAIKHVGKAVGKAALKAVKK\n", encoding="utf-8")
    (bench_dir / "macppred2_independent.fasta").write_text(
        ">positive_dup\nGFLKAIKHVGKAVGKAALKAVKK\n>negative_new\nRPPGFSPFRGSAGSQTNG\n", encoding="utf-8"
    )
    (bench_dir / "anticp2_neg_train_main.txt").write_text("GIGKFLHSAKKFGKAFVGEIMNS\n", encoding="utf-8")
    (bench_dir / "anticp2_neg_train_alternate.txt").write_text("DSEAGSTDNQESAGTDNE\n", encoding="utf-8")

    tr_df, ho_df = load_acp_benchmark_dataframes(bench_dir)
    assert set(tr_df["sequence"]).isdisjoint(set(ho_df["sequence"]))
    amp_row = tr_df[tr_df["sequence"] == "GIGKFLHSAKKFGKAFVGEIMNS"].iloc[0]
    assert int(amp_row["is_acp"]) == 0 and int(amp_row["is_amp"]) == 1


# ---------------------------------------------------------------------------
# 4. Chiral ECFP6 sensitivity (dK vs K) vs canonicalization bias probe
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_chiral_ecfp6_distinguishes_dk_vs_k_and_canonicalization_bias_probe(tmp_path: Path) -> None:
    if not HAS_RDKIT_FP:
        pytest.skip("RDKit fingerprint generator unavailable in environment")

    monomers = load_monomer_dictionary()
    _, ci_l = parse_modified_sequence_string("GFLKAIKHVGKAVGKAALKAVKK", monomer_dict=monomers)
    _, ci_d = parse_modified_sequence_string("GFL[dK]AIKHVGKAVGKAALKAVKK", monomer_dict=monomers)
    _, ci_orn = parse_modified_sequence_string("GFL[Orn]AIKHVGKAVGKAALKAVKK", monomer_dict=monomers)

    fp_l = compute_rdkit_morgan_fingerprint(ci_l.smiles, radius=3, n_bits=128)
    fp_d = compute_rdkit_morgan_fingerprint(ci_d.smiles, radius=3, n_bits=128)
    fp_orn = compute_rdkit_morgan_fingerprint(ci_orn.smiles, radius=3, n_bits=128)

    assert fp_l.shape == (128,)
    assert not np.array_equal(fp_l, fp_d)
    assert not np.array_equal(fp_l, fp_orn)

    # Probe training canonicalization bias:
    # _build_training_rows + fit_from_dataframe ignore modification_signature and build
    # canonical L-SMILES for all db_df rows (src/ml_predictors_mod2.py:388,692).
    # At inference time, predict_batch uses modified SMILES -> shifts AD distance & Morgan block
    # without chiral training signal.
    eng = _make_offline_plm_engine(tmp_path)
    db_df = _make_synthetic_vault_df(n_per_group=6)
    db_df["modification_signature"] = "4:dK"
    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    suite.fit_from_dataframe(db_df, engine=eng, include_curated_negatives=True)

    rec_l = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="L_form")
    rec_d = _build_enriched_record("GFL[dK]AIKHVGKAVGKAALKAVKK", name="D_form")
    feats = extract_hybrid_feature_matrix(
        [rec_l.canonical_sequence, rec_d.canonical_sequence],
        smiles_list=[rec_l.chem_info.smiles, rec_d.chem_info.smiles],
        physchem_matrix=np.vstack(
            [
                build_physchem_feature_vector(rec_l.descriptors, rec_l.helical),
                build_physchem_feature_vector(rec_d.descriptors, rec_d.helical),
            ]
        ),
        engine=eng,
    )
    assert feats["hybrid"].shape == (2, ESM2_EMBED_DIM + 128 + 12)
    assert np.allclose(feats["esm2"][0], feats["esm2"][1])  # ESM-2 blind to chirality
    assert not np.allclose(feats["morgan"][0], feats["morgan"][1])  # Chiral ECFP6 detects [dK]

    preds = suite.predict_batch(
        [rec_l.canonical_sequence, rec_d.canonical_sequence],
        [rec_l.descriptors, rec_d.descriptors],
        [rec_l.helical, rec_d.helical],
        smiles_list=[rec_l.chem_info.smiles, rec_d.chem_info.smiles],
        engine=eng,
    )
    assert preds[0].ad_distance != preds[1].ad_distance


# ---------------------------------------------------------------------------
# 5. Anti-reward-hacking guard & CONNECTOR_METADATA honesty audit
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("homopolymer", ["K" * 20, "W" * 20, "R" * 20])
def test_anti_reward_hacking_penalizes_degenerate_homopolymers(homopolymer: str) -> None:
    rec = _build_enriched_record(homopolymer, name=f"Poly_{homopolymer[0]}")
    assert rec.functional.anti_reward_hack_penalty == pytest.approx(0.60, abs=1e-3)
    assert rec.functional.acp_score < 1.0
    assert rec.functional.amp_ensemble_prob < 0.30
    assert rec.functional.passes_exclusion_filters is False

    # Direct check of _compute_anti_reward_hack_penalty cap at 0.60
    pen = _compute_anti_reward_hack_penalty(
        homopolymer,
        rec.descriptors,
        rec.helical,
        DevelopabilityReport(max_aggregation_window=2.0, solubility_score=0.1),
    )
    assert pen == 0.60

    # P1 fix: Trps in excess penalize HemoPI2 HC50 so degenerate W*20 does not yield safe HC50 > 120 uM
    if homopolymer.startswith("W"):
        _, hc50_w, _ = HemoPI2Connector.predict(
            homopolymer, rec.descriptors, rec.helical, anti_reward_hack_penalty=pen
        )
        assert hc50_w < 120.0


@pytest.mark.unit
def test_connector_metadata_web_only_honesty_and_count_discrepancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.external_predictors.PREDICTORS_ROOT", tmp_path / "no_sidecars")
    monkeypatch.setattr("src.functional_mod2.shutil.which", lambda _name: None)

    # P2 fix: docstrings updated to "13 conectores" matching CONNECTOR_ORDER/CONNECTOR_METADATA
    from src.functional_mod2 import get_connectors_status

    assert "13 conectores" in (get_connectors_status.__doc__ or "")
    assert "13 conectores" in (get_external_predictors_status.__doc__ or "")
    assert len(CONNECTOR_ORDER) == 13
    assert len(CONNECTOR_METADATA) == 13
    assert len(_IMPLEMENTED_EXTERNAL_ADAPTERS) == 7

    status = get_external_predictors_status(root=tmp_path / "no_sidecars", which_fn=lambda _n: None)
    web_only = ("mlacp2", "xdeep_acpep", "acp_bc", "ennaact", "campr4", "dbaasp_pga")
    for key in web_only:
        assert CONNECTOR_METADATA[key]["has_external_adapter"] is False
        assert status[key]["has_external_adapter"] is False
        assert status[key]["external_installed"] is False
        assert status[key]["is_heuristic_only"] is True
        assert "Sin adaptador local" in status[key]["active_backend"]

    # Evaluate functional fallback path and check chemistry_gap_flags honesty
    rec_mod = _build_enriched_record("Ac-GFL[dK]AIKHVGKAVGKAALKAVKK-NH2", name="ModProbe")
    func = evaluate_peptide_functional(
        rec_mod.descriptors,
        rec_mod.helical,
        canonical_sequence=rec_mod.canonical_sequence,
        n_term_mod=rec_mod.chem_info.n_term_mod,
        c_term_mod=rec_mod.chem_info.c_term_mod,
        has_d_amino_acids=True,
        non_natural_positions=rec_mod.chem_info.non_natural_positions,
        developability=rec_mod.developability,
        anticp2_batch_fn=lambda _seqs, **_kw: {},
        toxinpred3_batch_fn=lambda _seqs, **_kw: {},
    )
    assert func.is_heuristic_fallback is True
    assert len(func.chemistry_gap_flags) >= 3
    # P1 fix: mtl_tox satisfies has_pub_tox for Published_Local_Models_Batch promotion
    from src.functional_mod2 import fuse_functional_predictions

    rec_mtl = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="MTL_Tox")
    rec_mtl.functional.channel_predictions = {
        "mtl_acp": 0.90,
        "mtl_tox": 0.10,
        "macrel_amp": 0.88,
        "hemopi2_hc50": 180.0,
    }
    fuse_functional_predictions(rec_mtl)
    assert rec_mtl.functional.prediction_source == "Published_Local_Models_Batch"
    assert build_peptide_smiles("GFLKK", monomer_dict=load_monomer_dictionary()) != ""
