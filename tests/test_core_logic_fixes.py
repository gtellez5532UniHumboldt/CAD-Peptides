"""
Tests unitarios para la depuración lógica del core científico (Fase 1):
  - Fusión multi-fidelidad en M2 sin sobrescritura silenciosa de CIs o conservative_desirability.
  - Separación `estimated_mic_um` vs `estimated_ic50_um` y coherencia de `selectivity_index`.
  - Preservación de operadores de censura (`>`, `<`, `=`) y MW modificado exacto en wet-lab.
  - Guardias de snapshot previo y filtros tras ingesta wet-lab.
  - Eliminación de imputación sintética `170.0 uM` en Optuna BO.
  - Integración de desarrollabilidad y 3D real en `rank_candidates_active_learning`.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.active_learning import (
    apply_wetlab_evidence_to_pool,
    parse_wetlab_assay_csv,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
)
from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import (
    apply_conformal_plm_result_to_record,
    apply_viability_filters_to_pool,
    evaluate_pool_with_external_predictors,
)
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.ml_predictors_mod2 import ConformalPredictionResult
from src.models import FilterConfig, PeptideRecord
from src.structure_3d import Structure3DReport, attach_structure_3d_to_record, build_idealized_alpha_helix_pdb


def _make_record(seq: str, name: str = "TestPep") -> PeptideRecord:
    m_dict = load_monomer_dictionary()
    can_s, ci = parse_modified_sequence_string(seq, monomer_dict=m_dict)
    rec = PeptideRecord(
        id=f"id_{name}",
        name=name,
        raw_sequence=seq,
        canonical_sequence=can_s,
        chem_info=ci,
    )
    enrich_peptide_record(rec, monomer_dict=m_dict)
    return rec


def test_m2_multifidelity_fusion_preserves_channels_and_does_not_overwrite_conservative_desirability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _make_record("GFLKAIKHVGKAVGKAALKAVKK", name="FusionTest")
    cfg = FilterConfig(targeting_mode="AMP_FOCUSED")

    # 1. Ejecutar Conformal PLM primero
    conf = ConformalPredictionResult(
        acp_prob=0.80,
        acp_ci_low=0.65,
        acp_ci_high=0.92,
        amp_prob=0.72,
        amp_ci_low=0.58,
        amp_ci_high=0.86,
        tox_prob=0.14,
        tox_ci_high=0.25,
        hc50_um=140.0,
        hc50_ci_low=100.0,
        hc50_ci_high=190.0,
        ad_distance=0.18,
        ad_status="In-Domain",
        embedding_backend="ESM-2-Mock",
        model_summary="MockPLM",
    )
    apply_conformal_plm_result_to_record(rec, conf, filter_cfg=cfg)
    assert "plm_amp" in rec.functional.channel_predictions
    assert "plm_hc50" in rec.functional.channel_predictions

    # 2. Ejecutar modelos publicados mockeados DESPUÉS (reportan valores distintos)
    fake_status = {
        k: {"external_installed": True, "has_external_adapter": True, "is_heuristic_only": False, "active_backend": "Mock"}
        for k in ("mtl_acp", "macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2", "anticp2")
    }
    monkeypatch.setattr("src.functional_mod2.get_connectors_status", lambda: fake_status)
    monkeypatch.setattr("src.functional_mod2.run_mtl_acp_batch", lambda seqs, use_cache=True: {seqs[0]: {"acp_prob": 0.88, "acp_main_prob": 0.90, "acp_alt_prob": 0.86, "tox_prob": 0.08}})
    monkeypatch.setattr("src.functional_mod2.run_macrel_batch", lambda seqs, use_cache=True: {seqs[0]: {"amp_prob": 0.94, "hemo_prob": 0.06}})
    monkeypatch.setattr("src.functional_mod2.run_ampeppy_batch", lambda seqs, use_cache=True: {seqs[0]: 0.91})
    monkeypatch.setattr(
        "src.functional_mod2.run_pyampa_batch",
        lambda seqs, use_cache=True: {seqs[0]: {"amp_prob": 0.93, "cpp_prob": 0.6, "tox_prob": 0.07, "strain_activities": {"E. coli": 0.95}}},
    )
    monkeypatch.setattr("src.functional_mod2.run_toxinpred3_sidecar_batch", lambda seqs, use_cache=True: {seqs[0]: 0.07})
    monkeypatch.setattr("src.functional_mod2.run_hemopi2_batch", lambda seqs, use_cache=True: {seqs[0]: {"hemo_prob": 0.08, "hc50_um": 240.0}})
    monkeypatch.setattr("src.functional_mod2.run_anticp2_batch", lambda seqs: {})

    evaluate_pool_with_external_predictors([rec], filter_cfg=cfg, use_cache=True)

    # Canales PLM y Publicados coexisten intactos
    chs = rec.functional.channel_predictions
    assert chs["plm_amp"] == pytest.approx(0.72, abs=0.02)
    assert chs["macrel_amp"] == pytest.approx(0.94, abs=1e-4)
    assert chs["hemopi2_hc50"] == pytest.approx(240.0, abs=0.1)

    # CIs deben estar recentrados alrededor del estimado publicado (hc50=240), NO en 140
    assert rec.functional.hc50_um == pytest.approx(240.0, abs=0.5)
    assert rec.functional.hc50_ci_low > 150.0
    cons_after_pub = rec.functional.conservative_desirability

    # Re-evaluar viabilidad NO debe revertir conservative_desirability a PLM viejo
    apply_viability_filters_to_pool([rec], filter_cfg=cfg)
    assert rec.functional.conservative_desirability == pytest.approx(cons_after_pub, abs=1e-3)
    assert rec.functional.estimated_mic_um < 10.0
    assert rec.functional.selectivity_index == pytest.approx(
        rec.functional.hc50_um / rec.functional.estimated_mic_um, abs=0.1
    )


def test_log_ratio_hc50_recentering_and_multimodel_tox_consensus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _make_record("GFLKAIKHVGKAVGKAALKAVKK", name="RatioToxTest")
    cfg = FilterConfig(targeting_mode="AMP_FOCUSED")

    # PLM predice 420 uM con cota inferior 140 uM (razón 1/3)
    conf = ConformalPredictionResult(
        acp_prob=0.85,
        acp_ci_low=0.70,
        acp_ci_high=0.95,
        amp_prob=0.88,
        amp_ci_low=0.72,
        amp_ci_high=0.96,
        tox_prob=0.04,
        tox_ci_high=0.22,
        hc50_um=420.0,
        hc50_ci_low=140.0,
        hc50_ci_high=480.0,
        ad_distance=0.05,
        ad_status="In-Domain",
        embedding_backend="ESM-2-Mock",
        model_summary="MockPLM",
    )
    apply_conformal_plm_result_to_record(rec, conf, filter_cfg=cfg)

    fake_status = {
        k: {"external_installed": True, "has_external_adapter": True, "is_heuristic_only": False, "active_backend": "Mock"}
        for k in ("mtl_acp", "macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2", "anticp2")
    }
    monkeypatch.setattr("src.functional_mod2.get_connectors_status", lambda: fake_status)
    monkeypatch.setattr("src.functional_mod2.run_mtl_acp_batch", lambda seqs, use_cache=True: {seqs[0]: {"acp_prob": 0.86, "acp_main_prob": 0.88, "acp_alt_prob": 0.84, "tox_prob": 0.04}})
    monkeypatch.setattr("src.functional_mod2.run_macrel_batch", lambda seqs, use_cache=True: {seqs[0]: {"amp_prob": 0.85, "hemo_prob": 0.12}})
    monkeypatch.setattr("src.functional_mod2.run_ampeppy_batch", lambda seqs, use_cache=True: {seqs[0]: 0.90})
    monkeypatch.setattr("src.functional_mod2.run_pyampa_batch", lambda seqs, use_cache=True: {seqs[0]: {"amp_prob": 0.92, "cpp_prob": 0.5, "tox_prob": 0.04, "strain_activities": {"E. coli": 0.91}}})
    monkeypatch.setattr("src.functional_mod2.run_toxinpred3_sidecar_batch", lambda seqs, use_cache=True: {seqs[0]: 0.72})
    monkeypatch.setattr("src.functional_mod2.run_hemopi2_batch", lambda seqs, use_cache=True: {seqs[0]: {"hemo_prob": 0.23, "hc50_um": 220.0}})
    monkeypatch.setattr("src.functional_mod2.run_anticp2_batch", lambda seqs: {})

    evaluate_pool_with_external_predictors([rec], filter_cfg=cfg, use_cache=True)

    # 1. Recentración multiplicativa: ~220 * (140/420) ≈ 73.3 uM (NO colapsar a 5.0)
    assert rec.functional.hc50_ci_low == pytest.approx(220.0 * (140.0 / 420.0), abs=2.5)
    assert rec.functional.hc50_ci_low > 60.0

    # 2. Consenso multi-modelo de toxicidad: mean(0.72, 0.04, 0.04) ≈ 0.267 (NO 0.72)
    assert rec.functional.toxicity_prob == pytest.approx((0.72 + 0.04 + 0.04) / 3.0, abs=0.01)
    assert rec.functional.epistemic_disagreement > 0.10
    assert rec.functional.desirability_score > 0.65
    assert rec.functional.conservative_desirability > 0.08


def test_wetlab_censored_operators_and_modified_mw_conversion() -> None:
    csv_text = (
        "campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        "camp_test,1,B1,ModC1,Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2,MIC,E. coli,10,ug/mL,Exacto ug/mL\n"
        "camp_test,1,B1,ModC1,Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2,HC50,hRBC,>160,uM,No hemolitico\n"
        "camp_test,1,B1,ModC1,Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2,MIC,S. aureus,<2,uM,Muy potente\n"
    )
    recs, warns = parse_wetlab_assay_csv(csv_text)
    assert len(recs) == 3
    assert len(warns) == 0

    r_ug, r_cens_gt, r_cens_lt = recs[0], recs[1], recs[2]
    assert r_ug.value_operator == "="
    assert r_ug.is_censored is False
    assert r_ug.campaign_id == "camp_test"
    assert r_ug.round_num == 1
    assert r_ug.reported_mic_um is not None and 2.5 < r_ug.reported_mic_um < 6.0

    assert r_cens_gt.value_operator == ">"
    assert r_cens_gt.is_censored is True
    assert r_cens_gt.reported_hc50_um == pytest.approx(160.0)

    assert r_cens_lt.value_operator == "<"
    assert r_cens_lt.is_censored is True
    assert r_cens_lt.reported_mic_um == pytest.approx(2.0)


def test_apply_wetlab_evidence_saves_snapshot_and_recomputes_filters() -> None:
    rec = _make_record("GFLKAIKHVGKAVGKAALKAVKK", name="C1_Test")
    orig_hc50 = rec.functional.hc50_um
    orig_si = rec.functional.selectivity_index

    csv_text = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit\n"
        "B1,C1_Test,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli,2.0,uM\n"
        "B1,C1_Test,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,40.0,uM\n"
    )
    wl_recs, _ = parse_wetlab_assay_csv(csv_text)
    n_upd = apply_wetlab_evidence_to_pool([rec], wl_recs, filter_cfg=FilterConfig(targeting_mode="AMP_FOCUSED"))
    assert n_upd == 1
    assert rec.functional.prediction_snapshot_pre_wetlab is not None
    assert rec.functional.prediction_snapshot_pre_wetlab["hc50_um"] == orig_hc50
    assert rec.functional.hc50_um == pytest.approx(40.0)
    assert rec.functional.estimated_mic_um == pytest.approx(2.0)
    assert rec.functional.selectivity_index != orig_si
    assert rec.functional.passes_exclusion_filters is False  # HC50=40 < 120


def test_bayesian_targets_handles_missing_hc50_without_synthetic_imputation() -> None:
    rows = []
    for i in range(12):
        rows.append(
            {
                "db_id": f"D{i}",
                "name": f"Pep{i}",
                "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                "source_db": "APD3",
                "activity_category": "AMP",
                "net_charge_ph7_4": 5.0 + 0.3 * i,
                "mu_h": 0.55 + 0.02 * i,
                "hydrophobic_ratio": 0.40 + 0.01 * i,
                "aliphatic_index": 80.0 + i,
                "boman_index": 0.1 + 0.05 * i,
                "reported_mic_um": 4.0 + i,
                "reported_ic50_um": None,
                "reported_hc50_um": None,
            }
        )
    df_no_hc50 = pd.DataFrame(rows)
    res = suggest_bayesian_descriptor_targets(
        vault_df=df_no_hc50,
        targeting_mode="AMP_FOCUSED",
        n_trials=20,
        n_suggestions=3,
    )
    assert len(res["suggestions"]) >= 1
    for s in res["suggestions"]:
        assert 10.0 <= s.predicted_hc50_um <= 420.0


def test_active_learning_ranking_penalizes_real_3d_collapse_and_dev_fail() -> None:
    rec_good = _make_record("GFLKAIKHVGKAVGKAALKAVKK", name="Good3D")
    rec_bad3d = _make_record("GFLKAIKHVGKAVGKAALKAVKK", name="Bad3D")
    rec_bad3d.id = "id_Bad3D"

    # Igualar puntajes funcionales iniciales
    rec_bad3d.functional = rec_good.functional
    pdb_txt = build_idealized_alpha_helix_pdb(rec_good.canonical_sequence)

    rep_good = Structure3DReport(
        peptide_id=rec_good.id,
        peptide_name=rec_good.name,
        sequence=rec_good.canonical_sequence,
        source_backend="ESMFold_Local_CUDA",
        is_fallback=False,
        pdb_text=pdb_txt,
        n_residues=len(rec_good.canonical_sequence),
        mean_plddt=86.5,
        hydrophobic_moment_3d=0.68,
        helix_content_3d_pct=78.0,
    )
    rep_bad = Structure3DReport(
        peptide_id=rec_bad3d.id,
        peptide_name=rec_bad3d.name,
        sequence=rec_bad3d.canonical_sequence,
        source_backend="ESMFold_Local_CUDA",
        is_fallback=False,
        pdb_text=pdb_txt,
        n_residues=len(rec_bad3d.canonical_sequence),
        mean_plddt=48.0,
        hydrophobic_moment_3d=0.20,
        helix_content_3d_pct=15.0,
    )
    attach_structure_3d_to_record(rec_good, rep_good)
    attach_structure_3d_to_record(rec_bad3d, rep_bad)
    rec_bad3d.developability.developability_pass = False

    ranked = rank_candidates_active_learning(
        [rec_bad3d, rec_good],
        batch_size=2,
        strategy="exploitation",
        targeting_mode="AMP_FOCUSED",
    )
    by_name = {c.name: c for c in ranked}
    assert by_name["Good3D"].exploit_score > by_name["Bad3D"].exploit_score
    assert "3D=pLDDT 86" in by_name["Good3D"].rationale
    assert "Dev=Alerta" in by_name["Bad3D"].rationale
