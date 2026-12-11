"""
Pruebas TDD de la Ola 1 (P0) para integridad científica y seguridad operativa:
- H-01: Invariancia de penalizaciones AD/Out-of-Domain y exclusión por defecto tras reruns.
- H-02: Honestidad de _check_external_tool y guardias epistémicos en suggest_next_best_action.
- H-03: Preservación del vector helicoidal con NNAAs y modificaciones terminales tras guardar/cargar sesión.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import (
    apply_conformal_plm_result_to_record,
    apply_viability_filters_to_pool,
    get_connectors_status,
    suggest_next_best_action,
)
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.ml_predictors_mod2 import ConformalPredictionResult
from src.models import FilterConfig, PeptideRecord
from src.session_manager import deserialize_session_state, serialize_session_state


def _build_enriched_record(seq_str: str = "GFLKAIKHVGKAVGKAALKAVKK", name: str = "TestPep") -> PeptideRecord:
    mon_dict = load_monomer_dictionary()
    can_seq, chem_info = parse_modified_sequence_string(seq_str, monomer_dict=mon_dict)
    rec = PeptideRecord(
        id="test_pep_1",
        name=name,
        raw_sequence=seq_str,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=mon_dict, filter_cfg=FilterConfig())
    return rec


def test_h01_apply_viability_filters_preserves_ad_penalties_and_excludes_ood() -> None:
    rec_ood = _build_enriched_record(name="OOD_Cand")
    conf_ood = ConformalPredictionResult(
        acp_prob=0.92,
        acp_ci_low=0.80,
        acp_ci_high=0.98,
        amp_prob=0.90,
        amp_ci_low=0.78,
        amp_ci_high=0.97,
        tox_prob=0.10,
        tox_ci_high=0.20,
        hc50_um=220.0,
        hc50_ci_low=150.0,
        hc50_ci_high=320.0,
        ad_distance=0.55,
        ad_status="Out-of-Domain",
        embedding_backend="ESM-2-Test",
        model_summary="TestSuite",
    )

    cfg_strict = FilterConfig(exclude_out_of_domain=True)
    apply_conformal_plm_result_to_record(rec_ood, conf_ood, filter_cfg=cfg_strict)

    assert rec_ood.functional.passes_exclusion_filters is False
    assert any("Dominio de Aplicabilidad" in r for r in rec_ood.functional.filter_reasons)
    des_cons_initial = rec_ood.functional.conservative_desirability

    # Simular rerun de app.py llamando a apply_viability_filters_to_pool
    apply_viability_filters_to_pool([rec_ood], cfg_strict)
    assert rec_ood.functional.conservative_desirability == pytest.approx(des_cons_initial, abs=1e-3)
    assert rec_ood.functional.passes_exclusion_filters is False
    ad_reasons = [r for r in rec_ood.functional.filter_reasons if "Dominio de Aplicabilidad" in r]
    assert len(ad_reasons) == 1

    # Borderline debe preservar el factor 0.88 tras rerun
    rec_b = _build_enriched_record(name="Borderline_Cand")
    conf_b = ConformalPredictionResult(
        acp_prob=0.92,
        acp_ci_low=0.80,
        acp_ci_high=0.98,
        amp_prob=0.90,
        amp_ci_low=0.78,
        amp_ci_high=0.97,
        tox_prob=0.10,
        tox_ci_high=0.20,
        hc50_um=220.0,
        hc50_ci_low=150.0,
        hc50_ci_high=320.0,
        ad_distance=0.32,
        ad_status="Borderline",
        embedding_backend="ESM-2-Test",
        model_summary="TestSuite",
    )
    apply_conformal_plm_result_to_record(rec_b, conf_b, filter_cfg=cfg_strict)
    des_b_initial = rec_b.functional.conservative_desirability
    apply_viability_filters_to_pool([rec_b], cfg_strict)
    assert rec_b.functional.conservative_desirability == pytest.approx(des_b_initial, abs=1e-3)

    # Con exclude_out_of_domain=False, el OOD pasa viabilidad pero conserva aviso AD y penalización 0.65
    cfg_permissive = FilterConfig(exclude_out_of_domain=False)
    apply_viability_filters_to_pool([rec_ood], cfg_permissive)
    assert rec_ood.functional.passes_exclusion_filters is True
    assert rec_ood.functional.conservative_desirability == pytest.approx(des_cons_initial, abs=1e-3)
    assert any("Dominio de Aplicabilidad" in r for r in rec_ood.functional.filter_reasons)


def test_h02_check_external_tool_requires_real_cli_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.external_predictors.PREDICTORS_ROOT", tmp_path / "missing_predictors")
    monkeypatch.setattr("src.functional_mod2.shutil.which", lambda _name: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda _mod: object())

    status = get_connectors_status()
    assert status["anticp2"]["external_installed"] is False
    assert status["toxinpred3"]["external_installed"] is False


def test_h02_suggest_next_best_action_guards_epistemic_and_developability_and_dynamic_thresholds() -> None:
    rec = _build_enriched_record(name="AdvisorTest")
    rec.functional.acp_score = 2.80
    rec.functional.amp_ensemble_prob = 0.88
    rec.functional.hc50_um = 190.0
    rec.functional.tox_hemo_sum = 0.30
    rec.functional.half_life_min = 35.0
    rec.developability.developability_pass = True

    # Caso A: Heurística QSAR local no puede recomendar validación experimental directa
    rec.functional.is_heuristic_fallback = True
    rec.functional.ad_status = "Not_Evaluated"
    msg_a = suggest_next_best_action(rec, FilterConfig())
    assert "Listo para validación experimental" not in msg_a
    assert "Conformal" in msg_a or "ESM-2" in msg_a

    # Caso B: Evaluado ML pero Out-of-Domain
    rec.functional.is_heuristic_fallback = False
    rec.functional.ad_status = "Out-of-Domain"
    msg_b = suggest_next_best_action(rec, FilterConfig())
    assert "Listo para validación experimental" not in msg_b
    assert "Dominio" in msg_b or "AD" in msg_b

    # Caso C: In-Domain pero falla desarrollabilidad
    rec.functional.ad_status = "In-Domain"
    rec.developability.developability_pass = False
    rec.developability.summary_flags = ["Riesgo de agregación"]
    msg_c = suggest_next_best_action(rec, FilterConfig())
    assert "Listo para validación experimental" not in msg_c
    assert "Desarrollabilidad" in msg_c or "desarrollabilidad" in msg_c

    # Caso D: Umbral dinámico HC50 personalizado (180 µM)
    rec.developability.developability_pass = True
    rec.functional.hc50_um = 150.0
    msg_d = suggest_next_best_action(rec, FilterConfig(min_hc50_um=180.0))
    assert "180" in msg_d
    assert "120" not in msg_d

    # Caso E: In-Domain, Conformal ejecutado, desarrollabilidad OK y métricas superiores
    rec.functional.hc50_um = 210.0
    msg_e = suggest_next_best_action(rec, FilterConfig())
    assert msg_e.startswith("✅ Candidato óptimo")


def test_h03_session_roundtrip_preserves_nnaa_and_terminal_helical_vector() -> None:
    mon_dict = load_monomer_dictionary()
    raw_seq = "Ac-GFLK[Orn]IKHVGK[Aib]VGK[dL]ALKAVKK-NH2"
    can_seq, chem_info = parse_modified_sequence_string(raw_seq, monomer_dict=mon_dict)
    rec = PeptideRecord(
        id="nnaa_session_1",
        name="N4_Mod_Test",
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=mon_dict, filter_cfg=FilterConfig())

    payload = serialize_session_state(
        session_name="Test_NNAA_Session",
        peptide_pool=[rec],
        filter_config=FilterConfig(),
        active_generations={"Gen_0": True},
    )
    restored = deserialize_session_state(payload)
    reloaded = restored["peptide_pool"][0]

    assert reloaded.helical.mu_h == pytest.approx(rec.helical.mu_h, abs=1e-6)
    assert reloaded.helical.mu_h_global == pytest.approx(rec.helical.mu_h_global, abs=1e-6)
    assert reloaded.helical.phi_polar_deg == pytest.approx(rec.helical.phi_polar_deg, abs=1e-6)
    assert reloaded.helical.helix_propensity_pct == pytest.approx(rec.helical.helix_propensity_pct, abs=1e-6)

    pts_by_pos = {pt.index: pt for pt in reloaded.helical.wheel_points}
    assert pts_by_pos[5].is_modified is True
    assert pts_by_pos[5].hydrophobicity == pytest.approx(-1.40, abs=1e-6)
    assert pts_by_pos[12].is_modified is True
    assert pts_by_pos[12].hydrophobicity == pytest.approx(0.72, abs=1e-6)
