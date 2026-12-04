"""
Pruebas unitarias e integración real para los predictores bioinformáticos locales
ejecutados en entornos sidecar aislados (.predictors/) — Macrel, amPEPpy, PyAMPA,
ToxinPred 3.0 y HemoPI 2.0.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.descriptors_mod1 import enrich_peptide_record
from src.external_predictors import (
    PREDICTORS_ROOT,
    clear_external_predictor_cache,
    get_external_predictors_status,
    run_ampeppy_batch,
    run_hemopi2_batch,
    run_macrel_batch,
    run_pyampa_batch,
    run_toxinpred3_sidecar_batch,
)
from src.functional_mod2 import PYAMPA_STRAINS, evaluate_pool_with_external_predictors
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import FilterConfig, PeptideRecord


def test_external_predictors_degrade_gracefully_when_sidecars_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_root = tmp_path / "no_predictors"
    clear_external_predictor_cache()
    monkeypatch.setattr("src.external_predictors.PREDICTORS_ROOT", missing_root)
    monkeypatch.setattr("src.external_predictors.shutil.which", lambda _n: None)

    status = get_external_predictors_status(root=missing_root, which_fn=lambda _n: None)
    assert all(not info["external_installed"] for info in status.values())
    assert run_macrel_batch(["GFLKAIKHVGKAVGKAALKAVKK"], use_cache=False, root=missing_root) == {}
    assert run_ampeppy_batch(["GFLKAIKHVGKAVGKAALKAVKK"], use_cache=False, root=missing_root) == {}
    assert run_pyampa_batch(["GFLKAIKHVGKAVGKAALKAVKK"], use_cache=False, root=missing_root) == {}
    assert run_toxinpred3_sidecar_batch(["GFLKAIKHVGKAVGKAALKAVKK"], use_cache=False, root=missing_root) == {}
    assert run_hemopi2_batch(["GFLKAIKHVGKAVGKAALKAVKK"], use_cache=False, root=missing_root) == {}


def test_installed_sidecar_predictors_end_to_end_live() -> None:
    status = get_external_predictors_status()
    required = ("macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2")
    if not all(status[k]["external_installed"] for k in required):
        pytest.skip(f"Sidecars no instalados en {PREDICTORS_ROOT}; ejecuta scripts/setup_predictors.py.")

    clear_external_predictor_cache()
    amp_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    neg_seq = "RPPGFSPFR"
    seqs = [amp_seq, neg_seq]

    macrel_res = run_macrel_batch(seqs, use_cache=True)
    assert set(macrel_res.keys()) == set(seqs)
    assert macrel_res[amp_seq]["amp_prob"] > macrel_res[neg_seq]["amp_prob"]

    ampeppy_res = run_ampeppy_batch(seqs, use_cache=True)
    assert set(ampeppy_res.keys()) == set(seqs)
    assert ampeppy_res[amp_seq] > 0.70 > ampeppy_res[neg_seq]

    pyampa_res = run_pyampa_batch(seqs, use_cache=True)
    assert set(pyampa_res.keys()) == set(seqs)
    assert pyampa_res[amp_seq]["amp_prob"] > pyampa_res[neg_seq]["amp_prob"]
    assert set(pyampa_res[amp_seq]["strain_activities"].keys()) == set(PYAMPA_STRAINS)

    tox_res = run_toxinpred3_sidecar_batch(seqs, use_cache=True)
    assert set(tox_res.keys()) == set(seqs)
    assert all(0.01 <= v <= 0.99 for v in tox_res.values())

    hemo_res = run_hemopi2_batch(seqs, use_cache=True)
    assert set(hemo_res.keys()) == set(seqs)
    for vals in hemo_res.values():
        assert 0.01 <= vals["hemo_prob"] <= 0.99
        assert 1.0 <= vals["hc50_um"] <= 1000.0


def test_evaluate_pool_with_external_predictors_updates_records_and_preserves_ad_guard() -> None:
    status = get_external_predictors_status()
    required = ("macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2")
    if not all(status[k]["external_installed"] for k in required):
        pytest.skip("Sidecars no instalados; ejecuta scripts/setup_predictors.py.")

    m = load_monomer_dictionary()
    amp_can, amp_ci = parse_modified_sequence_string("GFLKAIKHVGKAVGKAALKAVKK", monomer_dict=m)
    ood_can, ood_ci = parse_modified_sequence_string("GFLKHWKHLGKGLGKALKAFKK", monomer_dict=m)

    r_in = PeptideRecord(
        id="rec_in",
        name="AMP_Test",
        raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        canonical_sequence=amp_can,
        chem_info=amp_ci,
    )
    r_ood = PeptideRecord(
        id="rec_ood",
        name="OOD_Test",
        raw_sequence="GFLKHWKHLGKGLGKALKAFKK",
        canonical_sequence=ood_can,
        chem_info=ood_ci,
    )
    for rec in (r_in, r_ood):
        enrich_peptide_record(rec, monomer_dict=m)

    r_ood.functional.ad_status = "Out-of-Domain"
    r_ood.functional.ad_distance = 0.85

    cfg_amp = FilterConfig(targeting_mode="AMP_FOCUSED", exclude_out_of_domain=True)
    summary = evaluate_pool_with_external_predictors([r_in, r_ood], filter_cfg=cfg_amp, use_cache=True)

    assert set(required).issubset(set(summary["executed_connectors"]))
    assert summary["updated_records"] == 2
    assert r_in.functional.prediction_source == "Published_Local_Models_Batch"
    assert r_in.functional.is_heuristic_fallback is False
    assert "Macrel 1.6.1" in r_in.functional.connector_backends["macrel"]
    assert "amPEPpy 1.1.0" in r_in.functional.connector_backends["ampeppy"]
    assert "PyAMPA" in r_in.functional.connector_backends["pyampa"]
    assert "ToxinPred 3.0" in r_in.functional.connector_backends["toxinpred3"]
    assert "HemoPI 2.0" in r_in.functional.connector_backends["hemopi2"]
    assert r_ood.functional.passes_exclusion_filters is False
    assert any("Dominio de Aplicabilidad" in reason for reason in r_ood.functional.filter_reasons)
