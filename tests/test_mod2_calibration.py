"""
Pruebas de honestidad de conectores, calibración sin atajos ocultos,
guardia anti-reward-hacking y ejecución batch CLI del Módulo 2 (tests/test_mod2_calibration.py).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.descriptors_mod1 import compute_descriptors, compute_helical_vector, enrich_peptide_record
from src.functional_mod2 import (
    compute_cavaco_half_life_detailed,
    evaluate_peptide_functional,
    evaluate_pool_functional_batch,
    get_connectors_status,
    run_anticp2_batch,
)
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import PeptideRecord


def test_connectors_status_is_honest_about_unintegrated_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.external_predictors.PREDICTORS_ROOT", tmp_path / "missing_predictors")
    monkeypatch.setattr("src.functional_mod2.shutil.which", lambda _n: None)
    status = get_connectors_status()
    for key in ("anticp2", "mtl_acp", "toxinpred3", "hemopi2", "macrel", "ampeppy", "pyampa"):
        assert status[key]["has_external_adapter"] is True
        assert status[key]["external_installed"] is False
        assert status[key]["is_heuristic_only"] is True

    for key in ("mlacp2", "xdeep_acpep", "acp_bc", "ennaact", "campr4", "dbaasp_pga"):
        assert status[key]["has_external_adapter"] is False
        assert status[key]["external_installed"] is False
        assert status[key]["is_heuristic_only"] is True
        assert "Sin adaptador" in status[key]["active_backend"]


def test_anti_reward_hacking_blocks_poly_arg_exploitation():
    m = load_monomer_dictionary()
    seq, ci = parse_modified_sequence_string("R" * 20, monomer_dict=m)
    rec = PeptideRecord(id="polyR", name="PolyR20", raw_sequence="R" * 20, canonical_sequence=seq, chem_info=ci)
    enrich_peptide_record(rec, monomer_dict=m)

    assert rec.functional.anti_reward_hack_penalty >= 0.45
    assert rec.functional.hc50_um < 60.0
    assert rec.functional.acp_score < 1.5
    assert rec.functional.passes_exclusion_filters is False


def test_cavaco_half_life_scales_progressively_with_d_aa_count():
    seq = "GFLKAIKHVGKAVGKAALKAVKK"
    t0 = compute_cavaco_half_life_detailed(seq, pi_value=11.58)["t_half_modified_min"]
    t1 = compute_cavaco_half_life_detailed(seq, pi_value=11.58, non_natural_positions={4: "dK"})["t_half_modified_min"]
    t5 = compute_cavaco_half_life_detailed(
        seq, pi_value=11.58, non_natural_positions={4: "dK", 7: "dK", 11: "dK", 15: "dK", 19: "dK"}
    )["t_half_modified_min"]
    t_all = compute_cavaco_half_life_detailed(
        seq, pi_value=11.58, non_natural_positions={i + 1: f"d{aa}" for i, aa in enumerate(seq)}
    )["t_half_modified_min"]

    assert t0 < t1 < t5 < t_all


def test_batch_cli_adapter_invokes_subprocess_once_for_entire_pool(monkeypatch):
    calls = []

    def _fake_which(name):
        return "/fake/bin/anticp2" if name == "anticp2" else None

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx])
        out_path.write_text("ID,Prediction_Score\nseq_0,0.91\nseq_1,0.42\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.functional_mod2.shutil.which", _fake_which)
    monkeypatch.setattr("src.functional_mod2.subprocess.run", _fake_run)

    res = run_anticp2_batch(["GFLKAIKHVGKAVGKAALKAVKK", "GFLDIVKGVGKVALGAVSKLFGGKAAK"])
    assert len(calls) == 1
    assert res["GFLKAIKHVGKAVGKAALKAVKK"] == pytest.approx(0.91, abs=1e-4)
    assert res["GFLDIVKGVGKVALGAVSKLFGGKAAK"] == pytest.approx(0.42, abs=1e-4)

    # Verificar que evaluate_pool_functional_batch también hace 1 sola llamada por lote
    calls.clear()
    r1 = PeptideRecord(id="p1", name="P1", raw_sequence="GFLKAIKHVGKAVGKAALKAVKK", canonical_sequence="GFLKAIKHVGKAVGKAALKAVKK")
    r2 = PeptideRecord(id="p2", name="P2", raw_sequence="GFLDIVKGVGKVALGAVSKLFGGKAAK", canonical_sequence="GFLDIVKGVGKVALGAVSKLFGGKAAK")
    for r in (r1, r2):
        r.descriptors = compute_descriptors(r.canonical_sequence)
        r.helical = compute_helical_vector(r.canonical_sequence)
    evaluate_pool_functional_batch([r1, r2])
    assert len(calls) == 1
    assert r1.functional.anticp2_prob == pytest.approx(0.91, abs=1e-4)
    assert r1.functional.prediction_source == "Hybrid_CLI_Plus_QSAR_Local"
