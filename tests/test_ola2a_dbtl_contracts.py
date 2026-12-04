"""
Pruebas TDD de la Ola 2A (P1) para contratos del ciclo DBTL:
- H-07: Reconciliación de resultados Wet-Lab sobre el pool activo.
- H-08: Retroalimentación de métricas 3D en PeptideRecord y roundtrip de sesión.
- H-09: Adaptación de plot_viability_quadrants al perfil terapéutico sin recorte en 1.2.
- H-11: Envío de enable_dramp y dbaasp_offset desde AsyncDatabaseSyncClient.sync_all_blocking.
"""

from __future__ import annotations

import pytest

from src.active_learning import parse_wetlab_assay_csv
from src.database_mod3 import AsyncDatabaseSyncClient, PeptideVaultDB
from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import plot_viability_quadrants
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import FilterConfig, PeptideRecord
from src.session_manager import deserialize_session_state, serialize_session_state
from src.structure_3d import predict_structure_3d


def _make_record(seq: str = "GFLKAIKHVGKAVGKAALKAVKK", name: str = "C1_Test") -> PeptideRecord:
    mon_dict = load_monomer_dictionary()
    can_seq, chem_info = parse_modified_sequence_string(seq, monomer_dict=mon_dict)
    rec = PeptideRecord(
        id=f"id_{name}",
        name=name,
        raw_sequence=seq,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=mon_dict, filter_cfg=FilterConfig())
    return rec


def test_h07_apply_wetlab_evidence_to_pool_updates_matching_records() -> None:
    from src.active_learning import apply_wetlab_evidence_to_pool

    rec = _make_record()
    csv_text = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli,4.0,uM,MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,S. aureus,8.0,uM,MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,IC50_TUMOR,MCF-7,9.5,uM,MTT\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,CC50_HEALTHY,PBMCs,>128,uM,MTT\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,148.0,uM,RBC\n"
    )
    parsed_wl, warns = parse_wetlab_assay_csv(csv_text, default_batch_id="DBTL-R1")
    assert not warns

    updated = apply_wetlab_evidence_to_pool([rec], parsed_wl)
    assert updated == 1
    assert rec.functional.is_experimental_ref is True
    assert rec.functional.experimental_reference is not None
    assert rec.functional.experimental_reference["source"] == "WetLab"
    assert rec.functional.experimental_reference["gm_mic_um"] == pytest.approx(5.66, abs=0.05)
    assert rec.functional.experimental_reference["hc50_um"] == pytest.approx(148.0, abs=0.1)
    assert rec.functional.hc50_um == pytest.approx(128.0, abs=0.1)


def test_h08_attach_structure_3d_persists_in_record_and_session_roundtrip() -> None:
    from src.structure_3d import attach_structure_3d_to_record

    rec = _make_record()
    rep = predict_structure_3d(rec, backend="idealized", allow_network=False)
    attach_structure_3d_to_record(rec, rep)

    assert rec.helical.hydrophobic_moment_3d == pytest.approx(rep.hydrophobic_moment_3d, abs=1e-6)
    assert rec.helical.helix_content_3d_pct == pytest.approx(rep.helix_content_3d_pct, abs=1e-6)
    assert rec.helical.structure_3d_backend == rep.source_backend
    assert rec.helical.structure_3d_is_fallback is True

    flat = rec.to_flat_dict()
    assert flat["hydrophobic_moment_3d"] == pytest.approx(rep.hydrophobic_moment_3d, abs=1e-3)
    assert flat["helix_content_3d_pct"] == pytest.approx(rep.helix_content_3d_pct, abs=0.1)

    payload = serialize_session_state("Test3D", [rec], FilterConfig())
    reloaded = deserialize_session_state(payload)["peptide_pool"][0]
    assert reloaded.helical.hydrophobic_moment_3d == pytest.approx(rep.hydrophobic_moment_3d, abs=1e-6)
    assert reloaded.helical.helix_content_3d_pct == pytest.approx(rep.helix_content_3d_pct, abs=1e-6)
    assert reloaded.helical.structure_3d_backend == rep.source_backend
    assert reloaded.helical.structure_3d_is_fallback is True


def test_h09_plot_viability_quadrants_adapts_axis_to_amp_focused_and_no_1_2_clipping() -> None:
    rec = _make_record()
    rec.functional.amp_ensemble_prob = 0.84
    rec.functional.acp_score = 0.50

    fig_amp = plot_viability_quadrants(
        [rec], filter_cfg=FilterConfig(targeting_mode="AMP_FOCUSED", min_amp_prob=0.72)
    )
    assert "AMP" in (fig_amp.layout.xaxis.title.text or "")
    assert fig_amp.layout.xaxis.range[1] <= 1.1

    fig_acp = plot_viability_quadrants([rec], filter_cfg=FilterConfig(targeting_mode="ACP_FOCUSED"))
    assert fig_acp.layout.xaxis.range[0] <= 0.50


def test_h11_sync_all_blocking_forwards_enable_dramp_and_dbaasp_offset(tmp_path, monkeypatch) -> None:
    vault = PeptideVaultDB(db_path=tmp_path / "v.duckdb")
    client = AsyncDatabaseSyncClient(vault)
    calls = {"dbaasp": None, "dramp": False}

    async def _fake_dbaasp(_client, limit=25, offset=0):
        calls["dbaasp"] = (limit, offset)
        return [], "mock_dbaasp"

    async def _fake_dramp(_client, limit=15):
        calls["dramp"] = limit
        return [], "mock_dramp"

    monkeypatch.setattr(client, "_fetch_dbaasp_async", _fake_dbaasp)
    monkeypatch.setattr(client, "_fetch_dramp_async", _fake_dramp)

    res = client.sync_all_blocking(max_remote_records=20, enable_dramp=True, dbaasp_offset=60)
    assert calls["dbaasp"] == (20, 60)
    assert calls["dramp"] is not False
    assert res["dbaasp_offset"] == 60
    assert res["enable_dramp"] is True
