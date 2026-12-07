"""
Pruebas de integración offline del Agente Automático Autopilot DBTL (src/autopilot_agent.py).

Verifica:
  - Diagnóstico cuantitativo de semilla (CZS5-C larga vs N4-2 optimizada).
  - Respeto estricto de `locked_positions` y `max_mutations <= 5`.
  - Cumplimiento estricto de las casillas de `ChemicalSpaceOptions` (-NH2, D-aa, Ac-, NNAAs).
  - Composición estructurada de lote (`SEED_CONTROL` + `EXPLOIT_TOP` + `EXPLORE_UNCERTAIN`).
  - Exportación reproducible del paquete completo incluyendo `prediction_snapshot.json` (AMP+ACP paralelos).
"""

from __future__ import annotations

import json
from pathlib import Path

from src.autopilot_agent import (
    AutopilotConfig,
    ChemicalSpaceOptions,
    list_campaigns,
    load_campaign_round,
    run_autopilot_round,
)


def test_autopilot_respects_chemical_checkboxes_locks_and_exports_bundle(tmp_path: Path) -> None:
    seed_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    locked = [1, 2, 10]

    # Caso 1: Solo L-canónicos (sin -NH2, sin D-aa, sin Ac-, sin NNAAs)
    cfg_canon = AutopilotConfig(
        seed_raw_sequence=seed_seq,
        seed_name="N4_2_Seed",
        campaign_id="camp_canon_test",
        round_num=1,
        locked_positions=locked,
        targeting_mode="AMP_FOCUSED",
        batch_size=8,
        max_mutations=4,
        chemical_space=ChemicalSpaceOptions(
            allow_canonical_l=True,
            allow_c_term_amidation=False,
            allow_conditional_d_aa=False,
            allow_n_term_acetylation=False,
            allow_nnaas=False,
        ),
        enable_published_models=False,
        enable_3d_validation=True,
        structure_3d_backend="idealized",
        motor_b_pop_size=16,
        motor_b_generations=4,
        campaigns_root=tmp_path,
    )
    res = run_autopilot_round(cfg_canon)

    assert len(res.batch_members) == 8
    roles = [m.role for m in res.batch_members]
    assert roles[0] == "SEED_CONTROL"
    assert "EXPLOIT_TOP" in roles
    assert "EXPLORE_UNCERTAIN" in roles

    for m in res.batch_members:
        assert m.structure_3d_summary is not None
        assert m.record.helical.hydrophobic_moment_3d is not None
        if m.role != "SEED_CONTROL":
            assert 1 <= m.hamming_to_seed <= 4
            for pos1 in locked:
                assert m.record.canonical_sequence[pos1 - 1] == seed_seq[pos1 - 1]
            assert m.record.chem_info.c_term_mod is None
            assert m.record.chem_info.n_term_mod is None
            assert not m.record.chem_info.non_natural_positions

    # Verificar paquete completo en disco y snapshot paralelo AMP + ACP
    for key in (
        "manifest",
        "prediction_snapshot_json",
        "prediction_snapshot_csv",
        "synthesis_order_sheet",
        "wetlab_template",
        "round_report",
    ):
        assert res.exported_files[key].exists()

    snap = json.loads(res.exported_files["prediction_snapshot_json"].read_text(encoding="utf-8"))
    assert len(snap) == 8
    assert all("estimated_mic_um" in row and "estimated_ic50_um" in row and "hc50_um" in row for row in snap)
    assert all("channel_predictions" in row and row["channel_predictions"] for row in snap)

    camps = list_campaigns(tmp_path)
    assert len(camps) == 1
    assert camps[0]["campaign_id"] == "camp_canon_test"
    loaded_r1 = load_campaign_round(tmp_path / "camp_canon_test", 1)
    assert len(loaded_r1["snapshot"]) == 8


def test_autopilot_enables_amidation_and_conditional_d_aa_on_hemolytic_long_seed(tmp_path: Path) -> None:
    # CZS5-C WT (27 aa, riesgo hemolítico y longitud > 24 aa)
    wt_seq = "GFLDIVKGVGKVALGAVSKLFGGKAAK"
    cfg_hyb = AutopilotConfig(
        seed_raw_sequence=wt_seq,
        seed_name="CZS5_WT",
        campaign_id="camp_czs5_hyb",
        round_num=1,
        targeting_mode="AMP_FOCUSED",
        batch_size=7,
        max_mutations=5,
        chemical_space=ChemicalSpaceOptions(
            allow_canonical_l=True,
            allow_c_term_amidation=True,
            allow_conditional_d_aa=True,
            d_aa_trigger_mode="conditional_bottleneck",
            allow_n_term_acetylation=False,
            allow_nnaas=False,
        ),
        enable_truncation=True,
        enable_published_models=False,
        enable_3d_validation=True,
        structure_3d_backend="idealized",
        motor_b_pop_size=14,
        motor_b_generations=4,
        campaigns_root=tmp_path,
    )
    res = run_autopilot_round(cfg_hyb)

    assert res.diagnosis.bottlenecks["length_mismatch"] > 0.2
    assert res.diagnosis.bottlenecks["hemolysis_risk"] > 0.2
    assert len(res.batch_members) == 7

    # Debe incluir al menos algún candidato con modificación -NH2 o D-aa sin violar Ac-/NNAAs desactivadas
    any_mod = any(
        (r.chem_info.c_term_mod == "NH2")
        or bool(r.chem_info.non_natural_positions)
        for r in res.all_funnel_candidates
    )
    assert any_mod is True
    for m in res.batch_members:
        assert m.record.chem_info.n_term_mod != "Ac"
