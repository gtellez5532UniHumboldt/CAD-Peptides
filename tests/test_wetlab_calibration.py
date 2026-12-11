"""
Pruebas del Motor de Validación y Calibración Wet-Lab por Familia + CLI (tests/test_wetlab_calibration.py).

Verifica:
  - Métricas censuradas (`>`, `<`, `=`) y cobertura empírica Conformal.
  - Scorecard AMP-first con canal ACP paralelo en espera (`pending_no_assays`) y luego activo en R2.
  - Benchmark por predictor individual sobre la familia.
  - Compuerta LOOCV anti-sobreajuste en `FamilyCalibrator` (mejora con señal real, rechazo ante ruido).
  - Bucle end-to-end R1 -> WetLab -> R2 calibrado y CLI `scripts/run_campaign.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.autopilot_agent import AutopilotConfig, ChemicalSpaceOptions, run_autopilot_round
from src.database_mod3 import PeptideVaultDB
from src.wetlab_calibration import (
    FamilyCalibrator,
    censored_log10_abs_error,
    check_conformal_coverage,
    ingest_campaign_wetlab_results,
)


def test_censored_loss_and_conformal_coverage() -> None:
    assert censored_log10_abs_error(160.0, 128.0, ">") == 0.0
    assert censored_log10_abs_error(64.0, 128.0, ">") > 0.29
    assert censored_log10_abs_error(1.5, 2.0, "<") == 0.0
    assert censored_log10_abs_error(8.0, 2.0, "<") > 0.59

    assert check_conformal_coverage(100.0, 200.0, 150.0, ">") is True
    assert check_conformal_coverage(100.0, 120.0, 150.0, ">") is False
    assert check_conformal_coverage(5.0, 20.0, 8.0, "=") is True


def test_wetlab_r1_to_r2_calibration_loocv_and_parallel_acp_activation(tmp_path: Path) -> None:
    # 1. Correr R1 desde semilla
    cfg_r1 = AutopilotConfig(
        seed_raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        seed_name="Fam_Seed",
        campaign_id="camp_cal_demo",
        round_num=1,
        targeting_mode="AMP_FOCUSED",
        batch_size=8,
        max_mutations=4,
        chemical_space=ChemicalSpaceOptions(allow_c_term_amidation=True, allow_conditional_d_aa=False),
        enable_published_models=False,
        enable_3d_validation=False,
        motor_b_pop_size=16,
        motor_b_generations=4,
        campaigns_root=tmp_path,
    )
    run_autopilot_round(cfg_r1)
    c_dir = tmp_path / "camp_cal_demo"
    snap_r1 = json.loads((c_dir / "round_1" / "prediction_snapshot.json").read_text(encoding="utf-8"))

    # 2. Simular resultados Wet-Lab R1 con sesgo sistemático + censura >128 uM en HC50 (solo AMP + HC50)
    lines = ["campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes"]
    for _idx, row in enumerate(snap_r1):
        # Sesgo sistemático realista de familia: MIC real es ~2.5x mayor al predicho base + dependencia con carga
        delta_q = float(row["net_charge_ph7_4"]) - float(snap_r1[0]["net_charge_ph7_4"])
        obs_mic = max(1.5, float(row["estimated_mic_um"]) * (2.6 * (0.85 ** max(-2.0, delta_q))))
        lines.append(
            f"camp_cal_demo,1,camp_cal_demo-R1,{row['name']},{row['raw_sequence']},MIC,E. coli ATCC 25922,{obs_mic:.2f},uM,Simulado"
        )
        # HC50 real sistemáticamente ~0.55x menor, con censura >160 cuando supera 160
        obs_hc = float(row["hc50_um"]) * 0.55
        hc_str = ">160" if obs_hc > 160.0 else f"{max(20.0, obs_hc):.1f}"
        lines.append(
            f"camp_cal_demo,1,camp_cal_demo-R1,{row['name']},{row['raw_sequence']},HC50,hRBC,{hc_str},uM,Simulado"
        )

    vault = PeptideVaultDB(db_path=tmp_path / "vault_cal.duckdb")
    vault.initialize_schema()
    assay_db = tmp_path / "wetlab_cal.duckdb"

    out_val = ingest_campaign_wetlab_results(
        campaign_dir=c_dir,
        round_num=1,
        csv_text="\n".join(lines),
        vault=vault,
        assay_log_path=assay_db,
        retrain_global_suite=False,
    )
    sc = out_val["scorecard"]
    assert sc.n_matched_peptides == 8
    assert sc.amp_metrics["status"] == "evaluated"
    assert sc.safety_metrics["status"] == "evaluated"
    assert sc.acp_metrics["status"] == "pending_no_assays"
    assert len(sc.per_predictor_benchmark) >= 2

    cal_summary = out_val["calibration_summary"]
    assert cal_summary["is_fitted"] is True
    amp_ep = cal_summary["endpoints"]["amp_mic"]
    assert amp_ep["final_loocv_mae_log10"] < amp_ep["base_loocv_mae_log10"]

    # 3. Correr R2: debe cargar automáticamente family_calibrator.json y aplicar ajustes
    cfg_r2 = AutopilotConfig(
        seed_raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        seed_name="Fam_Seed",
        campaign_id="camp_cal_demo",
        round_num=2,
        targeting_mode="AMP_FOCUSED",
        batch_size=6,
        max_mutations=4,
        chemical_space=ChemicalSpaceOptions(allow_c_term_amidation=True, allow_conditional_d_aa=False),
        enable_published_models=False,
        enable_3d_validation=False,
        motor_b_pop_size=14,
        motor_b_generations=4,
        campaigns_root=tmp_path,
    )
    res_r2 = run_autopilot_round(cfg_r2)
    assert res_r2.calibrator_used is True
    assert any(m.record.functional.calibrated_by_family_id == "camp_cal_demo" for m in res_r2.batch_members)

    # 4. Activar canal paralelo ACP en R2 cargando IC50_TUMOR junto a MIC
    snap_r2 = json.loads((c_dir / "round_2" / "prediction_snapshot.json").read_text(encoding="utf-8"))
    lines_r2 = ["campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes"]
    for row in snap_r2:
        lines_r2.append(
            f"camp_cal_demo,2,camp_cal_demo-R2,{row['name']},{row['raw_sequence']},MIC,E. coli,{float(row['estimated_mic_um']) * 1.1:.2f},uM,R2"
        )
        lines_r2.append(
            f"camp_cal_demo,2,camp_cal_demo-R2,{row['name']},{row['raw_sequence']},IC50_TUMOR,MCF-7,{max(3.0, float(row['estimated_ic50_um']) * 0.45):.2f},uM,ACP_Paralelo"
        )
    out_val_r2 = ingest_campaign_wetlab_results(
        campaign_dir=c_dir,
        round_num=2,
        csv_text="\n".join(lines_r2),
        vault=vault,
        assay_log_path=assay_db,
        retrain_global_suite=False,
    )
    sc_r2 = out_val_r2["scorecard"]
    assert sc_r2.acp_metrics["status"] == "evaluated"
    assert "acp_ic50" in out_val_r2["calibration_summary"]["endpoints"]


def test_loocv_gate_rejects_pure_noise() -> None:
    rng = np.random.default_rng(123)
    pairs = []
    for i in range(7):
        base_mic = 6.0 + i * 2.0
        obs_noise = float(np.exp(rng.uniform(0.5, 4.8)))  # Ruido ortogonal extremo
        pairs.append(
            {
                "snapshot": {
                    "role": "SEED_CONTROL" if i == 0 else "EXPLOIT_TOP",
                    "canonical_sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                    "modification_signature": "CANONICAL",
                    "net_charge_ph7_4": 7.0 + 0.1 * i,
                    "mu_h": 0.70,
                    "hydrophobic_ratio": 0.50,
                    "boman_index": 0.10,
                    "aliphatic_index": 100.0,
                    "helix_propensity_pct": 70.0,
                    "hamming_to_seed": i,
                    "estimated_mic_um": base_mic,
                    "channel_predictions": {"qsar_amp": 0.80},
                },
                "obs": {
                    "obs_gm_mic_um": obs_noise,
                    "obs_gm_mic_op": "=",
                },
            }
        )
    cal = FamilyCalibrator(campaign_id="noise_camp", seed_sequence="GFLKAIKHVGKAVGKAALKAVKK")
    summary = cal.fit(pairs, seed_snapshot=pairs[0]["snapshot"], round_num=1)
    ep = summary["endpoints"]["amp_mic"]
    # Nivel 2 Ridge no debe activarse sobre ruido puro ortogonal
    assert ep["level2_active"] is False


def test_cli_run_campaign_end_to_end(tmp_path: Path) -> None:
    root_repo = Path(__file__).resolve().parent.parent
    c_root = tmp_path / "campaigns"
    v_path = tmp_path / "cli_vault.duckdb"
    w_path = tmp_path / "cli_wetlab.duckdb"

    cmd_run = [
        sys.executable,
        "scripts/run_campaign.py",
        "run-round",
        "--seed",
        "GFLKAIKHVGKAVGKAALKAVKK",
        "--name",
        "CLI_Seed",
        "--campaign-id",
        "cli_demo",
        "--round",
        "1",
        "--batch-size",
        "6",
        "--no-published-models",
        "--no-conformal",
        "--backend-3d",
        "idealized",
        "--no-vault",
        "--campaigns-root",
        str(c_root),
    ]
    p1 = subprocess.run(cmd_run, cwd=str(root_repo), capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr
    assert (c_root / "cli_demo" / "round_1" / "prediction_snapshot.json").exists()

    snap = json.loads((c_root / "cli_demo" / "round_1" / "prediction_snapshot.json").read_text(encoding="utf-8"))
    csv_p = tmp_path / "wl_cli.csv"
    csv_lines = ["campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes"]
    for row in snap:
        csv_lines.append(f"cli_demo,1,cli_demo-R1,{row['name']},{row['raw_sequence']},MIC,E. coli,6.0,uM,CLI")
        csv_lines.append(f"cli_demo,1,cli_demo-R1,{row['name']},{row['raw_sequence']},HC50,hRBC,180.0,uM,CLI")
    csv_p.write_text("\n".join(csv_lines), encoding="utf-8")

    cmd_ing = [
        sys.executable,
        "scripts/run_campaign.py",
        "ingest-wetlab",
        "--campaign-id",
        "cli_demo",
        "--round",
        "1",
        "--csv",
        str(csv_p),
        "--vault-path",
        str(v_path),
        "--assay-log-path",
        str(w_path),
        "--campaigns-root",
        str(c_root),
    ]
    p2 = subprocess.run(cmd_ing, cwd=str(root_repo), capture_output=True, text=True, check=False)
    assert p2.returncode == 0, p2.stderr
    assert (c_root / "cli_demo" / "family_calibrator.json").exists()
    assert (c_root / "cli_demo" / "family_calibrator.json.sha256.json").exists()

    cmd_st = [
        sys.executable,
        "scripts/run_campaign.py",
        "status",
        "--campaign-id",
        "cli_demo",
        "--campaigns-root",
        str(c_root),
    ]
    p3 = subprocess.run(cmd_st, cwd=str(root_repo), capture_output=True, text=True, check=False)
    assert p3.returncode == 0, p3.stderr
    assert "cli_demo" in p3.stdout
