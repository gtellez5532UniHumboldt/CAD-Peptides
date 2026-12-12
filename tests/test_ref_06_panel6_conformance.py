"""
Suite de conformidad documental e integridad científica para Panel 6:
Autopilot DBTL y Calibración Experimental por Familia
(ref/06_panel6_autopilot_dbtl_calibracion.md).

Discrepancias verificadas frente a ref/06 (documentadas sin modificar src/):
1. `prediction_snapshot.json` (`src/autopilot/campaign_io.py:23-82`) exporta 58 campos por fila,
   mientras `ref/06` §3 (línea 231) indica 52 campos.
2. `[Resuelto P1]` Production campaign flows (`src/autopilot/runner.py`, `src/calibration/calibrator.py`,
   `ui/sections/p6_autopilot_run.py`) now enforce `require_manifest=True` when loading `FamilyCalibrator`.
3. `EndpointCalibrationState` con `n < 4` (`src/calibration/calibrator.py:363`) calcula
   `local_conformal_q_log10` sin recorte `[0.12, 1.20]`, a diferencia de `n >= 4` (línea 384).
4. `[Resuelto P0] _collect_campaign_matched_pairs` (`src/calibration/calibrator.py`) ya aísla estrictamente
   por `campaign_id` exacto (sin fallback al DataFrame completo ni `startswith(cid)`).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from scripts import run_campaign
from src.autopilot.campaign_io import list_campaigns, load_campaign_round
from src.autopilot.models import AutopilotConfig, ChemicalSpaceOptions, record_respects_chemical_space
from src.autopilot.runner import run_autopilot_round
from src.autopilot.stages import _compute_seed_bottlenecks, diagnose_seed_bottlenecks
from src.calibration.calibrator import EndpointCalibrationState, FamilyCalibrator, ingest_campaign_wetlab_results
from src.calibration.metrics import (
    SEED_DELTA_FEATURE_NAMES,
    censored_log10_abs_error,
    censored_log10_signed_residual,
    censored_spearman,
    channel_value_to_log10_um,
    check_conformal_coverage,
    mic_um_to_prob,
)
from src.database_mod3 import PeptideVaultDB
from src.descriptors_mod1 import enrich_peptide_record
from src.exceptions import ArtifactIntegrityError
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import FilterConfig, FunctionalPrediction, PeptideRecord
from src.storage.artifacts import manifest_path_for

EXPECTED_BOTTLENECK_KEYS = {
    "length_mismatch",
    "hemolysis_risk",
    "toxicity_risk",
    "low_amp_potency",
    "low_acp_potency",
    "low_amphipathicity",
    "aggregation_hotspot",
    "proteolysis_vulnerability",
    "out_of_domain",
}


def _build_enriched_record(seq: str, name: str = "Pep", filter_cfg: FilterConfig | None = None) -> PeptideRecord:
    monomers = load_monomer_dictionary()
    can_seq, chem_info = parse_modified_sequence_string(seq, monomer_dict=monomers)
    rec = PeptideRecord(
        id=f"id_{name}",
        name=name,
        raw_sequence=seq,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=monomers, filter_cfg=filter_cfg or FilterConfig(targeting_mode="AMP_FOCUSED"))
    return rec


def _make_synthetic_matched_pairs(
    n: int,
    *,
    bias_factor: float = 2.5,
    charge_slope: float = -0.25,
    noise_sigma: float = 0.0,
    seed: int = 7,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    seqs = [
        base_seq,
        "GFLKAIKHVGKAVGKAALKAVKA",  # -1 charge
        "GFLKAIKHVGKAVGKAALKAVAA",  # -2 charge
        "GFLKAIKKVGKAVGKAALKAVKK",  # +1 charge
        "GFLKAIKHVGKKVGKAALKAVKK",  # +1 charge
        "GFLKAIKKVGKKVGKAALKAVKK",  # +2 charge
        "GFLKAIKKVGKKVGKKALKAVKK",  # +3 charge
        "GFLKAIKHVGKAVGKAALKKVKK",  # +1 charge
        "GFLKAIKHVKKAVGKAALKAVKK",  # +1 charge
        "GFLKAIKKVGKKVGKKALKKVKK",  # +4 charge
    ]
    pairs: List[Dict[str, Any]] = []
    seed_snap: Dict[str, Any] = {}
    for idx in range(n):
        seq = seqs[idx % len(seqs)]
        rec = _build_enriched_record(seq, name=f"Var_{idx}")
        base_mic = 18.0 + 1.5 * idx
        delta_q = rec.descriptors.net_charge_ph7_4 - 7.09
        if noise_sigma > 0.0:
            obs_mic = float(np.exp(rng.uniform(0.5, 4.8)))
        else:
            obs_mic = max(1.5, base_mic * bias_factor * math.exp(charge_slope * delta_q))
        snap = {
            "name": f"Var_{idx}",
            "role": "SEED_CONTROL" if idx == 0 else "EXPLOIT_TOP",
            "raw_sequence": seq,
            "canonical_sequence": seq,
            "modification_signature": "CANONICAL",
            "n_term_mod": "",
            "c_term_mod": "",
            "net_charge_ph7_4": rec.descriptors.net_charge_ph7_4,
            "mu_h": rec.helical.mu_h,
            "hydrophobic_ratio": rec.descriptors.hydrophobic_ratio,
            "boman_index": rec.descriptors.boman_index,
            "aliphatic_index": rec.descriptors.aliphatic_index,
            "helix_propensity_pct": rec.helical.helix_propensity_pct,
            "hamming_to_seed": 0 if idx == 0 else idx,
            "estimated_mic_um": base_mic,
            "estimated_ic50_um": 14.0,
            "hc50_um": 150.0,
            "channel_predictions": {
                "macrel_amp": mic_um_to_prob(base_mic),
                "plm_amp": mic_um_to_prob(base_mic * 1.15),
                "hemopi2_hc50": 150.0,
                "plm_hc50": 140.0,
            },
        }
        if idx == 0:
            seed_snap = snap
        pairs.append(
            {
                "snapshot": snap,
                "obs": {"obs_gm_mic_um": obs_mic, "obs_gm_mic_op": "="},
            }
        )
    return pairs, seed_snap


@pytest.mark.unit
def test_seed_bottleneck_keys_bounds_and_monotonic_stress_activation() -> None:
    cfg_amp = FilterConfig(targeting_mode="AMP_FOCUSED")
    baseline = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKK", name="N4_2", filter_cfg=cfg_amp)
    diag_base = diagnose_seed_bottlenecks(baseline, filter_cfg=cfg_amp)

    assert set(diag_base.bottlenecks.keys()) == EXPECTED_BOTTLENECK_KEYS
    assert all(0.0 <= v <= 1.0 for v in diag_base.bottlenecks.values())
    assert diag_base.bottlenecks["length_mismatch"] == 0.0
    assert diag_base.bottlenecks["low_amphipathicity"] == 0.0

    # 1. Longitud excesiva (35 aa) y progresión monótona de length_mismatch (>24 aa y <12 aa)
    long_35 = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKKGFLKAIKHVGKA", name="Long35", filter_cfg=cfg_amp)
    long_28 = _build_enriched_record("GFLKAIKHVGKAVGKAALKAVKKGFLKA", name="Long28", filter_cfg=cfg_amp)
    short_8 = _build_enriched_record("GFLKAIKH", name="Short8", filter_cfg=cfg_amp)
    diag_35 = diagnose_seed_bottlenecks(long_35, filter_cfg=cfg_amp)
    diag_28 = diagnose_seed_bottlenecks(long_28, filter_cfg=cfg_amp)
    diag_8 = diagnose_seed_bottlenecks(short_8, filter_cfg=cfg_amp)

    assert diag_base.bottlenecks["length_mismatch"] < diag_28.bottlenecks["length_mismatch"] < diag_35.bottlenecks["length_mismatch"]
    assert diag_35.bottlenecks["length_mismatch"] == pytest.approx(1.0)
    assert diag_8.bottlenecks["length_mismatch"] > 0.5

    # 2. Secuencia desordenada / baja anfipaticidad (mu_H bajo)
    scrambled_seq = "KKKKKKGGGIIIILLLLFFFFAA"
    low_muh_rec = _build_enriched_record(scrambled_seq, name="LowMuH", filter_cfg=cfg_amp)
    diag_low_muh = diagnose_seed_bottlenecks(low_muh_rec, filter_cfg=cfg_amp)
    assert low_muh_rec.helical.mu_h < baseline.helical.mu_h
    assert diag_low_muh.bottlenecks["low_amphipathicity"] > diag_base.bottlenecks["low_amphipathicity"]
    assert diag_low_muh.bottlenecks["low_amphipathicity"] > 0.3

    # 3. Hotspot de agregación AGGRESCAN (IIIIII) tanto puro como embebido en longitud óptima
    poly_i = _build_enriched_record("IIIIII", name="PolyI", filter_cfg=cfg_amp)
    agg_embedded = _build_enriched_record("GFLKIIIIIIVGKAVGKAALKK", name="AggEmb", filter_cfg=cfg_amp)
    diag_poly_i = diagnose_seed_bottlenecks(poly_i, filter_cfg=cfg_amp)
    diag_agg_emb = diagnose_seed_bottlenecks(agg_embedded, filter_cfg=cfg_amp)
    assert diag_poly_i.bottlenecks["aggregation_hotspot"] == pytest.approx(1.0)
    assert diag_agg_emb.bottlenecks["aggregation_hotspot"] > 0.8
    assert diag_agg_emb.bottlenecks["aggregation_hotspot"] > diag_base.bottlenecks["aggregation_hotspot"]

    # 4. Out-of-Domain y atenuación 0.35x según targeting_mode
    baseline.functional.ad_status = "Borderline"
    assert _compute_seed_bottlenecks(baseline, cfg_amp)["out_of_domain"] == pytest.approx(0.4)
    baseline.functional.ad_status = "Out-of-Domain"
    assert _compute_seed_bottlenecks(baseline, cfg_amp)["out_of_domain"] == pytest.approx(1.0)


@pytest.mark.unit
def test_chemical_space_options_and_mutation_guard() -> None:
    monomers = load_monomer_dictionary()
    seed_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    seed_rec = _build_enriched_record(seed_seq, name="Seed")

    chem_strict = ChemicalSpaceOptions(
        allow_canonical_l=True,
        allow_c_term_amidation=False,
        allow_conditional_d_aa=True,
        d_aa_trigger_mode="conditional_bottleneck",
        allow_n_term_acetylation=False,
        allow_nnaas=False,
    )
    diag_ok = diagnose_seed_bottlenecks(seed_rec, FilterConfig(targeting_mode="AMP_FOCUSED"))
    diag_ok.bottlenecks["hemolysis_risk"] = 0.10
    diag_ok.bottlenecks["proteolysis_vulnerability"] = 0.10
    assert chem_strict.should_use_d_aa(diag_ok) is False
    assert chem_strict.resolve_motor_b_alphabet_mode(diag_ok) == "canonical"

    diag_ok.bottlenecks["hemolysis_risk"] = 0.30
    assert chem_strict.should_use_d_aa(diag_ok) is True
    assert chem_strict.resolve_motor_b_alphabet_mode(diag_ok) == "d_aa"

    # Violación por bloqueo manual, >5 mutaciones y cap no permitido
    can_nh2, ci_nh2 = parse_modified_sequence_string(f"{seed_seq}-NH2", monomer_dict=monomers)
    rec_nh2 = PeptideRecord(id="c1", name="C1", raw_sequence=f"{seed_seq}-NH2", canonical_sequence=can_nh2, chem_info=ci_nh2)
    assert not record_respects_chemical_space(rec_nh2, seed_rec, chem_strict, False, locked_positions=[], max_mutations=5)

    mut6 = "CCCCCCKHVGKAVGKAALKAVKK"
    rec_mut6 = PeptideRecord(id="c2", name="C2", raw_sequence=mut6, canonical_sequence=mut6)
    assert not record_respects_chemical_space(rec_mut6, seed_rec, chem_strict, False, locked_positions=[], max_mutations=5)

    mut1_locked = "AFLKAIKHVGKAVGKAALKAVKK"
    rec_lock = PeptideRecord(id="c3", name="C3", raw_sequence=mut1_locked, canonical_sequence=mut1_locked)
    assert not record_respects_chemical_space(rec_lock, seed_rec, chem_strict, False, locked_positions=[1], max_mutations=5)


@pytest.mark.integration
def test_autopilot_offline_round_controls_and_exported_artifacts(tmp_path: Path) -> None:
    seed_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    cfg = AutopilotConfig(
        seed_raw_sequence=seed_seq,
        seed_name="N4_2_Audit",
        campaign_id="camp_audit_r1",
        round_num=1,
        locked_positions=[1, 2],
        targeting_mode="AMP_FOCUSED",
        batch_size=8,
        include_seed_control=True,
        exploit_fraction=0.62,
        max_mutations=9,  # Debe acotarse internamente a <= 5 (stages.py:444)
        chemical_space=ChemicalSpaceOptions(
            allow_canonical_l=True,
            allow_c_term_amidation=True,
            allow_conditional_d_aa=False,
            allow_n_term_acetylation=False,
            allow_nnaas=False,
        ),
        enable_published_models=False,
        enable_3d_validation=True,
        structure_3d_backend="idealized",
        motor_b_pop_size=12,
        motor_b_generations=3,
        campaigns_root=tmp_path,
        random_seed=42,
    )
    res = run_autopilot_round(cfg)

    assert len(res.batch_members) == 8
    roles = [m.role for m in res.batch_members]
    assert roles[0] == "SEED_CONTROL"
    # Con 7 cupos restantes y exploit_fraction=0.62 -> round(7 * 0.62) = 4 EXPLOIT_TOP y 3 EXPLORE_UNCERTAIN
    assert roles.count("EXPLOIT_TOP") == 4
    assert roles.count("EXPLORE_UNCERTAIN") == 3

    for m in res.batch_members:
        if m.role != "SEED_CONTROL":
            assert 1 <= m.hamming_to_seed <= 5
            assert m.record.canonical_sequence[0] == seed_seq[0]
            assert m.record.canonical_sequence[1] == seed_seq[1]
            assert m.record.chem_info.n_term_mod != "Ac"

    # Artefactos exportados en disco
    synth_p = res.exported_files["synthesis_order_sheet"]
    tpl_p = res.exported_files["wetlab_template"]
    report_p = res.exported_files["round_report"]
    snap_p = res.exported_files["prediction_snapshot_json"]
    manifest_p = res.exported_files["manifest"]

    for p in (synth_p, tpl_p, report_p, snap_p, manifest_p):
        assert p.exists()

    with synth_p.open(encoding="utf-8", newline="") as fh:
        synth_rows = list(csv.DictReader(fh))
    assert len(synth_rows) == 8
    assert {"batch_rank", "role", "name", "raw_sequence", "spps_difficulty_score"}.issubset(synth_rows[0].keys())

    with tpl_p.open(encoding="utf-8", newline="") as fh:
        tpl_rows = list(csv.DictReader(fh))
    assay_types = {r["assay_type"] for r in tpl_rows}
    assert assay_types == {"MIC", "HC50", "CC50_HEALTHY"}  # AMP_FOCUSED omite IC50_TUMOR en plantilla

    report_txt = report_p.read_text(encoding="utf-8")
    assert "camp_audit_r1" in report_txt
    assert "N4_2_Audit" in report_txt
    assert "Nota de canal paralelo ACP" in report_txt

    snap_rows = json.loads(snap_p.read_text(encoding="utf-8"))
    # Documentar discrepancia verificada: _build_snapshot_row emite 58 columnas vs 52 mencionadas en ref/06
    assert len(snap_rows[0]) == 58
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert "stage0_seed_audit" in manifest_data["stage_timings_sec"]
    assert list_campaigns(tmp_path)[0]["campaign_id"] == "camp_audit_r1"
    assert len(load_campaign_round(tmp_path / "camp_audit_r1", 1)["snapshot"]) == 8


@pytest.mark.unit
def test_family_calibrator_tobit_levels_loocv_gate_and_zero_pickle_security(tmp_path: Path) -> None:
    # 1. Pérdida Tobit L1 censurada (=, >, <), residuo firmado, Spearman y cobertura
    assert censored_log10_abs_error(150.0, 128.0, ">") == 0.0
    assert censored_log10_abs_error(64.0, 128.0, ">") == pytest.approx(math.log10(2.0), rel=1e-5)
    assert censored_log10_abs_error(1.0, 2.0, "<") == 0.0
    assert censored_log10_abs_error(8.0, 2.0, "<") == pytest.approx(math.log10(4.0), rel=1e-5)
    assert censored_log10_abs_error(10.0, 100.0, "=") == pytest.approx(1.0, rel=1e-5)

    assert censored_log10_signed_residual(2.3, 2.1, ">") == 0.0
    assert censored_log10_signed_residual(1.8, 2.1, ">") == pytest.approx(0.3, rel=1e-6)
    assert censored_log10_signed_residual(0.2, 0.3, "<") == 0.0
    assert censored_log10_signed_residual(0.6, 0.3, "<") == pytest.approx(-0.3, rel=1e-6)

    assert censored_spearman([2.0, 8.0, 32.0], [2.0, 8.0, 32.0], ["<", "=", ">"]) == pytest.approx(1.0)
    assert check_conformal_coverage(50.0, 130.0, 128.0, ">") is True
    assert check_conformal_coverage(50.0, 100.0, 128.0, ">") is False
    assert check_conformal_coverage(1.5, 10.0, 2.0, "<") is True
    assert channel_value_to_log10_um("hc50", "hemopi2_hc50", 100.0) == pytest.approx(2.0)

    # 2. Compuerta LOOCV: n < 4 insuficiente
    pairs_3, seed_snap_3 = _make_synthetic_matched_pairs(3, bias_factor=2.5, charge_slope=0.0)
    cal_small = FamilyCalibrator(campaign_id="camp_n3", seed_sequence=seed_snap_3["canonical_sequence"])
    sum_3 = cal_small.fit(pairs_3, seed_snapshot=seed_snap_3, round_num=1)
    assert sum_3["is_fitted"] is False
    assert "Muestra insuficiente (n=3 < 4)" in sum_3["endpoints"]["amp_mic"]["status_message"]

    # 3. Nivel 1 SLSQP con 4 <= n < 6 (n=5, Nivel 2 deshabilitado por n < 6)
    pairs_5, seed_snap_5 = _make_synthetic_matched_pairs(5, bias_factor=3.0, charge_slope=0.0)
    cal_l1 = FamilyCalibrator(campaign_id="camp_l1", seed_sequence=seed_snap_5["canonical_sequence"])
    sum_5 = cal_l1.fit(pairs_5, seed_snapshot=seed_snap_5, round_num=1)
    ep5 = sum_5["endpoints"]["amp_mic"]
    assert ep5["level1_active"] is True
    assert ep5["level2_active"] is False
    assert ep5["level1_loocv_mae_log10"] < ep5["base_loocv_mae_log10"] - 0.015

    # 4. Nivel 2 Delta-Ridge con n >= 6 (n=8) y fuerte pendiente diferencial respecto a semilla
    pairs_8, seed_snap_8 = _make_synthetic_matched_pairs(8, bias_factor=2.4, charge_slope=-0.85)
    cal_l2 = FamilyCalibrator(campaign_id="camp_l2", seed_sequence=seed_snap_8["canonical_sequence"])
    sum_8 = cal_l2.fit(pairs_8, seed_snapshot=seed_snap_8, round_num=1)
    ep8 = sum_8["endpoints"]["amp_mic"]
    assert len(SEED_DELTA_FEATURE_NAMES) == 11
    assert ep8["level2_active"] is True
    assert ep8["ridge_alpha"] in (2.0, 10.0, 30.0, 100.0)
    assert ep8["final_loocv_mae_log10"] < ep8["base_loocv_mae_log10"] - 0.015

    # 5. Compuerta LOOCV rechaza ruido puro (umbral 0.015 MAE)
    pairs_noise, seed_snap_noise = _make_synthetic_matched_pairs(7, noise_sigma=1.0, seed=99)
    cal_noise = FamilyCalibrator(campaign_id="camp_noise", seed_sequence=seed_snap_noise["canonical_sequence"])
    sum_noise = cal_noise.fit(pairs_noise, seed_snapshot=seed_snap_noise, round_num=1)
    assert sum_noise["endpoints"]["amp_mic"]["level2_active"] is False

    # 6. Persistencia JSON zero-pickle + verificación SHA-256 y rechazo por manipulación
    cal_path = tmp_path / "family_calibrator.json"
    cal_l2.save(cal_path)
    assert cal_path.exists()
    assert manifest_path_for(cal_path).exists()
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["artifact_type"] == "family_calibrator"

    reloaded = FamilyCalibrator.load(cal_path, require_manifest=True)
    probe_a = _build_enriched_record("GFLKRIKHVGKKVGKAALKAVKK", name="Probe")
    probe_b = _build_enriched_record("GFLKRIKHVGKKVGKAALKAVKK", name="Probe")
    for p in (probe_a, probe_b):
        p.functional = FunctionalPrediction(
            estimated_mic_um=4.5,
            estimated_ic50_um=14.0,
            hc50_um=150.0,
            channel_predictions={"macrel_amp": mic_um_to_prob(4.5), "plm_amp": mic_um_to_prob(5.0)},
        )
    assert cal_l2.apply_to_record(probe_a) == reloaded.apply_to_record(probe_b)
    assert probe_a.functional.estimated_mic_um == pytest.approx(probe_b.functional.estimated_mic_um)

    # Manipulación de 1 campo en JSON -> ArtifactIntegrityError con require_manifest=True
    raw["seed_sequence"] = "AAAAAAAAAAAA"
    cal_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        FamilyCalibrator.load(cal_path, require_manifest=True)

    # Borrar .sha256.json -> runner._load_campaign_calibrator rechaza carga sin manifiesto (require_manifest=True)
    from src.autopilot.runner import _load_campaign_calibrator

    manifest_path_for(cal_path).unlink()
    runner_warns: List[str] = []
    assert _load_campaign_calibrator(AutopilotConfig(seed_raw_sequence="GFLK", family_calibrator_path=str(cal_path)), "camp_l2", runner_warns) is None
    assert any("Error de integridad" in w for w in runner_warns)

    # También funciona para EndpointCalibrationState directo
    st_rt = EndpointCalibrationState.from_serialized_dict(cal_l2.endpoint_models["amp_mic"].to_serialized_dict())
    assert st_rt.level2_active is True
    assert st_rt.delta_scaler is not None and st_rt.delta_ridge is not None

    # 7. Aislamiento estricto por campaña (camp_1 no absorbe camp_10 ni campañas vacías)
    from src.active_learning import WetLabAssayLog, WetLabAssayRecord
    from src.calibration.calibrator import _collect_campaign_matched_pairs

    other_log = WetLabAssayLog(db_path=tmp_path / "iso_log.duckdb")
    other_log.log_records(
        [
            WetLabAssayRecord(
                campaign_id="camp_10",
                batch_id="camp_10_r1",
                name="Pep10",
                raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
                canonical_sequence="GFLKAIKHVGKAVGKAALKAVKK",
                assay_type="MIC",
                target_name="E. coli",
                reported_mic_um=4.0,
            )
        ]
    )
    c1_dir = tmp_path / "camp_1"
    (c1_dir / "round_1").mkdir(parents=True)
    pairs_iso, seed_iso = _collect_campaign_matched_pairs(c1_dir, other_log)
    assert pairs_iso == []
    assert seed_iso is None


@pytest.mark.integration
def test_cli_run_campaign_subcommands_isolated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    campaigns_root = tmp_path / "campaigns"
    vault_path = tmp_path / "vault_cli.duckdb"
    assay_log_path = tmp_path / "wetlab_cli.duckdb"

    rc_run = run_campaign.main(
        [
            "run-round",
            "--seed",
            "GFLKAIKHVGKAVGKAALKAVKK",
            "--name",
            "CLI_Seed",
            "--campaign-id",
            "camp_cli_audit",
            "--round",
            "1",
            "--batch-size",
            "6",
            "--max-mutations",
            "4",
            "--no-published-models",
            "--no-conformal",
            "--backend-3d",
            "idealized",
            "--no-vault",
            "--campaigns-root",
            str(campaigns_root),
        ]
    )
    assert rc_run == 0
    snap_path = campaigns_root / "camp_cli_audit" / "round_1" / "prediction_snapshot.json"
    assert snap_path.exists()

    snap_rows = json.loads(snap_path.read_text(encoding="utf-8"))
    csv_path = tmp_path / "wetlab_r1.csv"
    lines = ["campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes"]
    for idx, row in enumerate(snap_rows):
        mic_val = max(1.5, float(row["estimated_mic_um"]) * (2.2 + 0.1 * idx))
        lines.append(
            f"camp_cli_audit,1,camp_cli_audit-R1,{row['name']},{row['raw_sequence']},MIC,E. coli ATCC 25922,{mic_val:.2f},uM,CLI"
        )
        lines.append(
            f"camp_cli_audit,1,camp_cli_audit-R1,{row['name']},{row['raw_sequence']},HC50,hRBC,>160,uM,CLI"
        )
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    # Crear vault vacío inicializado en tmp_path
    v = PeptideVaultDB(db_path=vault_path)
    v.initialize_schema()

    rc_ingest = run_campaign.main(
        [
            "ingest-wetlab",
            "--campaign-id",
            "camp_cli_audit",
            "--round",
            "1",
            "--csv",
            str(csv_path),
            "--vault-path",
            str(vault_path),
            "--assay-log-path",
            str(assay_log_path),
            "--campaigns-root",
            str(campaigns_root),
        ]
    )
    assert rc_ingest == 0
    assert (campaigns_root / "camp_cli_audit" / "family_calibrator.json").exists()
    assert (campaigns_root / "camp_cli_audit" / "family_calibrator.json.sha256.json").exists()

    # Verificar wrapper ingest_campaign_wetlab_results no falla en R1 y status CLI reporta campaña
    _ = capsys.readouterr()
    rc_status = run_campaign.main(
        [
            "status",
            "--campaign-id",
            "camp_cli_audit",
            "--campaigns-root",
            str(campaigns_root),
        ]
    )
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert "camp_cli_audit" in status_out
    assert "Validadas: [1]" in status_out

    # Limpieza implícita en tmp_path; smoke check directo de ingest_campaign_wetlab_results para R1 repetido sin fallo
    res_ing = ingest_campaign_wetlab_results(
        campaign_dir=campaigns_root / "camp_cli_audit",
        round_num=1,
        csv_text=csv_path.read_text(encoding="utf-8"),
        vault=v,
        assay_log_path=assay_log_path,
        retrain_global_suite=False,
    )
    assert res_ing["scorecard"].n_matched_peptides == 6
