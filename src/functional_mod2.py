"""Fachada pública compatible y adaptadores CLI/sidecar para el Módulo 2 (`src/functional/`)."""

from __future__ import annotations

import csv
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.acp_mtl_predictor import run_mtl_acp_batch
from src.external_predictors import (
    get_external_predictors_status,
    run_ampeppy_batch,
    run_hemopi2_batch,
    run_macrel_batch,
    run_pyampa_batch,
    run_toxinpred3_sidecar_batch,
)
from src.functional import (
    _IMPLEMENTED_EXTERNAL_ADAPTERS,
    _REFERENCE_CONTROLS_BY_SEQ,
    CAVACO_NON_POLAR_SET,
    HAS_PLOTLY,
    MERCI_ACP_MOTIFS,
    MERCI_NON_ACP_MOTIFS,
    PYAMPA_STRAINS,
    TARGETING_PROFILES,
    XDEEP_ACPEP_TISSUES,
    HemoPI2Connector,
    MultiACPEnsembleConnector,
    MultiAMPEnsembleConnector,
    ToxinPred3Connector,
    _apply_ad_penalties_to_conservative_desirability,
    _apply_ad_viability_guard,
    _build_chemistry_gap_flags,
    _compute_anti_reward_hack_penalty,
    _estimate_potency_mic_ic50_um,
    _select_effective_potency_um,
    apply_conformal_plm_result_to_record,
    apply_viability_filters_to_pool,
    compute_cavaco_half_life_detailed,
    compute_derringer_suich_desirability,
    evaluate_peptide_functional,
    evaluate_pool_functional_batch,
    evaluate_pool_with_plm_conformal,
    evaluate_viability_rules,
    fuse_functional_predictions,
    get_targeting_weights,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
    scan_merci_motifs,
    suggest_next_best_action,
)
from src.models import FilterConfig, PeptideRecord

logger = logging.getLogger(__name__)


def get_connectors_status() -> Dict[str, Dict[str, Any]]:
    """Devuelve el estado honesto de disponibilidad y tipo de backend de los 12 conectores del Módulo 2."""
    return get_external_predictors_status(which_fn=shutil.which)


def run_anticp2_batch(sequences: Sequence[str], timeout_sec: int = 30) -> Dict[str, float]:
    """Ejecuta AntiCP 2.0 CLI en un único lote FASTA."""
    cli_anticp2 = shutil.which("anticp2")
    unique_seqs = [s.strip().upper() for s in dict.fromkeys(sequences) if s and s.strip()]
    if not cli_anticp2 or not unique_seqs:
        return {}
    results: Dict[str, float] = {}
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_fa = tmp_path / "batch_input.fa"
            out_csv = tmp_path / "batch_output.csv"
            in_fa.write_text("\n".join(f">seq_{idx}\n{seq}" for idx, seq in enumerate(unique_seqs)) + "\n", encoding="utf-8")
            subprocess.run(  # noqa: S603  # validated local anticp2 CLI, shell=False
                [cli_anticp2, "-i", str(in_fa), "-o", str(out_csv), "-m", "1", "-d", "2"],
                check=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            if out_csv.exists():
                with out_csv.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                for idx, row in enumerate(rows):
                    if idx < len(unique_seqs):
                        raw_val = row.get("Prediction_Score", row.get("Score", ""))
                        if raw_val != "":
                            results[unique_seqs[idx]] = float(np.clip(float(raw_val), 0.05, 0.99))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("AntiCP2 CLI fallback to local QSAR: %s", exc)
        return {}
    return results


def run_toxinpred3_batch(sequences: Sequence[str], timeout_sec: int = 30) -> Dict[str, float]:
    """Ejecuta ToxinPred 3.0 CLI del PATH en un único lote FASTA."""
    cli_path = shutil.which("toxinpred3")
    unique_seqs = [s.strip().upper() for s in dict.fromkeys(sequences) if s and s.strip()]
    if not cli_path or not unique_seqs:
        return {}
    results: Dict[str, float] = {}
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_fa = tmp_path / "batch_input.fa"
            out_csv = tmp_path / "batch_output.csv"
            in_fa.write_text("\n".join(f">seq_{idx}\n{seq}" for idx, seq in enumerate(unique_seqs)) + "\n", encoding="utf-8")
            subprocess.run(  # noqa: S603  # validated local toxinpred3 CLI, shell=False
                [cli_path, "-i", str(in_fa), "-o", str(out_csv), "-m", "1", "-d", "2"],
                check=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            if out_csv.exists():
                with out_csv.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                for idx, row in enumerate(rows):
                    if idx < len(unique_seqs):
                        raw_val = row.get("ML Score", row.get("ML_Score", row.get("Score", "")))
                        if raw_val != "":
                            results[unique_seqs[idx]] = float(np.clip(float(raw_val), 0.01, 0.99))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("ToxinPred3 CLI fallback to local QSAR: %s", exc)
        return {}
    return results


def _apply_external_outputs_to_record(
    rec: PeptideRecord,
    batch_outputs: Dict[str, Dict[str, Any]],
) -> bool:
    key = (rec.canonical_sequence or "").strip().upper()
    if not key:
        return False
    f = rec.functional
    changed = False

    macrel_res = batch_outputs["macrel"]
    if key in macrel_res:
        f.macrel_amp_prob = float(macrel_res[key]["amp_prob"])
        f.channel_predictions["macrel_amp"] = round(f.macrel_amp_prob, 4)
        f.channel_predictions["macrel_hemo"] = round(float(macrel_res[key]["hemo_prob"]), 4)
        f.connector_backends["macrel"] = "Modelo Oficial Local (Macrel 1.6.1 ONNX)"
        changed = True

    ampeppy_res = batch_outputs["ampeppy"]
    if key in ampeppy_res:
        f.ampeppy_prob = float(ampeppy_res[key])
        f.channel_predictions["ampeppy_amp"] = round(f.ampeppy_prob, 4)
        f.connector_backends["ampeppy"] = "Modelo Oficial Local (amPEPpy 1.1.0 RF-CTD)"
        changed = True

    pyampa_res = batch_outputs["pyampa"]
    if key in pyampa_res:
        pa = pyampa_res[key]
        f.amp_probability = float(pa["amp_prob"])
        f.cpp_probability = float(pa["cpp_prob"])
        f.channel_predictions["pyampa_amp"] = round(f.amp_probability, 4)
        f.channel_predictions["pyampa_tox"] = round(float(pa["tox_prob"]), 4)
        if pa.get("strain_activities"):
            f.strain_activities = dict(pa["strain_activities"])
        f.connector_backends["pyampa"] = "Modelo Oficial Local (PyAMPA 5-RF + 11 Cepas)"
        changed = True

    tox_res = batch_outputs["toxinpred3"]
    if key in tox_res:
        f.channel_predictions["toxinpred3_tox"] = round(float(tox_res[key]), 4)
        f.connector_backends["toxinpred3"] = "Modelo Oficial Local (ToxinPred 3.0 Extra-Trees)"
        changed = True
    elif key in pyampa_res:
        f.connector_backends["toxinpred3"] = "Modelo Oficial Local (PyAMPA Tox RF)"

    hemo_res = batch_outputs["hemopi2"]
    if key in hemo_res:
        f.channel_predictions["hemopi2_hemo"] = round(float(hemo_res[key]["hemo_prob"]), 4)
        f.channel_predictions["hemopi2_hc50"] = round(float(np.clip(hemo_res[key]["hc50_um"], 1.0, 1000.0)), 2)
        f.connector_backends["hemopi2"] = "Modelo Oficial Local (HemoPI 2.0 Clf + Reg HC50)"
        changed = True

    anticp2_res = batch_outputs["anticp2"]
    if key in anticp2_res:
        f.anticp2_prob = float(anticp2_res[key])
        f.channel_predictions["anticp2_acp"] = round(f.anticp2_prob, 4)
        changed = True

    mtl_res = batch_outputs["mtl_acp"]
    if key in mtl_res:
        mtl_entry = mtl_res[key]
        f.connector_backends["mtl_acp"] = (
            f"MTL-Peptide ESM2-650M (Main={mtl_entry['acp_main_prob']:.2f}, Alt={mtl_entry['acp_alt_prob']:.2f})"
        )
        f.channel_predictions["mtl_acp"] = round(float(mtl_entry["acp_prob"]), 4)
        f.channel_predictions["mtl_acp_main"] = round(float(mtl_entry["acp_main_prob"]), 4)
        f.channel_predictions["mtl_acp_alt"] = round(float(mtl_entry["acp_alt_prob"]), 4)
        f.channel_predictions["mtl_tox"] = round(float(mtl_entry["tox_prob"]), 4)
        changed = True

    return changed


def evaluate_pool_with_external_predictors(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    selected_connectors: Optional[Sequence[str]] = None,
    use_cache: bool = True,
    family_calibrator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evalúa en lote las secuencias activas usando los modelos publicados en `.predictors/`."""
    cfg = filter_cfg or FilterConfig()
    status_map = get_connectors_status()
    supported_order = ("mtl_acp", "macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2", "anticp2")
    wanted = set(selected_connectors) if selected_connectors is not None else set(supported_order)
    active = [k for k in supported_order if k in wanted and status_map.get(k, {}).get("external_installed")]

    seqs = [r.canonical_sequence.strip().upper() for r in records if r.canonical_sequence]
    if not seqs or not active:
        return {"executed_connectors": [], "updated_records": 0, "per_connector_hits": {}}

    batch_outputs: Dict[str, Dict[str, Any]] = {
        "mtl_acp": run_mtl_acp_batch(seqs, use_cache=use_cache) if "mtl_acp" in active else {},
        "macrel": run_macrel_batch(seqs, use_cache=use_cache) if "macrel" in active else {},
        "ampeppy": run_ampeppy_batch(seqs, use_cache=use_cache) if "ampeppy" in active else {},
        "pyampa": run_pyampa_batch(seqs, use_cache=use_cache) if "pyampa" in active else {},
        "toxinpred3": (
            (run_toxinpred3_sidecar_batch(seqs, use_cache=use_cache) or run_toxinpred3_batch(seqs))
            if "toxinpred3" in active
            else {}
        ),
        "hemopi2": run_hemopi2_batch(seqs, use_cache=use_cache) if "hemopi2" in active else {},
        "anticp2": run_anticp2_batch(seqs) if "anticp2" in active else {},
    }
    per_hits = {k: len(batch_outputs[k]) for k in active}

    updated_count = 0
    for rec in records:
        if not _apply_external_outputs_to_record(rec, batch_outputs):
            continue
        updated_count += 1
        fuse_functional_predictions(
            record=rec,
            filter_cfg=cfg,
            desirability_weights=desirability_weights,
            family_calibrator=family_calibrator,
        )

    return {
        "executed_connectors": active,
        "updated_records": updated_count,
        "per_connector_hits": per_hits,
    }


__all__ = [
    "CAVACO_NON_POLAR_SET",
    "HAS_PLOTLY",
    "MERCI_ACP_MOTIFS",
    "MERCI_NON_ACP_MOTIFS",
    "PYAMPA_STRAINS",
    "TARGETING_PROFILES",
    "XDEEP_ACPEP_TISSUES",
    "_IMPLEMENTED_EXTERNAL_ADAPTERS",
    "_REFERENCE_CONTROLS_BY_SEQ",
    "HemoPI2Connector",
    "MultiACPEnsembleConnector",
    "MultiAMPEnsembleConnector",
    "ToxinPred3Connector",
    "_apply_ad_penalties_to_conservative_desirability",
    "_apply_ad_viability_guard",
    "_build_chemistry_gap_flags",
    "_compute_anti_reward_hack_penalty",
    "_estimate_potency_mic_ic50_um",
    "_select_effective_potency_um",
    "apply_conformal_plm_result_to_record",
    "apply_viability_filters_to_pool",
    "compute_cavaco_half_life_detailed",
    "compute_derringer_suich_desirability",
    "evaluate_peptide_functional",
    "evaluate_pool_functional_batch",
    "evaluate_pool_with_external_predictors",
    "evaluate_pool_with_plm_conformal",
    "evaluate_viability_rules",
    "fuse_functional_predictions",
    "get_connectors_status",
    "get_targeting_weights",
    "plot_cavaco_halflife_breakdown",
    "plot_multiobjective_radar",
    "plot_pyampa_strain_heatmap",
    "plot_redundant_predictors_comparison",
    "plot_viability_quadrants",
    "plot_xdeep_acpep_tissues_heatmap",
    "run_anticp2_batch",
    "run_toxinpred3_batch",
    "scan_merci_motifs",
    "suggest_next_best_action",
]
