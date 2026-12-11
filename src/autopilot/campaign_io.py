"""Persistencia y exportación reproducible de rondas de campaña Autopilot DBTL."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

from src.autopilot.models import DEFAULT_CAMPAIGNS_ROOT, AutopilotRoundResult, BatchMemberSpec


def _build_snapshot_row(spec: BatchMemberSpec) -> Dict[str, Any]:
    r = spec.record
    f = r.functional
    d = r.descriptors
    h = r.helical
    dev = r.developability
    return {
        "batch_rank": spec.batch_rank,
        "role": spec.role,
        "id": r.id,
        "name": r.name,
        "raw_sequence": r.raw_sequence or r.canonical_sequence,
        "canonical_sequence": r.canonical_sequence,
        "modification_signature": r.chem_info.modification_signature or "CANONICAL",
        "n_term_mod": r.chem_info.n_term_mod or "",
        "c_term_mod": r.chem_info.c_term_mod or "",
        "mutations_from_seed": "; ".join(spec.mutations_from_seed),
        "hamming_to_seed": spec.hamming_to_seed,
        "engine_source": spec.engine_source,
        "length": d.length,
        "mw_da": round(float(r.chem_info.exact_mw_atomic or d.mw), 2),
        "pi": round(d.pi, 2),
        "net_charge_ph7_4": round(d.net_charge_ph7_4, 2),
        "mu_h": round(h.mu_h, 3),
        "hydrophobic_ratio": round(d.hydrophobic_ratio, 3),
        "boman_index": round(d.boman_index, 3),
        "aliphatic_index": round(d.aliphatic_index, 2),
        "helix_propensity_pct": round(h.helix_propensity_pct, 1),
        "amp_ensemble_prob": round(f.amp_ensemble_prob, 4),
        "estimated_mic_um": round(f.estimated_mic_um, 2),
        "acp_score": round(f.acp_score, 3),
        "acp_ensemble_prob": round(f.acp_ensemble_prob, 4),
        "estimated_ic50_um": round(f.estimated_ic50_um, 2),
        "toxicity_prob": round(f.toxicity_prob, 4),
        "hemolysis_prob": round(f.hemolysis_prob, 4),
        "tox_hemo_sum": round(f.tox_hemo_sum, 3),
        "hc50_um": round(f.hc50_um, 2),
        "hc50_ci_low": round(f.hc50_ci_low, 1),
        "hc50_ci_high": round(f.hc50_ci_high, 1),
        "amp_ci_low": round(f.amp_ci_low, 3),
        "amp_ci_high": round(f.amp_ci_high, 3),
        "acp_ci_low": round(f.acp_ci_low, 3),
        "acp_ci_high": round(f.acp_ci_high, 3),
        "selectivity_index": round(f.selectivity_index, 2),
        "half_life_min": round(f.half_life_min or d.half_life_min, 2),
        "desirability_score": round(f.desirability_score, 3),
        "conservative_desirability": round(f.conservative_desirability, 3),
        "passes_exclusion_filters": bool(f.passes_exclusion_filters),
        "ad_status": f.ad_status,
        "ad_distance": round(f.ad_distance, 4),
        "epistemic_disagreement": round(f.epistemic_disagreement, 4),
        "prediction_source": f.prediction_source,
        "calibrated_by_family_id": f.calibrated_by_family_id,
        "family_calibration_deltas": dict(f.family_calibration_deltas),
        "channel_predictions": dict(f.channel_predictions),
        "chemistry_gap_flags": list(f.chemistry_gap_flags),
        "developability_score": round(dev.developability_score, 3),
        "developability_pass": bool(dev.developability_pass),
        "spps_difficulty_score": round(dev.spps_difficulty_score, 1),
        "mean_plddt_3d": h.mean_plddt_3d,
        "helix_content_3d_pct": h.helix_content_3d_pct,
        "hydrophobic_moment_3d": h.hydrophobic_moment_3d,
        "structure_3d_backend": h.structure_3d_backend,
        "structure_3d_is_fallback": h.structure_3d_is_fallback,
        "selection_rationale": spec.selection_rationale,
    }


def _write_wetlab_template_csv(
    cid: str,
    rnum: int,
    mode: str,
    batch_members: Sequence[BatchMemberSpec],
    tpl_path: Path,
) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "campaign_id",
            "round_num",
            "batch_id",
            "name",
            "raw_sequence",
            "assay_type",
            "target_name",
            "value",
            "unit",
            "notes",
        ]
    )
    batch_tag = f"{cid}-R{rnum}"
    mic_targets = ("E. coli ATCC 25922", "S. aureus ATCC 29213", "P. aeruginosa PAO1")
    for m in batch_members:
        seq_str = m.record.raw_sequence or m.record.canonical_sequence
        for org in mic_targets:
            writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "MIC", org, "", "uM", f"Role={m.role} | Microdilución MH"])
        writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "HC50", "hRBC", "", "uM", f"Role={m.role} | Eritrocitos humanos"])
        writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "CC50_HEALTHY", "PBMCs", "", "uM", f"Role={m.role} | Células sanas"])
        if mode != "AMP_FOCUSED":
            for t_cell in ("MCF-7", "HeLa"):
                writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "IC50_TUMOR", t_cell, "", "uM", f"Role={m.role} | Viabilidad tumoral"])
    tpl_path.write_text(buf.getvalue(), encoding="utf-8")


def _build_round_report_markdown(
    result: AutopilotRoundResult,
    snap_rows: Sequence[Dict[str, Any]],
) -> str:
    cid = result.campaign_id
    rnum = int(result.round_num)
    mode = result.config.targeting_mode
    diag = result.diagnosis

    md_lines = [
        f"# Reporte Autopilot DBTL — Campaña `{cid}` (Ronda {rnum})",
        "",
        f"- **Semilla:** `{diag.seed_name}` (`{diag.raw_sequence}`, {diag.length} aa)",
        f"- **Modo de direccionamiento:** `{mode}` (canal ACP guardado en paralelo en snapshot)",
        f"- **Calibrador de familia activo:** `{'Sí' if result.calibrator_used else 'No (R1 base)'}`",
        "",
        "## Diagnóstico de Cuellos de Botella de la Semilla",
    ]
    md_lines.extend(
        f"- **{bk}:** {val:.2f}"
        for bk, val in sorted(diag.bottlenecks.items(), key=lambda x: -x[1])
    )
    md_lines.extend(["", "## Acciones Planificadas"])
    md_lines.extend(f"- {act}" for act in diag.planned_actions)
    md_lines.extend(
        [
            "",
            "## Lote Experimental Seleccionado",
            "| Rank | Rol | Nombre | Secuencia | Mutaciones | Est. MIC (µM) | Est. HC50 (µM) | Est. IC50 ACP (µM) | AD |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in snap_rows:
        md_lines.append(
            f"| {row['batch_rank']} | {row['role']} | {row['name']} | `{row['raw_sequence']}` | "
            f"{row['mutations_from_seed'] or '-'} | {row['estimated_mic_um']:.1f} | {row['hc50_um']:.1f} | "
            f"{row['estimated_ic50_um']:.1f} | {row['ad_status']} |"
        )
    if mode == "AMP_FOCUSED":
        md_lines.extend(
            [
                "",
                "> **Nota de canal paralelo ACP:** Este paquete se generó en modo `AMP_FOCUSED`, pero "
                "`prediction_snapshot.json` congeló las predicciones tumorales (`estimated_ic50_um`, `acp_score`) "
                "para todos los candidatos. Para activar validación y calibración ACP más adelante, basta añadir "
                "filas con `assay_type = IC50_TUMOR` al CSV experimental.",
            ]
        )
    return "\n".join(md_lines) + "\n"


def export_campaign_round_bundle(
    result_without_files: AutopilotRoundResult,
) -> Dict[str, Path]:
    """Etapa 4: exporta manifiesto, snapshot congelado, orden de síntesis, plantilla wet-lab y reporte."""
    round_dir = result_without_files.round_dir
    round_dir.mkdir(parents=True, exist_ok=True)
    cid = result_without_files.campaign_id
    rnum = int(result_without_files.round_num)
    mode = result_without_files.config.targeting_mode

    snap_rows = [_build_snapshot_row(m) for m in result_without_files.batch_members]
    snap_json_path = round_dir / "prediction_snapshot.json"
    snap_json_path.write_text(json.dumps(snap_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    snap_csv_path = round_dir / "prediction_snapshot.csv"
    df_snap = pd.DataFrame(snap_rows)
    df_snap.to_csv(snap_csv_path, index=False, encoding="utf-8")

    synth_cols = [
        "batch_rank",
        "role",
        "name",
        "raw_sequence",
        "canonical_sequence",
        "modification_signature",
        "mw_da",
        "pi",
        "net_charge_ph7_4",
        "spps_difficulty_score",
        "mutations_from_seed",
        "estimated_mic_um",
        "hc50_um",
        "estimated_ic50_um",
        "chemistry_gap_flags",
        "selection_rationale",
    ]
    synth_df = df_snap[[c for c in synth_cols if c in df_snap.columns]].copy()
    synth_path = round_dir / "synthesis_order_sheet.csv"
    synth_df.to_csv(synth_path, index=False, encoding="utf-8")

    tpl_path = round_dir / f"wetlab_template_round_{rnum}.csv"
    _write_wetlab_template_csv(cid, rnum, mode, result_without_files.batch_members, tpl_path)

    manifest = {
        "campaign_id": cid,
        "round_num": rnum,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_name": result_without_files.config.seed_name,
        "seed_raw_sequence": result_without_files.config.seed_raw_sequence,
        "seed_canonical_sequence": result_without_files.seed_record.canonical_sequence,
        "targeting_mode": mode,
        "batch_size": len(result_without_files.batch_members),
        "max_mutations": result_without_files.config.max_mutations,
        "locked_positions": list(result_without_files.config.locked_positions),
        "chemical_space": result_without_files.config.chemical_space.to_dict(),
        "calibrator_used": result_without_files.calibrator_used,
        "calibrator_summary": result_without_files.calibrator_summary,
        "diagnosis": result_without_files.diagnosis.to_dict(),
        "stage_timings_sec": result_without_files.stage_timings_sec,
        "warnings": result_without_files.warnings,
    }
    manifest_path = round_dir / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = round_dir / "round_report.md"
    report_path.write_text(_build_round_report_markdown(result_without_files, snap_rows), encoding="utf-8")

    return {
        "manifest": manifest_path,
        "prediction_snapshot_json": snap_json_path,
        "prediction_snapshot_csv": snap_csv_path,
        "synthesis_order_sheet": synth_path,
        "wetlab_template": tpl_path,
        "round_report": report_path,
    }


def list_campaigns(campaigns_root: Path = DEFAULT_CAMPAIGNS_ROOT) -> List[Dict[str, Any]]:
    """Lista las campañas DBTL guardadas en disco con sus rondas y calibrador activo."""
    root = Path(campaigns_root)
    if not root.exists():
        return []
    from src.wetlab_calibration import resolve_campaign_calibrator_path

    items: List[Dict[str, Any]] = []
    for c_dir in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not c_dir.is_dir():
            continue
        round_dirs = sorted(
            [r for r in c_dir.glob("round_*") if r.is_dir()],
            key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0,
        )
        if not round_dirs:
            continue
        latest_manifest: Dict[str, Any] = {}
        man_path = round_dirs[-1] / "campaign_manifest.json"
        if man_path.exists():
            try:
                latest_manifest = json.loads(man_path.read_text(encoding="utf-8"))
            except Exception:
                latest_manifest = {}
        rounds = [
            int(r.name.split("_")[-1]) for r in round_dirs if r.name.split("_")[-1].isdigit()
        ]
        validated_rounds = [
            rn for rn in rounds if (c_dir / f"round_{rn}" / f"validation_round_{rn}.json").exists()
        ]
        items.append(
            {
                "campaign_id": c_dir.name,
                "campaign_dir": c_dir,
                "rounds": rounds,
                "validated_rounds": validated_rounds,
                "latest_round": rounds[-1] if rounds else 1,
                "seed_name": latest_manifest.get("seed_name", c_dir.name),
                "seed_raw_sequence": latest_manifest.get("seed_raw_sequence", ""),
                "targeting_mode": latest_manifest.get("targeting_mode", "AMP_FOCUSED"),
                "has_calibrator": resolve_campaign_calibrator_path(c_dir) is not None,
            }
        )
    return items


def load_campaign_round(campaign_dir: Path, round_num: int) -> Dict[str, Any]:
    """Carga los artefactos JSON persistidos de una ronda específica de campaña."""
    c_dir = Path(campaign_dir)
    r_dir = c_dir / f"round_{int(round_num)}"
    out: Dict[str, Any] = {
        "campaign_id": c_dir.name,
        "round_num": int(round_num),
        "round_dir": r_dir,
        "manifest": {},
        "snapshot": [],
        "validation": None,
        "calibration_audit": [],
    }
    man_p = r_dir / "campaign_manifest.json"
    if man_p.exists():
        out["manifest"] = json.loads(man_p.read_text(encoding="utf-8"))
    snap_p = r_dir / "prediction_snapshot.json"
    if snap_p.exists():
        out["snapshot"] = json.loads(snap_p.read_text(encoding="utf-8"))
    val_p = r_dir / f"validation_round_{int(round_num)}.json"
    if val_p.exists():
        out["validation"] = json.loads(val_p.read_text(encoding="utf-8"))
    aud_p = c_dir / "calibration_audit.json"
    if aud_p.exists():
        out["calibration_audit"] = json.loads(aud_p.read_text(encoding="utf-8"))
    return out
