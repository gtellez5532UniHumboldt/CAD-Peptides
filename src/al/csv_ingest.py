"""Ingesta CSV wet-lab, consolidación multi-blanco, sincronización Bóveda y plantillas."""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.al.wetlab_log import DEFAULT_WETLAB_DB_PATH, WetLabAssayLog, WetLabAssayRecord
from src.database_mod3 import (
    PeptideVaultDB,
    _extract_sequence_and_mod_signature,
    _safe_float,
    compute_entry_m1_descriptors,
    normalize_activity_category,
)
from src.descriptors_mod1 import compute_descriptors
from src.models import FilterConfig, PeptideRecord

logger = logging.getLogger(__name__)

_HEALTHY_CELL_HINTS: Tuple[str, ...] = (
    "pbmc",
    "hacat",
    "hek293",
    "hek-293",
    "fibroblast",
    "normal",
    "healthy",
    "vero",
    "mrc-5",
    "mrc5",
    "raw264",
    "nhdf",
    "hff",
    "sana",
)


def _normalize_assay_type(raw_type: str, target_name: str = "") -> str:
    """Normaliza el tipo de ensayo experimental en formato largo."""
    t = (raw_type or "").strip().upper().replace("-", "_").replace(" ", "_")
    targ_low = (target_name or "").strip().lower()
    is_healthy_target = any(h in targ_low for h in _HEALTHY_CELL_HINTS)

    if any(k in t for k in ("HC50", "HEMO", "HRBC", "RBC", "ERYTHRO")):
        return "HC50"
    if any(k in t for k in ("CC50", "PBMC", "HEALTHY", "NORMAL", "CYTOTOX")):
        return "CC50_HEALTHY"
    if any(k in t for k in ("MIC", "MBC", "ANTIBACT", "ANTIMICROB", "AMP", "FUNG")):
        return "MIC"
    if any(k in t for k in ("IC50", "TUMOR", "CANCER", "ACP", "ANTITUMOR")):
        return "CC50_HEALTHY" if is_healthy_target else "IC50_TUMOR"
    if is_healthy_target:
        return "CC50_HEALTHY"
    if "rbc" in targ_low or "eritroc" in targ_low or "hemo" in targ_low:
        return "HC50"
    return "MIC"


def _geometric_mean(values: Sequence[float]) -> Optional[float]:
    pos = [float(v) for v in values if v is not None and float(v) > 0.0]
    if not pos:
        return None
    return round(float(math.exp(sum(math.log(v) for v in pos) / len(pos))), 3)


def _infer_category_from_assays(
    raw_cat: str,
    mic_um: Optional[float],
    ic50_um: Optional[float],
    hc50_um: Optional[float],
    cc50_healthy_um: Optional[float] = None,
) -> str:
    if raw_cat and raw_cat.strip():
        return normalize_activity_category(raw_cat)
    safety_vals = [v for v in (hc50_um, cc50_healthy_um) if v is not None and v > 0.0]
    if safety_vals and min(safety_vals) < 60.0:
        return "Hemolytic/Toxic"
    amp_active = mic_um is not None and mic_um <= 32.0
    acp_active = ic50_um is not None and ic50_um <= 32.0
    if amp_active and acp_active:
        return "Dual AMP+ACP"
    if acp_active:
        return "ACP"
    return "AMP"


def _parse_censored_value(raw_val: Any, mw_da: Optional[float] = None) -> Tuple[Optional[float], str, bool]:
    """Detecta operadores de censura ('>', '>=', '<', '<=') y convierte la magnitud a µM."""
    txt = "" if raw_val is None else str(raw_val).strip()
    op = "="
    if txt.startswith((">=", ">", "≥")):
        op = ">"
    elif txt.startswith(("<=", "<", "≤")):
        op = "<"
    val_um = _safe_float(raw_val, mw_da=mw_da)
    return val_um, op, (op != "=")


def _pick(row_norm: Dict[str, str], keys: Sequence[str]) -> str:
    for k in keys:
        if k in row_norm and row_norm[k] is not None and str(row_norm[k]).strip() != "":
            return str(row_norm[k]).strip()
    return ""


def _pick_assay(row_norm: Dict[str, str], keys: Sequence[str]) -> str:
    for k in keys:
        if k in row_norm and row_norm[k] is not None and str(row_norm[k]).strip() != "":
            val = str(row_norm[k]).strip()
            if k.endswith("_ug_ml") and all(u not in val.lower() for u in ("ml", "um", "µm")):
                return f"{val} ug/mL"
            return val
    return ""


def _resolve_row_chemistry(raw_seq: str, m_dict: Dict[str, Any], parse_fn: Any) -> Tuple[str, str, float]:
    try:
        can_seq_parsed, chem_info = parse_fn(raw_seq, monomer_dict=m_dict)
        can_seq, mod_sig = _extract_sequence_and_mod_signature(raw_seq)
        if can_seq_parsed and len(can_seq_parsed) >= 5:
            can_seq = can_seq_parsed
        if chem_info.modification_signature:
            mod_sig = chem_info.modification_signature
        mw_da = (
            float(chem_info.exact_mw_atomic)
            if chem_info.exact_mw_atomic and chem_info.exact_mw_atomic > 0.0
            else compute_descriptors(can_seq, monomer_dict=m_dict).mw
        )
        return can_seq, mod_sig, mw_da
    except (ValueError, TypeError, KeyError) as exc:
        logger.debug("Fallback canonical extraction for wet-lab row %r: %s", raw_seq, exc)
        can_seq, mod_sig = _extract_sequence_and_mod_signature(raw_seq)
        mw_da = compute_descriptors(can_seq, monomer_dict=m_dict).mw if can_seq else 0.0
        return can_seq, mod_sig, mw_da


def _build_long_record(meta: Dict[str, Any], row_norm: Dict[str, str], warnings: List[str]) -> Optional[WetLabAssayRecord]:
    raw_type = _pick(row_norm, ("assay_type", "assay", "endpoint", "tipo_ensayo"))
    raw_val = _pick(row_norm, ("value", "value_um", "measured_value", "measurement", "result", "valor"))
    unit_str = _pick(row_norm, ("unit", "units", "unidad"))
    if raw_val and unit_str and all(u not in raw_val.lower() for u in ("ml", "um", "µm")):
        raw_val = f"{raw_val} {unit_str}"

    val_um, val_op, is_cens = _parse_censored_value(raw_val, mw_da=meta["mw_da"])
    if val_um is None:
        warnings.append(f"Fila {meta['idx']} ('{meta['name']}' / '{meta['target_name']}'): valor numérico vacío o inválido; omitida.")
        return None

    a_type = _normalize_assay_type(raw_type, target_name=meta["target_name"])
    eff_target = meta["target_name"] or {
        "MIC": "Microorganism",
        "IC50_TUMOR": "Tumor_Cell",
        "CC50_HEALTHY": "PBMCs/Healthy_Cell",
        "HC50": "hRBC",
    }.get(a_type, "General")
    mic_v = val_um if a_type == "MIC" else None
    ic50_v = val_um if a_type == "IC50_TUMOR" else None
    cc50_v = val_um if a_type == "CC50_HEALTHY" else None
    hc50_v = val_um if a_type == "HC50" else None

    return WetLabAssayRecord(
        batch_id=meta["batch_id"],
        name=meta["name"],
        raw_sequence=meta["raw_seq"],
        canonical_sequence=meta["can_seq"],
        modification_signature=meta["mod_sig"],
        assay_type=a_type,
        target_name=eff_target,
        measured_value_um=val_um,
        reported_mic_um=mic_v,
        reported_ic50_um=ic50_v,
        reported_cc50_healthy_um=cc50_v,
        reported_hc50_um=hc50_v,
        target_organisms=eff_target,
        activity_category=_infer_category_from_assays(meta["raw_cat"], mic_v, ic50_v, hc50_v, cc50_v),
        notes=meta["notes"],
        value_operator=val_op,
        is_censored=is_cens,
        campaign_id=meta["campaign_id"],
        round_num=meta["round_num"],
        seed_id=meta["seed_id"],
    )


def _build_wide_record(meta: Dict[str, Any], row_norm: Dict[str, str], warnings: List[str]) -> WetLabAssayRecord:
    mw_da = meta["mw_da"]
    mic_val, mic_op, mic_c = _parse_censored_value(_pick_assay(row_norm, ("mic_um", "reported_mic_um", "mic", "mic_ug_ml")), mw_da=mw_da)
    ic50_val, ic_op, ic_c = _parse_censored_value(_pick_assay(row_norm, ("ic50_um", "ic50_tumor_um", "reported_ic50_um", "ic50", "ic50_ug_ml")), mw_da=mw_da)
    cc50_val, cc_op, cc_c = _parse_censored_value(
        _pick_assay(row_norm, ("cc50_healthy_um", "cc50_pbmcs_um", "pbmcs_cc50_um", "cc50_um", "cc50", "cc50_ug_ml")), mw_da=mw_da
    )
    hc50_val, hc_op, hc_c = _parse_censored_value(_pick_assay(row_norm, ("hc50_um", "reported_hc50_um", "hc50", "hc50_ug_ml")), mw_da=mw_da)

    if mic_val is None and ic50_val is None and cc50_val is None and hc50_val is None:
        warnings.append(
            f"Fila {meta['idx']} ('{meta['raw_seq'][:12]}...'): sin valores numéricos de MIC, IC50, CC50 ni HC50; importada solo con categoría."
        )

    ep_ops: Dict[str, str] = {}
    for ep_name, ep_val, ep_op in (
        ("mic", mic_val, mic_op),
        ("ic50", ic50_val, ic_op),
        ("cc50", cc50_val, cc_op),
        ("hc50", hc50_val, hc_op),
    ):
        if ep_val is not None:
            ep_ops[ep_name] = ep_op
    censored_op = next((o for o in ep_ops.values() if o != "="), None)
    primary_op = censored_op or next(iter(ep_ops.values()), "=")
    return WetLabAssayRecord(
        batch_id=meta["batch_id"],
        name=meta["name"],
        raw_sequence=meta["raw_seq"],
        canonical_sequence=meta["can_seq"],
        modification_signature=meta["mod_sig"],
        assay_type="WIDE_SUMMARY",
        target_name=meta["target_name"] or "WideSummary",
        measured_value_um=mic_val or ic50_val or cc50_val or hc50_val,
        reported_mic_um=mic_val,
        reported_ic50_um=ic50_val,
        reported_cc50_healthy_um=cc50_val,
        reported_hc50_um=hc50_val,
        target_organisms=meta["target_name"],
        activity_category=_infer_category_from_assays(meta["raw_cat"], mic_val, ic50_val, hc50_val, cc50_val),
        notes=meta["notes"],
        value_operator=primary_op,
        is_censored=bool(mic_c or ic_c or cc_c or hc_c),
        campaign_id=meta["campaign_id"],
        round_num=meta["round_num"],
        seed_id=meta["seed_id"],
        endpoint_operators=ep_ops,
    )


def parse_wetlab_assay_csv(
    csv_text: str,
    default_batch_id: str = "DBTL-R1",
) -> Tuple[List[WetLabAssayRecord], List[str]]:
    """Parsea CSV experimental *wet-lab* en formato Largo Multi-Blanco o Ancho Resumen."""
    records: List[WetLabAssayRecord] = []
    warnings: List[str] = []
    text = (csv_text or "").strip()
    if not text:
        return records, ["El archivo CSV está vacío."]

    sample = text[:2048]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ";" if sample.count(";") > sample.count(",") else ","

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        return records, ["No se detectaron encabezados en el CSV."]

    from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string

    m_dict = load_monomer_dictionary()
    norm_headers = {str(h).strip().lower().replace(" ", "_") for h in reader.fieldnames if h is not None}
    is_long_format = bool(
        norm_headers.intersection({"assay_type", "assay", "endpoint", "tipo_ensayo"})
        and norm_headers.intersection({"value", "value_um", "measured_value", "measurement", "result", "valor"})
    )

    for idx, raw_row in enumerate(reader, start=2):
        row_norm = {str(k).strip().lower().replace(" ", "_"): (v or "").strip() for k, v in raw_row.items() if k is not None}
        raw_seq = _pick(row_norm, ("raw_sequence", "sequence", "seq", "peptide_sequence"))
        if not raw_seq:
            warnings.append(f"Fila {idx}: secuencia vacía; omitida.")
            continue

        can_seq, mod_sig, mw_da = _resolve_row_chemistry(raw_seq, m_dict, parse_modified_sequence_string)
        if len(can_seq) < 5:
            warnings.append(f"Fila {idx}: secuencia canónica demasiado corta ('{raw_seq}'); omitida.")
            continue

        round_str = _pick(row_norm, ("round_num", "round_number"))
        meta = {
            "idx": idx,
            "raw_seq": raw_seq,
            "can_seq": can_seq,
            "mod_sig": mod_sig,
            "mw_da": mw_da,
            "name": _pick(row_norm, ("name", "peptide_name", "peptide", "id")) or f"WetLab_{idx}",
            "batch_id": _pick(row_norm, ("batch_id", "batch", "round", "ronda")) or default_batch_id,
            "campaign_id": _pick(row_norm, ("campaign_id", "campaign")),
            "seed_id": _pick(row_norm, ("seed_id", "seed", "parent_seed")),
            "round_num": int(re.sub(r"[^0-9]", "", round_str) or 0),
            "target_name": _pick(row_norm, ("target_name", "target", "organism", "target_organisms", "organisms", "cell_line", "strain", "blanco")),
            "raw_cat": _pick(row_norm, ("activity_category", "category", "activity")),
            "notes": _pick(row_norm, ("notes", "assay_notes", "comments")),
        }
        if is_long_format:
            rec = _build_long_record(meta, row_norm, warnings)
            if rec is not None:
                records.append(rec)
        else:
            records.append(_build_wide_record(meta, row_norm, warnings))

    return records, warnings


def _extract_group_assay_metrics(grp: pd.DataFrame, skip_wide_labels: bool = False) -> Dict[str, Any]:
    mic_vals, ic50_vals, cc50_vals, hc50_vals = [], [], [], []
    mic_targets, ic50_targets, cc50_targets = [], [], []
    for _, r in grp.iterrows():
        t_lbl = str(r.get("target_name") or r.get("target_organisms") or "").strip()
        keep_lbl = bool(t_lbl) and (not skip_wide_labels or t_lbl != "WideSummary")
        mv = _safe_float(r.get("reported_mic_um"))
        iv = _safe_float(r.get("reported_ic50_um"))
        cv = _safe_float(r.get("reported_cc50_healthy_um"))
        hv = _safe_float(r.get("reported_hc50_um"))
        if mv is not None and mv > 0:
            mic_vals.append(mv)
            if keep_lbl:
                mic_targets.append(t_lbl if skip_wide_labels else f"{t_lbl} ({mv:.1f})")
        if iv is not None and iv > 0:
            ic50_vals.append(iv)
            if keep_lbl:
                ic50_targets.append(t_lbl if skip_wide_labels else f"{t_lbl} ({iv:.1f})")
        if cv is not None and cv > 0:
            cc50_vals.append(cv)
            if keep_lbl:
                cc50_targets.append(f"{t_lbl}={cv:.1f}uM" if skip_wide_labels else f"{t_lbl} ({cv:.1f})")
        if hv is not None and hv > 0:
            hc50_vals.append(hv)

    gm_mic = _geometric_mean(mic_vals)
    gm_ic50 = _geometric_mean(ic50_vals)
    min_cc50 = round(min(cc50_vals), 2) if cc50_vals else None
    min_hc50 = round(min(hc50_vals), 2) if hc50_vals else None
    safety_vals = [v for v in (min_hc50, min_cc50) if v is not None]
    safety_ceil = round(min(safety_vals), 2) if safety_vals else None
    pot_vals = [v for v in (gm_mic, gm_ic50) if v is not None and v > 0]
    si_exp = round(safety_ceil / min(pot_vals), 2) if (safety_ceil is not None and pot_vals) else None
    return {
        "gm_mic": gm_mic,
        "gm_ic50": gm_ic50,
        "min_cc50": min_cc50,
        "min_hc50": min_hc50,
        "safety_ceil": safety_ceil,
        "si_exp": si_exp,
        "mic_targets": mic_targets,
        "ic50_targets": ic50_targets,
        "cc50_targets": cc50_targets,
    }


def summarize_wetlab_by_peptide(df_log: pd.DataFrame) -> pd.DataFrame:
    """Consolida la bitácora multi-blanco (`wetlab_assays`) en una tabla resumen por péptido."""
    if df_log is None or df_log.empty:
        return pd.DataFrame()

    rows_out: List[Dict[str, Any]] = []
    for (can_seq, mod_sig), grp in df_log.groupby(["canonical_sequence", "modification_signature"], dropna=False):
        pep_name = str(grp["name"].dropna().iloc[0]) if not grp["name"].dropna().empty else str(can_seq)[:10]
        m = _extract_group_assay_metrics(grp, skip_wide_labels=False)
        rows_out.append(
            {
                "Péptido": pep_name,
                "Secuencia": str(can_seq),
                "Modificación": str(mod_sig or "CANONICAL"),
                "Nº Ensayos": int(len(grp)),
                "GM-MIC (µM)": m["gm_mic"],
                "Perfil MIC (Cepas)": ", ".join(dict.fromkeys(m["mic_targets"])) or "-",
                "GM-IC50 Tumor (µM)": m["gm_ic50"],
                "Líneas Tumor": ", ".join(dict.fromkeys(m["ic50_targets"])) or "-",
                "CC50 Sanas/PBMCs (µM)": m["min_cc50"],
                "Células Sanas": ", ".join(dict.fromkeys(m["cc50_targets"])) or "-",
                "HC50 Hemólisis (µM)": m["min_hc50"],
                "Techo Seguridad (µM)": m["safety_ceil"],
                "SI Experimental": m["si_exp"],
            }
        )
    return pd.DataFrame(rows_out)


def _format_target_summary(m: Dict[str, Any], fallback_org: str) -> str:
    parts: List[str] = []
    if m["mic_targets"]:
        uniq_m = list(dict.fromkeys(m["mic_targets"]))
        parts.append(f"MIC({len(uniq_m)}): {', '.join(uniq_m[:5])}")
    if m["ic50_targets"]:
        uniq_i = list(dict.fromkeys(m["ic50_targets"]))
        parts.append(f"IC50_Tumor({len(uniq_i)}): {', '.join(uniq_i[:4])}")
    if m["cc50_targets"]:
        parts.append(f"CC50_Sanas: {', '.join(dict.fromkeys(m['cc50_targets']))}")
    if m["min_hc50"] is not None:
        parts.append(f"HC50_hRBC={m['min_hc50']:.1f}uM")
    return " | ".join(parts) or (fallback_org or "Wet-Lab Assay")


def ingest_wetlab_results_to_vault(
    assay_records: Sequence[WetLabAssayRecord],
    vault: PeptideVaultDB,
    assay_log_path: Path = DEFAULT_WETLAB_DB_PATH,
    retrain_suite: bool = False,
    model_path: Optional[Path] = None,
    engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """Registra mediciones *wet-lab*, consolida en `PeptideVaultDB` y recalibra PLM bajo demanda."""
    if not assay_records:
        return {
            "logged_count": 0,
            "consolidated_peptides": 0,
            "vault_inserted": 0,
            "vault_updated": 0,
            "suite_retrained": False,
            "suite_metadata": {},
        }

    log_db = WetLabAssayLog(db_path=assay_log_path)
    logged = log_db.log_records(assay_records)
    full_log_df = log_db.load_dataframe()
    touched_keys = {(r.canonical_sequence, r.modification_signature) for r in assay_records}
    batch_lookup = {(r.canonical_sequence, r.modification_signature): r for r in assay_records}

    db_entries = []
    for idx, (can_seq, mod_sig) in enumerate(sorted(touched_keys), start=1):
        ref_rec = batch_lookup[(can_seq, mod_sig)]
        sub_df = full_log_df[
            (full_log_df["canonical_sequence"] == can_seq)
            & (full_log_df["modification_signature"] == mod_sig)
        ]
        m = _extract_group_assay_metrics(sub_df, skip_wide_labels=True)
        eff_cat = _infer_category_from_assays(
            raw_cat="" if len(sub_df) > 1 else ref_rec.activity_category,
            mic_um=m["gm_mic"],
            ic50_um=m["gm_ic50"],
            hc50_um=m["min_hc50"],
            cc50_healthy_um=m["min_cc50"],
        )
        db_entries.append(
            compute_entry_m1_descriptors(
                db_id=f"WL-{ref_rec.batch_id}-{idx:03d}",
                name=ref_rec.name,
                sequence=ref_rec.raw_sequence,
                source_db=f"WetLab_{ref_rec.batch_id}",
                activity_category=eff_cat,
                target_organisms=_format_target_summary(m, ref_rec.target_organisms),
                reported_mic_um=m["gm_mic"],
                reported_ic50_um=m["gm_ic50"],
                reported_hc50_um=m["safety_ceil"],
                modification_signature=mod_sig,
            )
        )

    count_before = vault.count_entries()
    total_upserted = int(vault.upsert_entries(db_entries))
    count_after = vault.count_entries()
    ins = max(0, count_after - count_before)
    upd = max(0, total_upserted - ins)

    retrained = False
    suite_meta: Dict[str, Any] = {}
    if retrain_suite:
        from src.ml_predictors_mod2 import get_or_train_conformal_suite

        suite = get_or_train_conformal_suite(vault=vault, model_path=model_path, engine=engine, force_retrain=True)
        retrained = bool(suite.is_fitted)
        suite_meta = dict(suite.metadata)

    return {
        "logged_count": logged,
        "consolidated_peptides": len(db_entries),
        "vault_inserted": ins,
        "vault_updated": upd,
        "suite_retrained": retrained,
        "suite_metadata": suite_meta,
    }


def apply_wetlab_evidence_to_pool(
    pool_records: Sequence[PeptideRecord],
    assay_records: Sequence[WetLabAssayRecord],
    filter_cfg: Optional[FilterConfig] = None,
) -> int:
    """Reconcilia ensayos *wet-lab* con candidatos equivalentes del `peptide_pool` activo."""
    if not pool_records or not assay_records:
        return 0

    from src.functional_mod2 import apply_viability_filters_to_pool

    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    grouped: Dict[Tuple[str, str], List[WetLabAssayRecord]] = {}
    by_seq_only: Dict[str, List[WetLabAssayRecord]] = {}
    for ar in assay_records:
        c_seq = (ar.canonical_sequence or "").strip().upper()
        if not c_seq:
            continue
        m_sig = (ar.modification_signature or "CANONICAL").strip()
        grouped.setdefault((c_seq, m_sig), []).append(ar)
        if m_sig == "CANONICAL":
            by_seq_only.setdefault(c_seq, []).append(ar)

    updated = 0
    touched_records: List[PeptideRecord] = []
    for rec in pool_records:
        c_seq = (rec.canonical_sequence or "").strip().upper()
        m_sig = (rec.chem_info.modification_signature or "CANONICAL").strip()
        matched = grouped.get((c_seq, m_sig)) or (by_seq_only.get(c_seq) if m_sig == "CANONICAL" else None)
        if not matched:
            continue

        if rec.functional.prediction_snapshot_pre_wetlab is None:
            rec.functional.prediction_snapshot_pre_wetlab = {
                "acp_score": rec.functional.acp_score,
                "amp_ensemble_prob": rec.functional.amp_ensemble_prob,
                "hc50_um": rec.functional.hc50_um,
                "estimated_mic_um": rec.functional.estimated_mic_um,
                "estimated_ic50_um": rec.functional.estimated_ic50_um,
                "desirability_score": rec.functional.desirability_score,
                "selectivity_index": rec.functional.selectivity_index,
                "channel_predictions": dict(rec.functional.channel_predictions),
            }

        mic_vals = [float(a.reported_mic_um) for a in matched if a.reported_mic_um and a.reported_mic_um > 0]
        ic50_vals = [float(a.reported_ic50_um) for a in matched if a.reported_ic50_um and a.reported_ic50_um > 0]
        cc50_vals = [float(a.reported_cc50_healthy_um) for a in matched if a.reported_cc50_healthy_um and a.reported_cc50_healthy_um > 0]
        hc50_vals = [float(a.reported_hc50_um) for a in matched if a.reported_hc50_um and a.reported_hc50_um > 0]

        gm_mic_raw, gm_ic50_raw = _geometric_mean(mic_vals), _geometric_mean(ic50_vals)
        gm_mic = round(float(gm_mic_raw), 3) if gm_mic_raw is not None else None
        gm_ic50 = round(float(gm_ic50_raw), 3) if gm_ic50_raw is not None else None
        min_cc50 = round(min(cc50_vals), 2) if cc50_vals else None
        min_hc50 = round(min(hc50_vals), 2) if hc50_vals else None
        safety_candidates = [v for v in (min_hc50, min_cc50) if v is not None]
        safety_ceil = round(min(safety_candidates), 2) if safety_candidates else None

        rec.functional.experimental_reference = {
            "source": "WetLab",
            "batch_id": matched[-1].batch_id,
            "n_assays": len(matched),
            "gm_mic_um": gm_mic,
            "gm_ic50_um": gm_ic50,
            "hc50_um": min_hc50,
            "cc50_healthy_um": min_cc50,
            "safety_ceiling_um": safety_ceil,
        }
        rec.functional.is_experimental_ref = True
        if safety_ceil is not None:
            rec.functional.hc50_um = round(float(safety_ceil), 1)
        if gm_mic is not None and gm_mic > 0:
            rec.functional.estimated_mic_um = round(float(gm_mic), 2)
        if gm_ic50 is not None and gm_ic50 > 0:
            rec.functional.estimated_ic50_um = round(float(gm_ic50), 2)

        eff_pot = (
            rec.functional.estimated_mic_um
            if mode == "AMP_FOCUSED"
            else (
                rec.functional.estimated_ic50_um
                if mode == "ACP_FOCUSED"
                else min(rec.functional.estimated_mic_um, rec.functional.estimated_ic50_um)
            )
        )
        if eff_pot > 0:
            rec.functional.selectivity_index = round(float(rec.functional.hc50_um / eff_pot), 2)
        touched_records.append(rec)
        updated += 1

    if touched_records:
        apply_viability_filters_to_pool(touched_records, filter_cfg=cfg)
    return updated


def generate_wetlab_assay_template_csv(
    records: Sequence[PeptideRecord],
    batch_id: str = "DBTL-R1",
    template_format: str = "wide",
    mic_targets: Sequence[str] = ("E. coli ATCC 25922", "S. aureus ATCC 29213", "P. aeruginosa PAO1"),
    tumor_targets: Sequence[str] = ("MCF-7",),
    healthy_targets: Sequence[str] = ("PBMCs",),
) -> str:
    """Genera una plantilla CSV descargable lista para laboratorio húmedo."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    if template_format.strip().lower() == "long":
        writer.writerow(["batch_id", "name", "raw_sequence", "assay_type", "target_name", "value", "unit", "notes"])
        for r in records:
            seq_str = r.raw_sequence or r.canonical_sequence
            for org in mic_targets:
                writer.writerow([batch_id, r.name, seq_str, "MIC", org, "", "uM", "Microdilución en caldo"])
            for cell in tumor_targets:
                writer.writerow([batch_id, r.name, seq_str, "IC50_TUMOR", cell, "", "uM", "Viabilidad celular tumoral"])
            for hcell in healthy_targets:
                writer.writerow([batch_id, r.name, seq_str, "CC50_HEALTHY", hcell, "", "uM", "Citotoxicidad células sanas"])
            writer.writerow([batch_id, r.name, seq_str, "HC50", "hRBC", "", "uM", "Hemólisis eritrocitos humanos"])
        return buf.getvalue()

    writer.writerow(
        [
            "batch_id",
            "name",
            "raw_sequence",
            "canonical_sequence",
            "mic_um",
            "ic50_um",
            "cc50_healthy_um",
            "hc50_um",
            "target_organisms",
            "activity_category",
            "notes",
        ]
    )
    for r in records:
        writer.writerow(
            [
                batch_id,
                r.name,
                r.raw_sequence or r.canonical_sequence,
                r.canonical_sequence,
                "",
                "",
                "",
                "",
                "E. coli / S. aureus / MCF-7 / PBMCs / hRBC",
                "",
                f"Pred ACP={r.functional.acp_score:.2f} | HC50={r.functional.hc50_um:.1f} uM | AD={r.functional.ad_status}",
            ]
        )
    return buf.getvalue()
