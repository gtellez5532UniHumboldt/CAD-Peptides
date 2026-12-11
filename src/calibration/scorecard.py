"""Validación experimental contra snapshot congelado y benchmark por predictor individual."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.active_learning import WetLabAssayRecord
from src.calibration.metrics import (
    ENDPOINT_CHANNEL_KEYS,
    censored_log10_abs_error,
    censored_log10_signed_residual,
    censored_spearman,
    channel_value_to_log10_um,
    check_conformal_coverage,
)
from src.models import PeptideRecord


@dataclass
class FamilyValidationScorecard:
    """Resumen completo de validación experimental vs snapshot pre-laboratorio para una ronda."""

    campaign_id: str
    round_num: int
    n_snapshot_peptides: int
    n_matched_peptides: int
    amp_metrics: Dict[str, Any]
    acp_metrics: Dict[str, Any]
    safety_metrics: Dict[str, Any]
    per_predictor_benchmark: List[Dict[str, Any]]
    matched_rows: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "round_num": self.round_num,
            "n_snapshot_peptides": self.n_snapshot_peptides,
            "n_matched_peptides": self.n_matched_peptides,
            "amp_metrics": dict(self.amp_metrics),
            "acp_metrics": dict(self.acp_metrics),
            "safety_metrics": dict(self.safety_metrics),
            "per_predictor_benchmark": list(self.per_predictor_benchmark),
            "matched_rows": list(self.matched_rows),
            "warnings": list(self.warnings),
        }


def _gm_with_op(pairs: List[Tuple[float, str]]) -> Tuple[Optional[float], str]:
    if not pairs:
        return None, "="
    vals = [v for v, _ in pairs]
    ops = [o for _, o in pairs]
    gm = round(float(math.exp(sum(math.log(max(1e-3, v)) for v in vals) / len(vals))), 3)
    if all(o == ">" for o in ops):
        return gm, ">"
    if all(o == "<" for o in ops):
        return gm, "<"
    return gm, "="


def _min_with_op(pairs: List[Tuple[float, str]]) -> Tuple[Optional[float], str]:
    if not pairs:
        return None, "="
    exact = [(v, o) for v, o in pairs if o == "="]
    if exact:
        return round(float(min(v for v, _ in exact)), 2), "="
    idx_min = min(range(len(pairs)), key=lambda i: pairs[i][0])
    return round(float(pairs[idx_min][0]), 2), pairs[idx_min][1]


def _consolidate_peptide_assays(
    wetlab_records: Sequence[WetLabAssayRecord],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Agrupa registros wet-lab individuales por `(canonical_sequence, modification_signature)`."""
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in wetlab_records:
        c_seq = (rec.canonical_sequence or "").strip().upper()
        if not c_seq:
            continue
        m_sig = (rec.modification_signature or "CANONICAL").strip()
        bucket = grouped.setdefault(
            (c_seq, m_sig),
            {
                "name": rec.name,
                "raw_sequence": rec.raw_sequence,
                "canonical_sequence": c_seq,
                "modification_signature": m_sig,
                "mic_pairs": [],
                "ic50_pairs": [],
                "hc50_pairs": [],
                "cc50_pairs": [],
            },
        )
        op = (rec.value_operator or "=").strip()
        if rec.reported_mic_um is not None and rec.reported_mic_um > 0:
            bucket["mic_pairs"].append((float(rec.reported_mic_um), op))
        if rec.reported_ic50_um is not None and rec.reported_ic50_um > 0:
            bucket["ic50_pairs"].append((float(rec.reported_ic50_um), op))
        if rec.reported_hc50_um is not None and rec.reported_hc50_um > 0:
            bucket["hc50_pairs"].append((float(rec.reported_hc50_um), op))
        if rec.reported_cc50_healthy_um is not None and rec.reported_cc50_healthy_um > 0:
            bucket["cc50_pairs"].append((float(rec.reported_cc50_healthy_um), op))

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, b in grouped.items():
        gm_mic, gm_mic_op = _gm_with_op(b["mic_pairs"])
        gm_ic50, gm_ic50_op = _gm_with_op(b["ic50_pairs"])
        min_hc50, hc50_op = _min_with_op(b["hc50_pairs"])
        min_cc50, cc50_op = _min_with_op(b["cc50_pairs"])
        out[key] = {
            **b,
            "obs_gm_mic_um": gm_mic,
            "obs_gm_mic_op": gm_mic_op,
            "obs_gm_ic50_um": gm_ic50,
            "obs_gm_ic50_op": gm_ic50_op,
            "obs_hc50_um": min_hc50,
            "obs_hc50_op": hc50_op,
            "obs_cc50_um": min_cc50,
            "obs_cc50_op": cc50_op,
        }
    return out


def _match_snapshot_and_observations(
    snapshot_rows: Sequence[Dict[str, Any]],
    wetlab_records: Sequence[WetLabAssayRecord],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Empareja filas del snapshot congelado con mediciones consolidadas wet-lab."""
    obs_by_key = _consolidate_peptide_assays(wetlab_records)
    obs_by_seq: Dict[str, List[Dict[str, Any]]] = {}
    for (c_seq, _), val in obs_by_key.items():
        obs_by_seq.setdefault(c_seq, []).append(val)

    warnings: List[str] = []
    matched: List[Dict[str, Any]] = []
    used_obs_keys: set[Tuple[str, str]] = set()

    for snap in snapshot_rows:
        c_seq = str(snap.get("canonical_sequence") or "").strip().upper()
        m_sig = str(snap.get("modification_signature") or "CANONICAL").strip()
        if not c_seq:
            continue
        obs = obs_by_key.get((c_seq, m_sig))
        match_mode = "exact_chemistry"
        if obs is None and c_seq in obs_by_seq:
            obs = obs_by_seq[c_seq][0]
            match_mode = "canonical_fallback"
            warnings.append(
                f"Emparejamiento por secuencia canónica para '{snap.get('name')}': "
                f"snapshot={m_sig} vs CSV={obs['modification_signature']}"
            )
        if obs is None:
            continue
        used_obs_keys.add((obs["canonical_sequence"], obs["modification_signature"]))
        matched.append({"snapshot": dict(snap), "obs": obs, "match_mode": match_mode})

    unmatched_count = len(obs_by_key) - len(used_obs_keys)
    if unmatched_count > 0:
        warnings.append(f"{unmatched_count} péptido(s) del CSV experimental no figuraban en el snapshot de esta ronda.")
    return matched, warnings


def _extract_seed_features_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    n_mod = str(row.get("n_term_mod") or "")
    c_mod = str(row.get("c_term_mod") or "")
    m_sig = str(row.get("modification_signature") or "CANONICAL")
    n_d_aa = 0
    n_nnaa = 0
    if m_sig and m_sig != "CANONICAL":
        for tok in m_sig.split("|"):
            if ":" not in tok:
                continue
            prefix, val = tok.split(":", 1)
            if prefix in ("N", "C"):
                continue
            if val.lower().startswith("d") and len(val) == 2:
                n_d_aa += 1
            else:
                n_nnaa += 1
    return {
        "net_charge_ph7_4": float(row.get("net_charge_ph7_4") or 0.0),
        "mu_h": float(row.get("mu_h") or 0.0),
        "hydrophobic_ratio": float(row.get("hydrophobic_ratio") or 0.0),
        "boman_index": float(row.get("boman_index") or 0.0),
        "aliphatic_index": float(row.get("aliphatic_index") or 0.0),
        "helix_propensity_pct": float(row.get("helix_propensity_pct") or 0.0),
        "is_amidated": 1.0 if ("C:NH2" in m_sig or c_mod.upper() == "NH2") else 0.0,
        "is_acetylated": 1.0 if ("N:Ac" in m_sig or n_mod.lower() == "ac") else 0.0,
        "n_d_aa": float(n_d_aa),
        "n_nnaa": float(n_nnaa),
        "hamming_to_seed": float(row.get("hamming_to_seed") or 0.0),
        "canonical_sequence": str(row.get("canonical_sequence") or ""),
    }


def _build_seed_delta_vector(candidate_feats: Dict[str, Any], seed_feats: Dict[str, Any]) -> np.ndarray:
    c_seq = str(candidate_feats.get("canonical_sequence") or "")
    s_seq = str(seed_feats.get("canonical_sequence") or "")
    ham = float(candidate_feats.get("hamming_to_seed") or 0.0)
    if ham == 0.0 and c_seq and s_seq and len(c_seq) == len(s_seq) and c_seq != s_seq:
        ham = float(sum(1 for a, b in zip(c_seq, s_seq, strict=False) if a != b))
    return np.array(
        [
            float(candidate_feats["net_charge_ph7_4"]) - float(seed_feats.get("net_charge_ph7_4", 0.0)),
            float(candidate_feats["mu_h"]) - float(seed_feats.get("mu_h", 0.0)),
            float(candidate_feats["hydrophobic_ratio"]) - float(seed_feats.get("hydrophobic_ratio", 0.0)),
            float(candidate_feats["boman_index"]) - float(seed_feats.get("boman_index", 0.0)),
            float(candidate_feats["aliphatic_index"]) - float(seed_feats.get("aliphatic_index", 0.0)),
            float(candidate_feats["helix_propensity_pct"]) - float(seed_feats.get("helix_propensity_pct", 0.0)),
            float(candidate_feats["is_amidated"]),
            float(candidate_feats["is_acetylated"]),
            float(candidate_feats["n_d_aa"]),
            float(candidate_feats["n_nnaa"]),
            ham,
        ],
        dtype=float,
    )


def _record_to_snapshot_like(record: PeptideRecord, hamming_to_seed: int = 0) -> Dict[str, Any]:
    f = record.functional
    return {
        "canonical_sequence": record.canonical_sequence,
        "modification_signature": record.chem_info.modification_signature or "CANONICAL",
        "n_term_mod": record.chem_info.n_term_mod or "",
        "c_term_mod": record.chem_info.c_term_mod or "",
        "net_charge_ph7_4": record.descriptors.net_charge_ph7_4,
        "mu_h": record.helical.mu_h,
        "hydrophobic_ratio": record.descriptors.hydrophobic_ratio,
        "boman_index": record.descriptors.boman_index,
        "aliphatic_index": record.descriptors.aliphatic_index,
        "helix_propensity_pct": record.helical.helix_propensity_pct,
        "hamming_to_seed": hamming_to_seed,
        "estimated_mic_um": f.estimated_mic_um,
        "estimated_ic50_um": f.estimated_ic50_um,
        "hc50_um": f.hc50_um,
        "channel_predictions": dict(f.channel_predictions),
    }


def _summarize_potency_metrics(
    preds: List[float],
    obs: List[float],
    ops: List[str],
    seed_obs: Optional[float],
    hit_threshold: float,
    best_key: str,
    seed_key: str,
    hit_key: str,
) -> Dict[str, Any]:
    errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(preds, obs, ops, strict=False)]
    non_gt = [o for o, op in zip(obs, ops, strict=False) if op != ">"]
    best_val = min(non_gt) if non_gt else min(obs)
    active_hits = [1.0 if (o <= hit_threshold and op in ("=", "<")) else 0.0 for o, op in zip(obs, ops, strict=False)]
    return {
        "status": "evaluated",
        "n_matched": len(obs),
        "mae_log10": round(float(np.mean(errs)), 3),
        "spearman_rho": censored_spearman(preds, obs, ops),
        hit_key: round(float(np.mean(active_hits)), 3),
        seed_key: round(seed_obs, 2) if seed_obs is not None else None,
        best_key: round(float(best_val), 2),
        "fold_improvement_vs_seed": round(float(seed_obs / max(0.1, best_val)), 2) if seed_obs is not None else None,
    }


def _benchmark_individual_predictors(matched_pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    predictor_bench: List[Dict[str, Any]] = []
    bench_specs = (
        ("AMP (GM-MIC)", "amp_mic", "obs_gm_mic_um", "obs_gm_mic_op", ENDPOINT_CHANNEL_KEYS["amp_mic"]),
        ("Seguridad (HC50)", "hc50", "obs_hc50_um", "obs_hc50_op", ENDPOINT_CHANNEL_KEYS["hc50"]),
        ("ACP (IC50 Tumor)", "acp_ic50", "obs_gm_ic50_um", "obs_gm_ic50_op", ENDPOINT_CHANNEL_KEYS["acp_ic50"]),
    )
    for ep_label, ep_key, obs_field, op_field, ch_list in bench_specs:
        for ch_name in ch_list:
            p_um_list, o_um_list, o_op_list = [], [], []
            for item in matched_pairs:
                o_val = item["obs"].get(obs_field)
                chs = item["snapshot"].get("channel_predictions") or {}
                if o_val is None or o_val <= 0 or ch_name not in chs:
                    continue
                pred_l10 = channel_value_to_log10_um(ep_key, ch_name, float(chs[ch_name]))
                p_um_list.append(10.0 ** pred_l10)
                o_um_list.append(float(o_val))
                o_op_list.append(str(item["obs"].get(op_field) or "="))
            if not p_um_list:
                continue
            errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(p_um_list, o_um_list, o_op_list, strict=False)]
            signed = [
                censored_log10_signed_residual(math.log10(p), math.log10(o), op)
                for p, o, op in zip(p_um_list, o_um_list, o_op_list, strict=False)
            ]
            predictor_bench.append(
                {
                    "endpoint": ep_label,
                    "predictor": ch_name,
                    "n": len(p_um_list),
                    "mae_log10": round(float(np.mean(errs)), 3),
                    "mean_bias_log10": round(float(np.mean(signed)), 3),
                    "spearman_rho": censored_spearman(p_um_list, o_um_list, o_op_list),
                }
            )
    predictor_bench.sort(key=lambda r: (r["endpoint"], r["mae_log10"]))
    return predictor_bench


def evaluate_family_validation_scorecard(
    snapshot_rows: Sequence[Dict[str, Any]],
    wetlab_records: Sequence[WetLabAssayRecord],
    campaign_id: str = "",
    round_num: int = 1,
) -> FamilyValidationScorecard:
    """Evalúa desempeño predictivo de la ronda contra mediciones wet-lab reales."""
    matched_pairs, warnings = _match_snapshot_and_observations(snapshot_rows, wetlab_records)
    amp_preds, amp_obs, amp_ops = [], [], []
    acp_preds, acp_obs, acp_ops = [], [], []
    hc_preds, hc_obs, hc_ops, hc_cov_hits, hc_thr_hits = [], [], [], [], []
    cc50_vals, si_exp_vals = [], []
    seed_gm_mic = seed_gm_ic50 = None
    table_rows: List[Dict[str, Any]] = []

    for item in matched_pairs:
        snap, obs = item["snapshot"], item["obs"]
        role = str(snap.get("role") or "")
        pred_mic = float(snap.get("estimated_mic_um") or 15.0)
        pred_ic50 = float(snap.get("estimated_ic50_um") or 15.0)
        pred_hc50 = float(snap.get("hc50_um") or 120.0)
        hc_low = float(snap.get("hc50_ci_low") or max(5.0, pred_hc50 * 0.55))
        hc_high = float(snap.get("hc50_ci_high") or max(pred_hc50 * 1.45, 160.0))

        o_mic, o_mic_op = obs["obs_gm_mic_um"], obs["obs_gm_mic_op"]
        o_ic50, o_ic50_op = obs["obs_gm_ic50_um"], obs["obs_gm_ic50_op"]
        o_hc50, o_hc50_op = obs["obs_hc50_um"], obs["obs_hc50_op"]
        o_cc50 = obs["obs_cc50_um"]

        if o_mic is not None:
            amp_preds.append(pred_mic)
            amp_obs.append(o_mic)
            amp_ops.append(o_mic_op)
            if role == "SEED_CONTROL":
                seed_gm_mic = float(o_mic)
        if o_ic50 is not None:
            acp_preds.append(pred_ic50)
            acp_obs.append(o_ic50)
            acp_ops.append(o_ic50_op)
            if role == "SEED_CONTROL":
                seed_gm_ic50 = float(o_ic50)
        if o_hc50 is not None:
            hc_preds.append(pred_hc50)
            hc_obs.append(o_hc50)
            hc_ops.append(o_hc50_op)
            hc_cov_hits.append(check_conformal_coverage(hc_low, hc_high, o_hc50, o_hc50_op))
            obs_safe_120 = (o_hc50 >= 120.0) if o_hc50_op in ("=", ">") else False
            hc_thr_hits.append(obs_safe_120 == (pred_hc50 >= 120.0))
        if o_cc50 is not None:
            cc50_vals.append(float(o_cc50))

        safety_ceil = min([v for v in (o_hc50, o_cc50) if v is not None], default=None)
        pot_vals = [v for v in (o_mic, o_ic50) if v is not None and v > 0]
        si_exp = round(safety_ceil / min(pot_vals), 2) if (safety_ceil is not None and pot_vals) else None
        if si_exp is not None:
            si_exp_vals.append(si_exp)

        table_rows.append(
            {
                "name": snap.get("name"),
                "role": role or "-",
                "raw_sequence": snap.get("raw_sequence"),
                "pred_mic_um": round(pred_mic, 2),
                "obs_gm_mic": f"{'' if o_mic_op == '=' else o_mic_op}{o_mic:.2f}" if o_mic is not None else "-",
                "err_mic_log10": round(censored_log10_abs_error(pred_mic, o_mic, o_mic_op), 3) if o_mic is not None else None,
                "pred_hc50_um": round(pred_hc50, 1),
                "obs_hc50": f"{'' if o_hc50_op == '=' else o_hc50_op}{o_hc50:.1f}" if o_hc50 is not None else "-",
                "err_hc50_log10": round(censored_log10_abs_error(pred_hc50, o_hc50, o_hc50_op), 3) if o_hc50 is not None else None,
                "obs_cc50_pbmcs_um": o_cc50,
                "pred_ic50_acp_um": round(pred_ic50, 2),
                "obs_gm_ic50_acp": f"{'' if o_ic50_op == '=' else o_ic50_op}{o_ic50:.2f}" if o_ic50 is not None else "-",
                "si_experimental": si_exp,
            }
        )

    amp_metrics = (
        _summarize_potency_metrics(
            amp_preds, amp_obs, amp_ops, seed_gm_mic, 16.0, "best_gm_mic_um", "seed_gm_mic_um", "hit_rate_le_16um"
        )
        if amp_obs
        else {"status": "pending_no_assays", "n_matched": 0}
    )
    acp_metrics = (
        _summarize_potency_metrics(
            acp_preds, acp_obs, acp_ops, seed_gm_ic50, 20.0, "best_gm_ic50_um", "seed_gm_ic50_um", "hit_rate_le_20um"
        )
        if acp_obs
        else {
            "status": "pending_no_assays",
            "n_matched": 0,
            "note": "Canal ACP listo en paralelo: carga filas `IC50_TUMOR` cuando quieras activarlo.",
        }
    )
    if hc_obs:
        hc_errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(hc_preds, hc_obs, hc_ops, strict=False)]
        safety_metrics: Dict[str, Any] = {
            "status": "evaluated",
            "n_hc50": len(hc_obs),
            "hc50_mae_log10": round(float(np.mean(hc_errs)), 3),
            "hc50_spearman_rho": censored_spearman(hc_preds, hc_obs, hc_ops),
            "hc50_threshold_acc_120": round(float(np.mean(hc_thr_hits)), 3) if hc_thr_hits else None,
            "conformal_hc50_coverage": round(float(np.mean(hc_cov_hits)), 3) if hc_cov_hits else None,
            "n_cc50": len(cc50_vals),
            "min_cc50_pbmcs_um": round(float(min(cc50_vals)), 2) if cc50_vals else None,
            "best_experimental_si": round(float(max(si_exp_vals)), 2) if si_exp_vals else None,
        }
    else:
        safety_metrics = {
            "status": "pending_no_assays",
            "n_hc50": 0,
            "n_cc50": len(cc50_vals),
            "best_experimental_si": round(float(max(si_exp_vals)), 2) if si_exp_vals else None,
        }

    return FamilyValidationScorecard(
        campaign_id=campaign_id,
        round_num=round_num,
        n_snapshot_peptides=len(snapshot_rows),
        n_matched_peptides=len(matched_pairs),
        amp_metrics=amp_metrics,
        acp_metrics=acp_metrics,
        safety_metrics=safety_metrics,
        per_predictor_benchmark=_benchmark_individual_predictors(matched_pairs),
        matched_rows=table_rows,
        warnings=warnings,
    )
