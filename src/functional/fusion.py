"""Fusión multi-canal, deseabilidad Derringer-Suich, filtros de viabilidad y Decision Advisor."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.functional.connectors import (
    _REFERENCE_CONTROLS_BY_SEQ,
    HemoPI2Connector,
    MultiACPEnsembleConnector,
    MultiAMPEnsembleConnector,
    ToxinPred3Connector,
    _compute_anti_reward_hack_penalty,
    compute_cavaco_half_life_detailed,
)
from src.models import (
    DevelopabilityReport,
    FilterConfig,
    FunctionalPrediction,
    HelicalVectorResult,
    PeptideRecord,
    PhysicochemicalDescriptors,
)

TARGETING_PROFILES: Dict[str, Dict[str, Any]] = {
    "MIXED_DUAL": {
        "label": "🧬 Mixta Dual (AMP + ACP Balanceado)",
        "description": "Optimiza simultáneamente actividad antimicrobiana y anticancerígena manteniendo alta selectividad eritrocitaria.",
        "weights": {
            "acp": 0.25,
            "amp": 0.25,
            "safety_tox_hemo": 0.20,
            "hc50": 0.20,
            "half_life": 0.10,
        },
    },
    "AMP_FOCUSED": {
        "label": "🦠 Antimicrobiana Dirigida (AMP)",
        "description": "Prioriza potencia antibacteriana de amplio espectro (PyAMPA/Macrel/CAMPr4), penetración y baja hemólisis.",
        "weights": {
            "amp": 0.35,
            "safety_tox_hemo": 0.25,
            "hc50": 0.25,
            "half_life": 0.10,
            "acp": 0.05,
        },
    },
    "ACP_FOCUSED": {
        "label": "🎯 Anticancerígena Dirigida (ACP)",
        "description": "Prioriza potencia antitumoral (Score ACP / xDeep-AcPEP / AntiCP2) e índice de selectividad frente a eritrocitos.",
        "weights": {
            "acp": 0.38,
            "safety_tox_hemo": 0.25,
            "hc50": 0.25,
            "half_life": 0.07,
            "amp": 0.05,
        },
    },
}


def get_targeting_weights(targeting_mode: str) -> Dict[str, float]:
    """Devuelve los pesos de deseabilidad de Derringer-Suich según el plan de direccionamiento."""
    prof = TARGETING_PROFILES.get(targeting_mode, TARGETING_PROFILES["MIXED_DUAL"])
    return dict(prof["weights"])


def compute_derringer_suich_desirability(
    acp_score: float,
    tox_hemo_sum: float,
    hc50_um: float,
    amp_prob: float = 0.85,
    half_life_min: float = 15.0,
    weights: Optional[Dict[str, float]] = None,
    targeting_mode: str = "MIXED_DUAL",
) -> Tuple[float, Dict[str, float]]:
    """Calcula el índice global de deseabilidad multiobjetivo de Derringer y Suich (D en `[0, 1]`)."""
    w = weights or get_targeting_weights(targeting_mode)

    def _d_max(y: float, low: float, target: float, s: float = 1.0) -> float:
        if y <= low:
            return 0.02
        if y >= target:
            return 1.0
        return float(max(0.02, ((y - low) / (target - low)) ** s))

    def _d_min(y: float, target: float, upper: float, s: float = 1.0) -> float:
        if y <= target:
            return 1.0
        if y >= upper:
            return 0.02
        return float(max(0.02, ((upper - y) / (upper - target)) ** s))

    indiv = {
        "acp": _d_max(acp_score, low=1.80, target=2.85, s=1.2),
        "safety_tox_hemo": _d_min(tox_hemo_sum, target=0.20, upper=0.85, s=1.2),
        "hc50": _d_max(hc50_um, low=80.0, target=280.0, s=1.0),
        "amp": _d_max(amp_prob, low=0.50, target=0.95, s=1.0),
        "half_life": _d_max(half_life_min, low=5.0, target=40.0, s=0.8),
    }
    w_sum = sum(w.values())
    if w_sum <= 0.0:
        return 0.0, indiv
    log_sum = sum(w[k] * math.log(indiv[k]) for k in indiv if k in w)
    return float(math.exp(log_sum / w_sum)), indiv


def evaluate_viability_rules(
    acp_score: float,
    tox_hemo_sum: float,
    hc50_um: float,
    filter_cfg: Optional[FilterConfig] = None,
    amp_prob: float = 1.0,
) -> Tuple[bool, List[str]]:
    """Evalúa las reglas de exclusión multidimensional adaptadas al direccionamiento."""
    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    reasons: List[str] = []

    if mode in ("MIXED_DUAL", "ACP_FOCUSED") and acp_score <= cfg.min_acp_score:
        reasons.append(f"Score ACP bajo ({acp_score:.2f} ≤ {cfg.min_acp_score:.2f})")
    if mode in ("MIXED_DUAL", "AMP_FOCUSED") and amp_prob <= getattr(cfg, "min_amp_prob", 0.75):
        reasons.append(f"Consenso AMP bajo ({amp_prob:.2f} ≤ {getattr(cfg, 'min_amp_prob', 0.75):.2f})")
    if tox_hemo_sum >= cfg.max_tox_hemo_sum:
        reasons.append(f"Riesgo Tox+Hemo alto ({tox_hemo_sum:.2f} ≥ {cfg.max_tox_hemo_sum:.2f})")
    if hc50_um <= cfg.min_hc50_um:
        reasons.append(f"HC50 insuficiente ({hc50_um:.1f} ≤ {cfg.min_hc50_um:.1f} µM)")
    return (len(reasons) == 0), reasons


def _build_chemistry_gap_flags(
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    used_canonical_ml: bool = False,
) -> List[str]:
    """Identifica modificaciones químicas no modeladas nativamente por predictores L-canónicos."""
    flags: List[str] = []
    nnaas = non_natural_positions or {}
    d_count = sum(1 for v in nnaas.values() if str(v).lower().startswith("d") and len(str(v)) == 2)
    other_nnaa = len(nnaas) - d_count
    scope = "Modelos ML/PLM canónicos" if used_canonical_ml else "QSAR/Motivos canónicos"
    if n_term_mod:
        flags.append(f"Cap N-term '{n_term_mod}-': no evaluado directamente por {scope}")
    if c_term_mod:
        flags.append(f"Cap C-term '-{c_term_mod}': no evaluado directamente por {scope} (ajustado en Cavaco t1/2)")
    if d_count > 0:
        flags.append(f"{d_count} D-aminoácido(s): {scope} leen solo esqueleto L; ajuste en HemoPI2-QSAR/Cavaco")
    if other_nnaa > 0:
        flags.append(f"{other_nnaa} NNAA(s): {scope} usan análogo canónico (firma RDKit en PLM/Bóveda)")
    return flags


def _estimate_potency_mic_ic50_um(
    acp_score: float,
    amp_prob: float,
    strain_activities: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Estima potencia antimicrobiana (`MIC µM`) y antitumoral (`IC50 µM`)."""
    eff_amp = float(np.clip(amp_prob, 0.01, 0.99))
    if strain_activities:
        s_vals = [float(v) for v in strain_activities.values() if v is not None]
        if s_vals:
            eff_amp = float(np.clip(0.75 * eff_amp + 0.25 * float(np.mean(s_vals)), 0.01, 0.99))
    eff_acp = float(np.clip(acp_score / 3.0, 0.01, 0.99))
    est_mic = float(np.clip(220.0 * math.exp(-4.15 * eff_amp), 1.5, 256.0))
    est_ic50 = float(np.clip(190.0 * math.exp(-3.65 * eff_acp), 2.0, 256.0))
    return round(est_mic, 2), round(est_ic50, 2)


def _select_effective_potency_um(
    targeting_mode: str,
    estimated_mic_um: float,
    estimated_ic50_um: float,
) -> float:
    if targeting_mode == "AMP_FOCUSED":
        return max(0.5, float(estimated_mic_um))
    if targeting_mode == "ACP_FOCUSED":
        return max(0.5, float(estimated_ic50_um))
    return max(0.5, float(min(estimated_mic_um, estimated_ic50_um)))


def evaluate_peptide_functional(
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
    canonical_sequence: Optional[str] = None,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    has_d_amino_acids: bool = False,
    non_natural_positions: Optional[Dict[int, str]] = None,
    developability: Optional[DevelopabilityReport] = None,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    is_experimental_ref: bool = False,
    use_experimental_reference: bool = False,
    cli_anticp2_override: Optional[float] = None,
    cli_toxinpred3_override: Optional[float] = None,
    anticp2_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
    toxinpred3_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
) -> FunctionalPrediction:
    """Orquesta los canales del Módulo 2 con transparencia de backend y guardia anti-reward-hacking."""
    cfg = filter_cfg or FilterConfig()
    seq = (canonical_sequence or "").strip().upper()
    if not seq and helical.wheel_points:
        seq = "".join(pt.canonical_aa for pt in helical.wheel_points)

    prot_pct = developability.proteolysis_protection_pct if developability is not None else None
    cavaco_info = compute_cavaco_half_life_detailed(
        seq,
        pi_value=descriptors.pi,
        n_term_mod=n_term_mod,
        c_term_mod=c_term_mod,
        has_d_amino_acids=has_d_amino_acids,
        non_natural_positions=non_natural_positions,
        proteolysis_protection_pct=prot_pct,
    )
    half_life_min = float(cavaco_info["t_half_modified_min"])
    ar_penalty = _compute_anti_reward_hack_penalty(seq, descriptors, helical, developability)

    acp_res = MultiACPEnsembleConnector.predict_all(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        cli_prob_override=cli_anticp2_override,
        anticp2_batch_fn=anticp2_batch_fn,
    )
    acp_score = float(acp_res["acp_score"])

    amp_res = MultiAMPEnsembleConnector.predict_all(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
    )
    amp_prob = float(amp_res["amp_probability"])

    tox_prob, backend_tox, used_tox_cli = ToxinPred3Connector.predict(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        cli_prob_override=cli_toxinpred3_override,
        toxinpred3_batch_fn=toxinpred3_batch_fn,
    )
    hemo_prob, hc50_um, backend_hemo = HemoPI2Connector.predict(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        non_natural_positions=non_natural_positions,
    )
    tox_hemo_sum = float(tox_prob + hemo_prob)

    estimated_mic_um, estimated_ic50_um = _estimate_potency_mic_ic50_um(
        acp_score=acp_score,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
        strain_activities=amp_res.get("strain_activities"),
    )
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    eff_potency_um = _select_effective_potency_um(mode, estimated_mic_um, estimated_ic50_um)
    selectivity_index = float(hc50_um / max(0.5, eff_potency_um))

    desirability, _ = compute_derringer_suich_desirability(
        acp_score=acp_score,
        tox_hemo_sum=tox_hemo_sum,
        hc50_um=hc50_um,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
        half_life_min=half_life_min,
        weights=desirability_weights,
        targeting_mode=mode,
    )
    passes, reasons = evaluate_viability_rules(
        acp_score=acp_score,
        tox_hemo_sum=tox_hemo_sum,
        hc50_um=hc50_um,
        filter_cfg=cfg,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
    )

    used_any_cli = bool(acp_res.get("used_external_cli") or used_tox_cli)
    used_any_ref = bool(acp_res.get("used_experimental_ref") or amp_res.get("used_experimental_ref"))
    if used_any_ref:
        pred_source, is_heur = "Experimental_Reference_Override", False
    elif used_any_cli:
        pred_source, is_heur = "Hybrid_CLI_Plus_QSAR_Local", True
    else:
        pred_source, is_heur = "QSAR_Heuristic_Local", True

    exp_ref_snapshot = dict(_REFERENCE_CONTROLS_BY_SEQ[seq]) if seq in _REFERENCE_CONTROLS_BY_SEQ else None
    qsar_channels = {
        "qsar_acp": round(float(acp_res["acp_ensemble_prob"]), 4),
        "qsar_amp": round(float(amp_res["amp_ensemble_prob"]), 4),
        "qsar_tox": round(float(tox_prob), 4),
        "qsar_hemo": round(float(hemo_prob), 4),
        "qsar_hc50": round(float(hc50_um), 2),
        "qsar_mic_um": round(float(estimated_mic_um), 2),
        "qsar_ic50_um": round(float(estimated_ic50_um), 2),
    }
    chem_gaps = _build_chemistry_gap_flags(
        n_term_mod=n_term_mod,
        c_term_mod=c_term_mod,
        non_natural_positions=non_natural_positions,
        used_canonical_ml=False,
    )

    return FunctionalPrediction(
        acp_score=acp_score,
        acp_ensemble_prob=float(acp_res["acp_ensemble_prob"]),
        anticp2_prob=float(acp_res["anticp2_prob"]),
        mlacp2_prob=float(acp_res["mlacp2_prob"]),
        xdeep_acpep_prob=float(acp_res["xdeep_acpep_prob"]),
        acp_bc_prob=float(acp_res["acp_bc_prob"]),
        ennaact_prob=float(acp_res["ennaact_prob"]),
        tissue_ic50_um=acp_res["tissue_ic50_um"],
        amp_probability=amp_prob,
        amp_ensemble_prob=float(amp_res["amp_ensemble_prob"]),
        macrel_amp_prob=float(amp_res["macrel_amp_prob"]),
        ampeppy_prob=float(amp_res["ampeppy_prob"]),
        campr4_prob=float(amp_res["campr4_prob"]),
        dbaasp_pga_prob=float(amp_res["dbaasp_pga_prob"]),
        cpp_probability=float(amp_res["cpp_probability"]),
        toxicity_prob=float(tox_prob),
        hemolysis_prob=float(hemo_prob),
        tox_hemo_sum=float(tox_hemo_sum),
        hc50_um=float(hc50_um),
        estimated_ic50_um=round(float(estimated_ic50_um), 2),
        estimated_mic_um=round(float(estimated_mic_um), 2),
        half_life_min=float(half_life_min),
        selectivity_index=round(float(selectivity_index), 2),
        desirability_score=float(desirability),
        passes_exclusion_filters=bool(passes),
        is_experimental_ref=bool(is_experimental_ref or used_any_ref),
        filter_reasons=reasons,
        merci_acp_motifs=acp_res["pos_motifs"],
        merci_non_acp_motifs=acp_res["neg_motifs"],
        strain_activities=amp_res["strain_activities"],
        connector_backends={
            "acp_suite": acp_res["backend"],
            "amp_suite": amp_res["backend"],
            "toxinpred3": backend_tox,
            "hemopi2": backend_hemo,
            "cavaco_t_half": "Analítico Exacto (Cavaco et al. + corrección NNAAs/D-aa)",
        },
        prediction_source=pred_source,
        is_heuristic_fallback=is_heur,
        anti_reward_hack_penalty=ar_penalty,
        experimental_reference=exp_ref_snapshot,
        conservative_desirability=round(float(desirability * (1.0 - 0.5 * ar_penalty)), 3),
        channel_predictions=qsar_channels,
        epistemic_disagreement=round(
            float(
                np.std([acp_res["anticp2_prob"], acp_res["mlacp2_prob"], acp_res["xdeep_acpep_prob"]])
                if mode == "ACP_FOCUSED"
                else np.std([amp_res["amp_probability"], amp_res["macrel_amp_prob"], amp_res["ampeppy_prob"]])
            ),
            4,
        ),
        chemistry_gap_flags=chem_gaps,
    )


def _consolidate_safety_channels(f: FunctionalPrediction, ch: Dict[str, float], ar_pen: float, pub_tox_vals: List[float]) -> None:
    if pub_tox_vals:
        f.toxicity_prob = round(float(np.mean(pub_tox_vals)), 3)
    elif "plm_tox" in ch:
        f.toxicity_prob = round(float(ch["plm_tox"]), 3)

    if "hemopi2_hc50" in ch:
        f.hc50_um = round(float(np.clip(ch["hemopi2_hc50"], 1.0, 1000.0)), 2)
    elif "plm_hc50" in ch:
        f.hc50_um = round(float(ch["plm_hc50"]), 1)

    if "hemopi2_hemo" in ch:
        f.hemolysis_prob = round(float(ch["hemopi2_hemo"]), 3)
    elif "macrel_hemo" in ch:
        f.hemolysis_prob = round(float(ch["macrel_hemo"]), 3)
    elif "plm_hc50" in ch:
        f.hemolysis_prob = round(float(np.clip(44.0 / (f.hc50_um + 15.0) + 0.2 * ar_pen, 0.04, 0.95)), 3)
    f.tox_hemo_sum = round(float(f.toxicity_prob + f.hemolysis_prob), 3)


def _compute_epistemic_spread(
    ch: Dict[str, float],
    mode: str,
    pub_amp_vals: List[float],
    pub_acp_vals: List[float],
    pub_tox_vals: List[float],
) -> float:
    spread_sources: List[float] = []
    if mode in ("AMP_FOCUSED", "MIXED_DUAL") and len(pub_amp_vals) >= 2:
        spread_sources.append(float(np.std(pub_amp_vals)))
    if mode in ("ACP_FOCUSED", "MIXED_DUAL") and len(pub_acp_vals) >= 2:
        spread_sources.append(float(np.std(pub_acp_vals)))
    if "plm_amp" in ch and pub_amp_vals and mode in ("AMP_FOCUSED", "MIXED_DUAL"):
        spread_sources.append(abs(float(np.mean(pub_amp_vals)) - float(ch["plm_amp"])) * 0.5)
    if "plm_acp" in ch and pub_acp_vals and mode in ("ACP_FOCUSED", "MIXED_DUAL"):
        spread_sources.append(abs(float(np.mean(pub_acp_vals)) - float(ch["plm_acp"])) * 0.5)
    if "plm_hc50" in ch and "hemopi2_hc50" in ch:
        spread_sources.append(
            min(0.40, abs(math.log10(max(1.0, ch["hemopi2_hc50"])) - math.log10(max(1.0, ch["plm_hc50"]))) * 0.4)
        )
    if len(pub_tox_vals) >= 2:
        spread_sources.append(float(np.std(pub_tox_vals)))
    return round(float(np.mean(spread_sources)), 4) if spread_sources else 0.0


def _recenter_conformal_bounds(f: FunctionalPrediction, ch: Dict[str, float]) -> None:
    has_plm_widths = bool(f.plm_model_id) and (
        "plm_ratio_hc50_low" in ch or "plm_half_hc50_low" in ch or f.hc50_ci_low > 0.0
    )
    if not (has_plm_widths and ("plm_ratio_hc50_low" in ch or "plm_half_hc50_low" in ch)):
        return
    f.acp_ci_low = round(float(np.clip(f.acp_score - ch.get("plm_half_acp_score", 0.3), 0.0, 3.0)), 3)
    f.acp_ci_high = round(float(np.clip(f.acp_score + ch.get("plm_half_acp_score_hi", 0.3), f.acp_ci_low, 3.0)), 3)
    f.amp_ci_low = round(float(np.clip(f.amp_ensemble_prob - ch.get("plm_half_amp", 0.15), 0.0, 1.0)), 3)
    f.amp_ci_high = round(float(np.clip(f.amp_ensemble_prob + ch.get("plm_half_amp_hi", 0.15), f.amp_ci_low, 1.0)), 3)
    f.tox_ci_high = round(float(np.clip(f.toxicity_prob + ch.get("plm_half_tox", 0.15), f.toxicity_prob, 1.0)), 3)
    if "plm_ratio_hc50_low" in ch:
        f.hc50_ci_low = round(float(np.clip(f.hc50_um * ch["plm_ratio_hc50_low"], 5.0, f.hc50_um)), 1)
        f.hc50_ci_high = round(float(np.clip(f.hc50_um * ch.get("plm_ratio_hc50_high", 1.8), f.hc50_um, 500.0)), 1)
    else:
        f.hc50_ci_low = round(float(np.clip(f.hc50_um - ch.get("plm_half_hc50_low", 40.0), 5.0, f.hc50_um)), 1)
        f.hc50_ci_high = round(float(max(f.hc50_um, f.hc50_um + ch.get("plm_half_hc50_high", 80.0))), 1)


def fuse_functional_predictions(
    record: PeptideRecord,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    family_calibrator: Optional[Any] = None,
) -> FunctionalPrediction:
    """Consolida canales en `channel_predictions`, recentra CIs Conformales y aplica calibración familiar."""
    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    f = record.functional
    ch = f.channel_predictions

    pub_amp_vals = [ch[k] for k in ("macrel_amp", "ampeppy_amp", "pyampa_amp") if k in ch]
    if pub_amp_vals:
        f.amp_ensemble_prob = round(float(np.mean(pub_amp_vals)), 3)
        f.connector_backends["amp_suite"] = f"Modelos Publicados Locales ({len(pub_amp_vals)} canales reales)"
    elif "plm_amp" in ch:
        f.amp_ensemble_prob = round(float(ch["plm_amp"]), 3)

    pub_acp_vals = [ch[k] for k in ("anticp2_acp", "mtl_acp") if k in ch]
    if pub_acp_vals:
        f.acp_ensemble_prob = round(float(np.mean(pub_acp_vals)), 3)
        f.acp_score = round(float(np.clip(f.acp_ensemble_prob * 3.01, 0.15, 3.00)), 3)
        f.connector_backends["acp_suite"] = (
            "Modelo Local Publicado (MTL-Peptide ESM2-650M)"
            if ("mtl_acp" in ch and "anticp2_acp" not in ch)
            else "CLI AntiCP2 + Modelos Locales"
        )
    elif "plm_acp" in ch:
        f.acp_ensemble_prob = round(float(ch["plm_acp"]), 3)
        f.acp_score = round(float(np.clip(ch["plm_acp"] * 3.01, 0.15, 3.00)), 3)

    pub_tox_vals = [ch[k] for k in ("toxinpred3_tox", "pyampa_tox", "mtl_tox") if k in ch]
    _consolidate_safety_channels(f, ch, float(f.anti_reward_hack_penalty), pub_tox_vals)

    f.estimated_mic_um, f.estimated_ic50_um = _estimate_potency_mic_ic50_um(
        acp_score=f.acp_score,
        amp_prob=f.amp_ensemble_prob or f.amp_probability,
        strain_activities=f.strain_activities,
    )
    f.epistemic_disagreement = _compute_epistemic_spread(ch, mode, pub_amp_vals, pub_acp_vals, pub_tox_vals)
    _recenter_conformal_bounds(f, ch)

    if family_calibrator is not None and getattr(family_calibrator, "is_fitted", False):
        f.family_calibration_deltas = dict(family_calibrator.apply_to_record(record, targeting_mode=mode))
        f.calibrated_by_family_id = str(getattr(family_calibrator, "campaign_id", "family_cal"))

    has_pub_tox = ("toxinpred3_tox" in ch) or ("pyampa_tox" in ch) or ("mtl_tox" in ch)
    has_pub_hemo = ("hemopi2_hc50" in ch) or ("hemopi2_hemo" in ch)
    has_plm = bool(f.plm_model_id) and ("plm_acp" in ch or "plm_amp" in ch)
    if (bool(pub_amp_vals) and has_pub_tox and has_pub_hemo) and (mode == "AMP_FOCUSED" or bool(pub_acp_vals)):
        f.prediction_source = "Published_Local_Models_Batch+Conformal" if has_plm else "Published_Local_Models_Batch"
        f.is_heuristic_fallback = False
    elif has_plm:
        f.prediction_source = f"PLM_Conformal_{int(round((1.0 - f.conformal_alpha) * 100))}%"
        f.is_heuristic_fallback = False
    elif pub_amp_vals or pub_acp_vals or has_pub_tox or has_pub_hemo:
        f.prediction_source = "Hybrid_Published_Local_Plus_QSAR"
        f.is_heuristic_fallback = True

    f.chemistry_gap_flags = _build_chemistry_gap_flags(
        n_term_mod=record.chem_info.n_term_mod,
        c_term_mod=record.chem_info.c_term_mod,
        non_natural_positions=record.chem_info.non_natural_positions,
        used_canonical_ml=(bool(pub_amp_vals) or bool(pub_acp_vals) or has_plm),
    )
    f.selectivity_index = round(
        float(f.hc50_um / _select_effective_potency_um(mode, f.estimated_mic_um, f.estimated_ic50_um)), 2
    )
    apply_viability_filters_to_pool([record], filter_cfg=cfg, desirability_weights=desirability_weights)
    return f


def _apply_ad_penalties_to_conservative_desirability(des_cons: float, ad_status: str) -> float:
    """Aplica la penalización multiplicativa por Dominio de Aplicabilidad (AD)."""
    if ad_status == "Out-of-Domain":
        return des_cons * 0.65
    if ad_status == "Borderline":
        return des_cons * 0.88
    return des_cons


def _apply_ad_viability_guard(
    passes: bool,
    reasons: Sequence[str],
    ad_status: str,
    ad_distance: float,
    filter_cfg: FilterConfig,
) -> Tuple[bool, List[str]]:
    """Registra y aplica el bloqueo por Out-of-Domain sin duplicar mensajes."""
    out_reasons = [r for r in reasons if not r.startswith("Fuera de Dominio de Aplicabilidad")]
    eff_passes = bool(passes)
    if ad_status == "Out-of-Domain":
        out_reasons.append(f"Fuera de Dominio de Aplicabilidad (AD dist={ad_distance:.3f})")
        if getattr(filter_cfg, "exclude_out_of_domain", True):
            eff_passes = False
    return eff_passes, out_reasons


def apply_conformal_plm_result_to_record(
    record: PeptideRecord,
    conf_res: Any,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    family_calibrator: Optional[Any] = None,
) -> PeptideRecord:
    """Registra `ConformalPredictionResult` en `channel_predictions` y consolida vía `fuse_functional_predictions`."""
    cfg = filter_cfg or FilterConfig()
    f = record.functional
    ar_pen = float(f.anti_reward_hack_penalty)

    acp_prob_cal = float(np.clip(conf_res.acp_prob - 0.5 * ar_pen, 0.02, 0.99))
    amp_prob_cal = float(np.clip(conf_res.amp_prob - 0.5 * ar_pen, 0.02, 0.99))
    tox_prob_cal = float(np.clip(conf_res.tox_prob + 0.3 * ar_pen, 0.02, 0.98))
    hc50_cal = float(np.clip(conf_res.hc50_um * (1.0 - 0.65 * ar_pen), 8.0, 420.0))

    acp_score_cal = round(float(np.clip(acp_prob_cal * 3.01, 0.15, 3.00)), 3)
    acp_ci_low_score = round(float(np.clip((conf_res.acp_ci_low - 0.5 * ar_pen) * 3.01, 0.0, 3.00)), 3)
    acp_ci_high_score = round(float(np.clip(conf_res.acp_ci_high * 3.01, acp_ci_low_score, 3.00)), 3)
    amp_ci_low_val = float(max(0.0, conf_res.amp_ci_low - 0.5 * ar_pen))
    hc50_ci_low_val = round(float(np.clip(conf_res.hc50_ci_low * (1.0 - 0.65 * ar_pen), 5.0, hc50_cal)), 1)
    hc50_ci_high_val = round(float(max(hc50_cal, conf_res.hc50_ci_high)), 1)
    tox_ci_high_val = round(float(np.clip(conf_res.tox_ci_high + 0.3 * ar_pen, tox_prob_cal, 1.0)), 3)

    f.channel_predictions.update(
        {
            "plm_acp": round(acp_prob_cal, 4),
            "plm_amp": round(amp_prob_cal, 4),
            "plm_tox": round(tox_prob_cal, 4),
            "plm_hc50": round(hc50_cal, 2),
            "plm_half_acp_score": round(max(0.0, acp_score_cal - acp_ci_low_score), 4),
            "plm_half_acp_score_hi": round(max(0.0, acp_ci_high_score - acp_score_cal), 4),
            "plm_half_amp": round(max(0.0, amp_prob_cal - amp_ci_low_val), 4),
            "plm_half_amp_hi": round(max(0.0, float(conf_res.amp_ci_high) - amp_prob_cal), 4),
            "plm_half_tox": round(max(0.0, tox_ci_high_val - tox_prob_cal), 4),
            "plm_half_hc50_low": round(max(0.0, hc50_cal - hc50_ci_low_val), 2),
            "plm_half_hc50_high": round(max(0.0, hc50_ci_high_val - hc50_cal), 2),
            "plm_ratio_hc50_low": round(float(np.clip(hc50_ci_low_val / max(1.0, hc50_cal), 0.08, 1.0)), 4),
            "plm_ratio_hc50_high": round(float(np.clip(hc50_ci_high_val / max(1.0, hc50_cal), 1.0, 5.0)), 4),
        }
    )
    f.conformal_alpha = float(conf_res.conformal_alpha)
    f.ad_distance = float(conf_res.ad_distance)
    f.ad_status = str(conf_res.ad_status)
    f.plm_model_id = str(conf_res.embedding_backend)
    f.connector_backends["plm_conformal_suite"] = f"{conf_res.model_summary} | {conf_res.embedding_backend}"

    fuse_functional_predictions(
        record=record,
        filter_cfg=cfg,
        desirability_weights=desirability_weights,
        family_calibrator=family_calibrator,
    )
    return record


def evaluate_pool_with_plm_conformal(
    records: Sequence[PeptideRecord],
    conformal_suite: Any,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    engine: Optional[Any] = None,
) -> List[PeptideRecord]:
    """Evalúa un lote completo con la suite PLM + Conformal Prediction + AD."""
    valid_recs = [r for r in records if r.canonical_sequence]
    if not valid_recs:
        return list(records)
    preds = conformal_suite.predict_batch(
        sequences=[r.canonical_sequence for r in valid_recs],
        descriptors_list=[r.descriptors for r in valid_recs],
        helical_list=[r.helical for r in valid_recs],
        smiles_list=[r.chem_info.smiles for r in valid_recs],
        engine=engine,
    )
    for rec, pred in zip(valid_recs, preds, strict=False):
        apply_conformal_plm_result_to_record(
            rec, pred, filter_cfg=filter_cfg, desirability_weights=desirability_weights
        )
    return list(records)


def evaluate_pool_functional_batch(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    use_experimental_reference: bool = False,
    anticp2_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
    toxinpred3_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
) -> List[PeptideRecord]:
    """Evalúa un lote completo invocando CLIs externos en un único lote FASTA."""
    from src.functional_mod2 import run_anticp2_batch, run_toxinpred3_batch

    eff_anticp2 = anticp2_batch_fn or run_anticp2_batch
    eff_tp3 = toxinpred3_batch_fn or run_toxinpred3_batch
    seqs = [r.canonical_sequence for r in records if r.canonical_sequence]
    anticp2_map = eff_anticp2(seqs)
    toxinpred3_map = eff_tp3(seqs)

    for rec in records:
        if not rec.canonical_sequence:
            continue
        has_d_aa = any(
            str(code).lower().startswith("d") and len(str(code)) == 2
            for code in (rec.chem_info.non_natural_positions or {}).values()
        )
        rec.functional = evaluate_peptide_functional(
            descriptors=rec.descriptors,
            helical=rec.helical,
            canonical_sequence=rec.canonical_sequence,
            n_term_mod=rec.chem_info.n_term_mod,
            c_term_mod=rec.chem_info.c_term_mod,
            has_d_amino_acids=has_d_aa,
            non_natural_positions=rec.chem_info.non_natural_positions,
            developability=rec.developability,
            filter_cfg=filter_cfg,
            desirability_weights=desirability_weights,
            is_experimental_ref=rec.functional.is_experimental_ref,
            use_experimental_reference=use_experimental_reference,
            cli_anticp2_override=anticp2_map.get(rec.canonical_sequence.strip().upper()),
            cli_toxinpred3_override=toxinpred3_map.get(rec.canonical_sequence.strip().upper()),
            anticp2_batch_fn=eff_anticp2,
            toxinpred3_batch_fn=eff_tp3,
        )
    return list(records)


def apply_viability_filters_to_pool(
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    desirability_weights: Optional[Dict[str, float]] = None,
) -> Tuple[List[PeptideRecord], List[PeptideRecord]]:
    """Reevalúa reglas de exclusión y deseabilidad de Derringer-Suich sin revertir CIs."""
    viable: List[PeptideRecord] = []
    excluded: List[PeptideRecord] = []
    mode = getattr(filter_cfg, "targeting_mode", "MIXED_DUAL")

    for rec in records:
        f = rec.functional
        amp_val = f.amp_ensemble_prob if f.amp_ensemble_prob > 0 else f.amp_probability
        eff_pot = _select_effective_potency_um(mode, f.estimated_mic_um, f.estimated_ic50_um)
        f.selectivity_index = round(float(f.hc50_um / eff_pot), 2)

        passes, reasons = evaluate_viability_rules(
            acp_score=f.acp_score,
            tox_hemo_sum=f.tox_hemo_sum,
            hc50_um=f.hc50_um,
            filter_cfg=filter_cfg,
            amp_prob=amp_val,
        )
        passes, reasons = _apply_ad_viability_guard(
            passes=passes, reasons=reasons, ad_status=f.ad_status, ad_distance=f.ad_distance, filter_cfg=filter_cfg
        )
        f.passes_exclusion_filters = passes
        f.filter_reasons = reasons

        d_val, _ = compute_derringer_suich_desirability(
            acp_score=f.acp_score,
            tox_hemo_sum=f.tox_hemo_sum,
            hc50_um=f.hc50_um,
            amp_prob=amp_val,
            half_life_min=f.half_life_min or rec.descriptors.half_life_min,
            weights=desirability_weights,
            targeting_mode=mode,
        )
        f.desirability_score = round(float(d_val), 3)
        if f.plm_model_id and f.hc50_ci_low > 0.0:
            ar_pen = float(f.anti_reward_hack_penalty)
            if "hemopi2_hemo" in f.channel_predictions:
                hemo_ucb = float(
                    np.clip(f.hemolysis_prob * math.sqrt(max(1.0, f.hc50_um) / max(5.0, f.hc50_ci_low)), f.hemolysis_prob, 0.99)
                )
            else:
                hemo_ucb = float(
                    np.clip(44.0 / (max(5.0, f.hc50_ci_low) + 15.0) + 0.2 * ar_pen, f.hemolysis_prob, 0.99)
                )
            d_cons, _ = compute_derringer_suich_desirability(
                acp_score=f.acp_ci_low,
                tox_hemo_sum=round(min(2.0, f.tox_ci_high + hemo_ucb), 3),
                hc50_um=f.hc50_ci_low,
                amp_prob=f.amp_ci_low,
                half_life_min=f.half_life_min or rec.descriptors.half_life_min,
                weights=desirability_weights,
                targeting_mode=mode,
            )
            f.conservative_desirability = round(float(_apply_ad_penalties_to_conservative_desirability(d_cons, f.ad_status)), 3)
        else:
            des_cons = float(d_val) * (1.0 - 0.5 * float(f.anti_reward_hack_penalty))
            f.conservative_desirability = round(float(_apply_ad_penalties_to_conservative_desirability(des_cons, f.ad_status)), 3)

        (viable if passes else excluded).append(rec)

    return viable, excluded


def suggest_next_best_action(
    record: PeptideRecord,
    filter_cfg: Optional[FilterConfig] = None,
) -> str:
    """Decision Advisor: diagnostica el cuello de botella y recomienda la acción siguiente."""
    cfg = filter_cfg or FilterConfig()
    f = record.functional
    d = record.descriptors
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    amp_val = f.amp_ensemble_prob if f.amp_ensemble_prob > 0 else f.amp_probability
    min_amp_thr = getattr(cfg, "min_amp_prob", 0.75)

    if d.length > 24:
        return "✂️ Panel 0 (Truncamiento): Secuencia > 24 aa; recortar a ventana 20–23 aa para evitar desajuste hidrofóbico."
    if f.hc50_um <= cfg.min_hc50_um or f.tox_hemo_sum >= cfg.max_tox_hemo_sum:
        return (
            f"⚡ Panel 4 (Motor A — Modular Hidrofobicidad Apolar): Reducir residuos aromáticos/hidrofóbicos "
            f"excesivos para subir HC50 > {cfg.min_hc50_um:.0f} µM (y Tox+Hemo < {cfg.max_tox_hemo_sum:.2f})."
        )
    if mode in ("MIXED_DUAL", "AMP_FOCUSED") and amp_val <= min_amp_thr:
        return (
            f"⚡ Panel 4 (Motor A — Cationicidad Cara Polar K/R): Incrementar carga neta en hemisferio polar "
            f"manteniendo μH para superar Consenso AMP > {min_amp_thr:.2f}."
        )
    if mode in ("MIXED_DUAL", "ACP_FOCUSED") and f.acp_score <= cfg.min_acp_score:
        return (
            f"🎯 Panel 4 (Motor B — Infill NSGA-II): Extrapolar hacia zona de mayor μH y carga catiónica "
            f"para elevar Score ACP > {cfg.min_acp_score:.2f}."
        )
    if f.ad_status == "Out-of-Domain":
        return (
            "🚫 Panel 4 / Módulo 3 (Fuera de Dominio AD): Candidato alejado del espacio calibrado; "
            "acercar a zona In-Domain antes de síntesis."
        )
    if not record.developability.developability_pass:
        flags_txt = "; ".join(record.developability.summary_flags[:2]) or "revisar proteólisis/agregación/SPPS"
        return f"🧪 Módulo 1 (Alerta de Desarrollabilidad): Mitigar antes de síntesis ({flags_txt})."
    if f.is_heuristic_fallback and not f.is_experimental_ref:
        return (
            "🧠 Módulo 2 (Evaluar con ESM-2 + Conformal 90%): Supera filtros QSAR heurísticos; "
            "validar incertidumbre Conformal y Dominio de Aplicabilidad (AD) antes de síntesis."
        )
    if f.half_life_min < 12.0:
        return "⏱️ Panel 4 (Motor A — Mejorar Vida Media Cavaco) o Panel 0: Evaluar Ac-/NH2 o sustitución de Trp lábil."
    return "✅ Candidato óptimo: Listo para validación experimental o exportación."
