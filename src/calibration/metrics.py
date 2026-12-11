"""Constantes de endpoints, métricas censuradas (Tobit L1 / Spearman) y utilidades de ruta."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

FAMILY_CALIBRATOR_SCHEMA_VERSION = 1
DEFAULT_CALIBRATOR_FILENAME = "family_calibrator.json"
LEGACY_CALIBRATOR_FILENAME = "family_calibrator.joblib"

ENDPOINT_CHANNEL_KEYS: Dict[str, Tuple[str, ...]] = {
    "amp_mic": ("macrel_amp", "ampeppy_amp", "pyampa_amp", "plm_amp", "qsar_amp"),
    "acp_ic50": ("mtl_acp", "anticp2_acp", "plm_acp", "qsar_acp"),
    "hc50": ("hemopi2_hc50", "plm_hc50", "qsar_hc50"),
}

SEED_DELTA_FEATURE_NAMES: Tuple[str, ...] = (
    "delta_net_charge",
    "delta_mu_h",
    "delta_hydrophobic_ratio",
    "delta_boman_index",
    "delta_aliphatic_index",
    "delta_helix_propensity",
    "is_amidated",
    "is_acetylated",
    "n_d_aa",
    "n_nnaa",
    "hamming_to_seed",
)


def resolve_campaign_calibrator_path(campaign_dir: Path) -> Optional[Path]:
    """Resuelve el artefacto del calibrador priorizando JSON verificado sobre `.joblib` legado."""
    c_dir = Path(campaign_dir)
    json_path = c_dir / DEFAULT_CALIBRATOR_FILENAME
    if json_path.exists():
        return json_path
    legacy_path = c_dir / LEGACY_CALIBRATOR_FILENAME
    if legacy_path.exists():
        return legacy_path
    return None


def prob_to_mic_um(prob: float) -> float:
    """Convierte probabilidad AMP `[0, 1]` a MIC estimado en µM."""
    p = float(np.clip(prob, 0.01, 0.99))
    return float(np.clip(220.0 * math.exp(-4.15 * p), 1.5, 256.0))


def mic_um_to_prob(mic_um: float) -> float:
    """Mapeo inverso monótono de MIC (µM) hacia probabilidad AMP equivalente `[0.01, 0.99]`."""
    m = float(np.clip(mic_um, 1.5, 256.0))
    return float(np.clip(-math.log(m / 220.0) / 4.15, 0.01, 0.99))


def prob_to_ic50_um(acp_prob: float) -> float:
    """Convierte probabilidad ACP `[0, 1]` a IC50 estimado en µM."""
    p = float(np.clip(acp_prob, 0.01, 0.99))
    return float(np.clip(190.0 * math.exp(-3.65 * p), 2.0, 256.0))


def ic50_um_to_acp_score(ic50_um: float) -> float:
    """Mapeo inverso monótono de IC50 tumoral (µM) hacia puntaje ACP `[0.15, 3.00]`."""
    ic = float(np.clip(ic50_um, 2.0, 256.0))
    p = float(np.clip(-math.log(ic / 190.0) / 3.65, 0.05, 0.99))
    return float(np.clip(p * 3.0, 0.15, 3.00))


def channel_value_to_log10_um(endpoint: str, ch_key: str, raw_val: float) -> float:
    """Convierte una salida cruda de predictor a escala homogénea `log10(µM)` según endpoint."""
    if endpoint == "hc50":
        return math.log10(float(np.clip(raw_val, 1.0, 1000.0)))
    if endpoint == "amp_mic":
        if ch_key.endswith("_mic_um"):
            return math.log10(float(np.clip(raw_val, 0.5, 512.0)))
        return math.log10(prob_to_mic_um(raw_val))
    if endpoint == "acp_ic50":
        if ch_key.endswith("_ic50_um"):
            return math.log10(float(np.clip(raw_val, 0.5, 512.0)))
        return math.log10(prob_to_ic50_um(raw_val))
    return math.log10(max(1e-3, float(raw_val)))


def censored_log10_abs_error(y_pred_um: float, y_obs_um: float, op: str = "=") -> float:
    """Pérdida absoluta en `log10(µM)` con soporte estricto para mediciones censuradas (`>`, `<`, `=`)."""
    p_l = math.log10(max(1e-3, float(y_pred_um)))
    o_l = math.log10(max(1e-3, float(y_obs_um)))
    eff_op = (op or "=").strip()
    if eff_op == ">":
        return 0.0 if p_l >= o_l else float(o_l - p_l)
    if eff_op == "<":
        return 0.0 if p_l <= o_l else float(p_l - o_l)
    return float(abs(p_l - o_l))


def censored_log10_signed_residual(y_pred_log10: float, y_obs_log10: float, op: str = "=") -> float:
    """Residuo firmado (`obs - pred`) respetando censura para ajuste Delta-Learning."""
    eff_op = (op or "=").strip()
    if eff_op == ">":
        return 0.0 if y_pred_log10 >= y_obs_log10 else float(y_obs_log10 - y_pred_log10)
    if eff_op == "<":
        return 0.0 if y_pred_log10 <= y_obs_log10 else float(y_obs_log10 - y_pred_log10)
    return float(y_obs_log10 - y_pred_log10)


def censored_spearman(
    preds: Sequence[float],
    obs: Sequence[float],
    ops: Sequence[str],
) -> Optional[float]:
    """Correlación de Spearman con desempate monótono para límites censurados `>` y `<`."""
    if len(preds) < 3 or len(obs) != len(preds):
        return None
    p_arr = np.asarray(preds, dtype=float)
    o_adj = np.array(
        [
            float(v) * (1.25 if (op or "=") == ">" else (0.75 if (op or "=") == "<" else 1.0))
            for v, op in zip(obs, ops, strict=False)
        ],
        dtype=float,
    )
    if float(np.std(p_arr)) < 1e-8 or float(np.std(o_adj)) < 1e-8:
        return None
    rho, _ = spearmanr(p_arr, o_adj)
    if rho is None or math.isnan(float(rho)):
        return None
    return round(float(rho), 3)


def check_conformal_coverage(
    ci_low: float,
    ci_high: float,
    obs_um: float,
    op: str = "=",
) -> bool:
    """Verifica cobertura empírica del intervalo Conformal respetando desigualdades censuradas."""
    eff_op = (op or "=").strip()
    if eff_op == ">":
        return float(ci_high) >= float(obs_um)
    if eff_op == "<":
        return float(ci_low) <= float(obs_um)
    return float(ci_low) <= float(obs_um) <= float(ci_high)
