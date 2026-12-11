"""
Motor de Validación Experimental y Calibración Wet-Lab Específica de Familia (src/wetlab_calibration.py).

Implementa el Pilar C del ciclo DBTL cerrado:
1. Validación honesta contra el snapshot congelado pre-experimental:
   - Soporte de mediciones censuradas (`>`, `<`, `=`) en pérdida L1 log10 (estilo Tobit),
     correlación monótona de Spearman y cobertura empírica de intervalos Conformales 90%.
   - Evaluación desacoplada por canal: AMP (`GM-MIC`), Seguridad (`HC50` / `CC50` PBMCs)
     y canal paralelo ACP (`IC50_TUMOR`), sin fallar ni penalizar si ACP aún no tiene ensayos.
   - Benchmark por predictor individual (`Macrel`, `amPEPpy`, `PyAMPA`, `MTL-Peptide`,
     `HemoPI 2.0`, `ToxinPred 3.0`, `ConformalPLM`, `QSAR`) sobre la familia de la semilla.
2. Calibrador de Familia en 2 Niveles sin dilución en la bóveda global (`FamilyCalibrator`):
   - Nivel 1 (`n >= 4`): ponderación regularizada de canales + corrección afín de sesgo en log10.
   - Nivel 2 (`n >= 6`): Delta-Learning residual (`Ridge`) sobre diferencias biofísicas/químicas
     respecto a la semilla, protegido por compuerta LOOCV estricta anti-sobreajuste (`loocv_gate`).
   - Cuantil Conformal local ajustado a la dispersión empírica de la familia.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.active_learning import (
    DEFAULT_WETLAB_DB_PATH,
    WetLabAssayLog,
    WetLabAssayRecord,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
)
from src.database_mod3 import PeptideVaultDB
from src.exceptions import ArtifactIntegrityError
from src.functional_mod2 import _select_effective_potency_um
from src.models import PeptideRecord
from src.storage.artifacts import (
    load_verified_joblib,
    save_verified_joblib,
    verify_artifact_manifest,
    write_artifact_manifest,
)

logger = logging.getLogger(__name__)

FAMILY_CALIBRATOR_SCHEMA_VERSION = 1
DEFAULT_CALIBRATOR_FILENAME = "family_calibrator.json"
LEGACY_CALIBRATOR_FILENAME = "family_calibrator.joblib"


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


# Canales crudos por endpoint almacenados en `FunctionalPrediction.channel_predictions`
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


def prob_to_mic_um(prob: float) -> float:
    """Convierte probabilidad AMP [0, 1] a MIC estimado en µM coherente con `_estimate_potency_mic_ic50_um`."""
    p = float(np.clip(prob, 0.01, 0.99))
    return float(np.clip(220.0 * math.exp(-4.15 * p), 1.5, 256.0))


def mic_um_to_prob(mic_um: float) -> float:
    """Mapeo inverso monótono de MIC (µM) hacia probabilidad AMP equivalente [0.01, 0.99]."""
    m = float(np.clip(mic_um, 1.5, 256.0))
    return float(np.clip(-math.log(m / 220.0) / 4.15, 0.01, 0.99))


def prob_to_ic50_um(acp_prob: float) -> float:
    """Convierte probabilidad ACP [0, 1] a IC50 estimado en µM coherente con `_estimate_potency_mic_ic50_um`."""
    p = float(np.clip(acp_prob, 0.01, 0.99))
    return float(np.clip(190.0 * math.exp(-3.65 * p), 2.0, 256.0))


def ic50_um_to_acp_score(ic50_um: float) -> float:
    """Mapeo inverso monótono de IC50 tumoral (µM) hacia puntaje ACP [0.15, 3.00]."""
    ic = float(np.clip(ic50_um, 2.0, 256.0))
    p = float(np.clip(-math.log(ic / 190.0) / 3.65, 0.05, 0.99))
    return float(np.clip(p * 3.0, 0.15, 3.00))


def channel_value_to_log10_um(endpoint: str, ch_key: str, raw_val: float) -> float:
    """Convierte una salida cruda de predictor a escala homogénea log10(µM) según endpoint."""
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
    """Pérdida absoluta en log10(µM) con soporte estricto para mediciones censuradas ('>', '<', '=')."""
    p_l = math.log10(max(1e-3, float(y_pred_um)))
    o_l = math.log10(max(1e-3, float(y_obs_um)))
    eff_op = (op or "=").strip()
    if eff_op == ">":
        return 0.0 if p_l >= o_l else float(o_l - p_l)
    if eff_op == "<":
        return 0.0 if p_l <= o_l else float(p_l - o_l)
    return float(abs(p_l - o_l))


def censored_log10_signed_residual(y_pred_log10: float, y_obs_log10: float, op: str = "=") -> float:
    """Residuo firmado (obs - pred) respetando censura para ajuste Delta-Learning."""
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
    """Correlación de Spearman con desempate monótono para límites censurados '>' y '<'."""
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


@dataclass
class EndpointCalibrationState:
    """Estado calibrado y auditado por LOOCV para un endpoint concreto (`amp_mic`, `acp_ic50`, `hc50`)."""

    endpoint: str
    n_samples: int = 0
    channel_names: List[str] = field(default_factory=list)
    channel_weights: List[float] = field(default_factory=list)
    bias_log10: float = 0.0
    level1_active: bool = False
    level2_active: bool = False
    ridge_alpha: float = 10.0
    delta_scaler: Optional[Any] = None
    delta_ridge: Optional[Any] = None
    base_loocv_mae_log10: Optional[float] = None
    level1_loocv_mae_log10: Optional[float] = None
    level2_loocv_mae_log10: Optional[float] = None
    final_loocv_mae_log10: Optional[float] = None
    local_conformal_q_log10: Optional[float] = None
    status_message: str = "Sin datos suficientes"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "n_samples": self.n_samples,
            "channel_names": list(self.channel_names),
            "channel_weights": [round(float(w), 4) for w in self.channel_weights],
            "bias_log10": round(float(self.bias_log10), 4),
            "level1_active": self.level1_active,
            "level2_active": self.level2_active,
            "ridge_alpha": float(self.ridge_alpha),
            "base_loocv_mae_log10": self.base_loocv_mae_log10,
            "level1_loocv_mae_log10": self.level1_loocv_mae_log10,
            "level2_loocv_mae_log10": self.level2_loocv_mae_log10,
            "final_loocv_mae_log10": self.final_loocv_mae_log10,
            "local_conformal_q_log10": self.local_conformal_q_log10,
            "status_message": self.status_message,
        }

    def to_serialized_dict(self) -> Dict[str, Any]:
        """Serializa el estado completo (incluyendo `StandardScaler` + `Ridge`) a JSON puro sin pickle."""
        scaler_dict: Optional[Dict[str, Any]] = None
        if self.delta_scaler is not None and hasattr(self.delta_scaler, "mean_"):
            n_seen = getattr(self.delta_scaler, "n_samples_seen_", 0)
            scaler_dict = {
                "mean_": [float(x) for x in np.asarray(self.delta_scaler.mean_, dtype=float).tolist()],
                "scale_": [float(x) for x in np.asarray(self.delta_scaler.scale_, dtype=float).tolist()],
                "var_": [float(x) for x in np.asarray(self.delta_scaler.var_, dtype=float).tolist()],
                "n_features_in_": int(getattr(self.delta_scaler, "n_features_in_", len(self.delta_scaler.mean_))),
                "n_samples_seen_": (
                    [int(x) for x in n_seen.tolist()]
                    if isinstance(n_seen, np.ndarray)
                    else int(n_seen)
                ),
            }

        ridge_dict: Optional[Dict[str, Any]] = None
        if self.delta_ridge is not None and hasattr(self.delta_ridge, "coef_"):
            intercept_val = self.delta_ridge.intercept_
            if isinstance(intercept_val, np.ndarray):
                intercept_out: Any = [float(x) for x in intercept_val.tolist()]
            else:
                intercept_out = float(intercept_val)
            ridge_dict = {
                "coef_": [float(x) for x in np.asarray(self.delta_ridge.coef_, dtype=float).tolist()],
                "intercept_": intercept_out,
                "alpha": float(getattr(self.delta_ridge, "alpha", self.ridge_alpha)),
                "n_features_in_": int(getattr(self.delta_ridge, "n_features_in_", len(self.delta_ridge.coef_))),
            }

        return {
            "endpoint": self.endpoint,
            "n_samples": int(self.n_samples),
            "channel_names": list(self.channel_names),
            "channel_weights": [float(w) for w in self.channel_weights],
            "bias_log10": float(self.bias_log10),
            "level1_active": bool(self.level1_active),
            "level2_active": bool(self.level2_active),
            "ridge_alpha": float(self.ridge_alpha),
            "delta_scaler": scaler_dict,
            "delta_ridge": ridge_dict,
            "base_loocv_mae_log10": self.base_loocv_mae_log10,
            "level1_loocv_mae_log10": self.level1_loocv_mae_log10,
            "level2_loocv_mae_log10": self.level2_loocv_mae_log10,
            "final_loocv_mae_log10": self.final_loocv_mae_log10,
            "local_conformal_q_log10": self.local_conformal_q_log10,
            "status_message": str(self.status_message),
        }

    @classmethod
    def from_serialized_dict(cls, data: Dict[str, Any]) -> "EndpointCalibrationState":
        """Reconstruye `EndpointCalibrationState` y estimadores sklearn desde JSON verificado."""
        scaler_obj: Optional[StandardScaler] = None
        raw_sc = data.get("delta_scaler")
        if isinstance(raw_sc, dict):
            sc = StandardScaler()
            sc.mean_ = np.asarray(raw_sc["mean_"], dtype=float)
            sc.scale_ = np.asarray(raw_sc["scale_"], dtype=float)
            sc.var_ = np.asarray(raw_sc["var_"], dtype=float)
            sc.n_features_in_ = int(raw_sc.get("n_features_in_", len(sc.mean_)))
            n_seen_raw = raw_sc.get("n_samples_seen_", 0)
            sc.n_samples_seen_ = (
                np.asarray(n_seen_raw, dtype=int) if isinstance(n_seen_raw, list) else int(n_seen_raw)
            )
            scaler_obj = sc

        ridge_obj: Optional[Ridge] = None
        raw_reg = data.get("delta_ridge")
        if isinstance(raw_reg, dict):
            alpha_v = float(raw_reg.get("alpha", data.get("ridge_alpha", 10.0)))
            reg = Ridge(alpha=alpha_v, random_state=42)
            reg.coef_ = np.asarray(raw_reg["coef_"], dtype=float)
            inter_raw = raw_reg["intercept_"]
            reg.intercept_ = (
                np.asarray(inter_raw, dtype=float) if isinstance(inter_raw, list) else float(inter_raw)
            )
            reg.n_features_in_ = int(raw_reg.get("n_features_in_", len(reg.coef_)))
            ridge_obj = reg

        return cls(
            endpoint=str(data["endpoint"]),
            n_samples=int(data.get("n_samples", 0)),
            channel_names=[str(c) for c in data.get("channel_names", [])],
            channel_weights=[float(w) for w in data.get("channel_weights", [])],
            bias_log10=float(data.get("bias_log10", 0.0)),
            level1_active=bool(data.get("level1_active", False)),
            level2_active=bool(data.get("level2_active", False)),
            ridge_alpha=float(data.get("ridge_alpha", 10.0)),
            delta_scaler=scaler_obj,
            delta_ridge=ridge_obj,
            base_loocv_mae_log10=data.get("base_loocv_mae_log10"),
            level1_loocv_mae_log10=data.get("level1_loocv_mae_log10"),
            level2_loocv_mae_log10=data.get("level2_loocv_mae_log10"),
            final_loocv_mae_log10=data.get("final_loocv_mae_log10"),
            local_conformal_q_log10=data.get("local_conformal_q_log10"),
            status_message=str(data.get("status_message", "Sin datos suficientes")),
        )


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
        key = (c_seq, m_sig)
        bucket = grouped.setdefault(
            key,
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
                v_min = min(v for v, _ in exact)
                return round(float(v_min), 2), "="
            idx_min = min(range(len(pairs)), key=lambda i: pairs[i][0])
            return round(float(pairs[idx_min][0]), 2), pairs[idx_min][1]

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
            cand_obs = obs_by_seq[c_seq][0]
            obs = cand_obs
            match_mode = "canonical_fallback"
            warnings.append(
                f"Emparejamiento por secuencia canónica para '{snap.get('name')}': "
                f"snapshot={m_sig} vs CSV={cand_obs['modification_signature']}"
            )
        if obs is None:
            continue

        used_obs_keys.add((obs["canonical_sequence"], obs["modification_signature"]))
        matched.append(
            {
                "snapshot": dict(snap),
                "obs": obs,
                "match_mode": match_mode,
            }
        )

    unmatched_count = len(obs_by_key) - len(used_obs_keys)
    if unmatched_count > 0:
        warnings.append(
            f"{unmatched_count} péptido(s) del CSV experimental no figuraban en el snapshot de esta ronda."
        )
    return matched, warnings


def _extract_seed_features_dict(row: Dict[str, Any]) -> Dict[str, float]:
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


def _build_seed_delta_vector(
    candidate_feats: Dict[str, Any],
    seed_feats: Dict[str, Any],
) -> np.ndarray:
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


def evaluate_family_validation_scorecard(
    snapshot_rows: Sequence[Dict[str, Any]],
    wetlab_records: Sequence[WetLabAssayRecord],
    campaign_id: str = "",
    round_num: int = 1,
) -> FamilyValidationScorecard:
    """
    Evalúa desempeño predictivo honesto de la ronda contra mediciones wet-lab reales,
    separando AMP, Seguridad (`HC50`/`CC50`) y el canal paralelo ACP, e identificando
    qué predictor individual acertó o sesgó más en la familia de la semilla.
    """
    matched_pairs, warnings = _match_snapshot_and_observations(snapshot_rows, wetlab_records)

    amp_preds, amp_obs, amp_ops = [], [], []
    acp_preds, acp_obs, acp_ops = [], [], []
    hc_preds, hc_obs, hc_ops = [], [], []
    hc_cov_hits: List[bool] = []
    hc_thr_hits: List[bool] = []
    cc50_vals: List[float] = []
    si_exp_vals: List[float] = []
    seed_gm_mic: Optional[float] = None
    seed_gm_ic50: Optional[float] = None

    table_rows: List[Dict[str, Any]] = []
    for item in matched_pairs:
        snap = item["snapshot"]
        obs = item["obs"]
        role = str(snap.get("role") or "")

        pred_mic = float(snap.get("estimated_mic_um") or 15.0)
        pred_ic50 = float(snap.get("estimated_ic50_um") or 15.0)
        pred_hc50 = float(snap.get("hc50_um") or 120.0)
        hc_low = float(snap.get("hc50_ci_low") or max(5.0, pred_hc50 * 0.55))
        hc_high = float(snap.get("hc50_ci_high") or max(pred_hc50 * 1.45, 160.0))

        o_mic = obs["obs_gm_mic_um"]
        o_mic_op = obs["obs_gm_mic_op"]
        o_ic50 = obs["obs_gm_ic50_um"]
        o_ic50_op = obs["obs_gm_ic50_op"]
        o_hc50 = obs["obs_hc50_um"]
        o_hc50_op = obs["obs_hc50_op"]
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
            pred_safe_120 = pred_hc50 >= 120.0
            hc_thr_hits.append(obs_safe_120 == pred_safe_120)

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
                "err_mic_log10": (
                    round(censored_log10_abs_error(pred_mic, o_mic, o_mic_op), 3)
                    if o_mic is not None
                    else None
                ),
                "pred_hc50_um": round(pred_hc50, 1),
                "obs_hc50": f"{'' if o_hc50_op == '=' else o_hc50_op}{o_hc50:.1f}" if o_hc50 is not None else "-",
                "err_hc50_log10": (
                    round(censored_log10_abs_error(pred_hc50, o_hc50, o_hc50_op), 3)
                    if o_hc50 is not None
                    else None
                ),
                "obs_cc50_pbmcs_um": o_cc50,
                "pred_ic50_acp_um": round(pred_ic50, 2),
                "obs_gm_ic50_acp": (
                    f"{'' if o_ic50_op == '=' else o_ic50_op}{o_ic50:.2f}" if o_ic50 is not None else "-"
                ),
                "si_experimental": si_exp,
            }
        )

    # Métricas AMP
    if amp_obs:
        amp_errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(amp_preds, amp_obs, amp_ops, strict=False)]
        best_mic = min(o for o, op in zip(amp_obs, amp_ops, strict=False) if op != ">") if any(op != ">" for op in amp_ops) else min(amp_obs)
        active_hits = [1.0 if (o <= 16.0 and op in ("=", "<")) else 0.0 for o, op in zip(amp_obs, amp_ops, strict=False)]
        amp_metrics = {
            "status": "evaluated",
            "n_matched": len(amp_obs),
            "mae_log10": round(float(np.mean(amp_errs)), 3),
            "spearman_rho": censored_spearman(amp_preds, amp_obs, amp_ops),
            "hit_rate_le_16um": round(float(np.mean(active_hits)), 3),
            "seed_gm_mic_um": round(seed_gm_mic, 2) if seed_gm_mic is not None else None,
            "best_gm_mic_um": round(float(best_mic), 2),
            "fold_improvement_vs_seed": (
                round(float(seed_gm_mic / max(0.1, best_mic)), 2) if seed_gm_mic is not None else None
            ),
        }
    else:
        amp_metrics = {"status": "pending_no_assays", "n_matched": 0}

    # Métricas ACP (canal paralelo)
    if acp_obs:
        acp_errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(acp_preds, acp_obs, acp_ops, strict=False)]
        best_ic50 = min(o for o, op in zip(acp_obs, acp_ops, strict=False) if op != ">") if any(op != ">" for op in acp_ops) else min(acp_obs)
        active_hits_acp = [1.0 if (o <= 20.0 and op in ("=", "<")) else 0.0 for o, op in zip(acp_obs, acp_ops, strict=False)]
        acp_metrics = {
            "status": "evaluated",
            "n_matched": len(acp_obs),
            "mae_log10": round(float(np.mean(acp_errs)), 3),
            "spearman_rho": censored_spearman(acp_preds, acp_obs, acp_ops),
            "hit_rate_le_20um": round(float(np.mean(active_hits_acp)), 3),
            "seed_gm_ic50_um": round(seed_gm_ic50, 2) if seed_gm_ic50 is not None else None,
            "best_gm_ic50_um": round(float(best_ic50), 2),
            "fold_improvement_vs_seed": (
                round(float(seed_gm_ic50 / max(0.1, best_ic50)), 2) if seed_gm_ic50 is not None else None
            ),
        }
    else:
        acp_metrics = {
            "status": "pending_no_assays",
            "n_matched": 0,
            "note": "Canal ACP listo en paralelo: carga filas `IC50_TUMOR` cuando quieras activarlo.",
        }

    # Métricas Seguridad
    if hc_obs:
        hc_errs = [censored_log10_abs_error(p, o, op) for p, o, op in zip(hc_preds, hc_obs, hc_ops, strict=False)]
        safety_metrics = {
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

    # Benchmark por predictor individual
    predictor_bench: List[Dict[str, Any]] = []
    bench_specs = (
        ("AMP (GM-MIC)", "amp_mic", "obs_gm_mic_um", "obs_gm_mic_op", ENDPOINT_CHANNEL_KEYS["amp_mic"]),
        ("Seguridad (HC50)", "hc50", "obs_hc50_um", "obs_hc50_op", ENDPOINT_CHANNEL_KEYS["hc50"]),
        ("ACP (IC50 Tumor)", "acp_ic50", "obs_gm_ic50_um", "obs_gm_ic50_op", ENDPOINT_CHANNEL_KEYS["acp_ic50"]),
    )
    for ep_label, ep_key, obs_field, op_field, ch_list in bench_specs:
        for ch_name in ch_list:
            p_um_list: List[float] = []
            o_um_list: List[float] = []
            o_op_list: List[str] = []
            for item in matched_pairs:
                o_val = item["obs"].get(obs_field)
                if o_val is None or o_val <= 0:
                    continue
                chs = item["snapshot"].get("channel_predictions") or {}
                if ch_name not in chs:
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

    return FamilyValidationScorecard(
        campaign_id=campaign_id,
        round_num=round_num,
        n_snapshot_peptides=len(snapshot_rows),
        n_matched_peptides=len(matched_pairs),
        amp_metrics=amp_metrics,
        acp_metrics=acp_metrics,
        safety_metrics=safety_metrics,
        per_predictor_benchmark=predictor_bench,
        matched_rows=table_rows,
        warnings=warnings,
    )


class FamilyCalibrator:
    """
    Calibrador específico para una familia peptídica sin dilución en la bóveda global.

    Opera en dos niveles protegidos por compuerta LOOCV anti-sobreajuste:
      - Nivel 1 (`n >= 4`): ponderación regularizada de canales + sesgo afín log10.
      - Nivel 2 (`n >= 6`): Delta-Learning residual (`Ridge`) sobre diferencias vs semilla.
    """

    def __init__(self, campaign_id: str = "", seed_sequence: str = "") -> None:
        self.campaign_id = campaign_id
        self.seed_sequence = seed_sequence
        self.seed_features: Dict[str, Any] = {}
        self.is_fitted: bool = False
        self.fitted_rounds: List[int] = []
        self.endpoint_models: Dict[str, EndpointCalibrationState] = {}
        self.audit_history: List[Dict[str, Any]] = []

    @staticmethod
    def _fit_level1_params(
        ch_mat_log10: np.ndarray,
        y_obs_log10: np.ndarray,
        ops: Sequence[str],
    ) -> Tuple[np.ndarray, float]:
        n_samples, n_ch = ch_mat_log10.shape
        w0 = np.full(n_ch, 1.0 / max(1, n_ch), dtype=float)
        if n_samples == 0 or n_ch == 0:
            return w0, 0.0

        def _loss(params: np.ndarray) -> float:
            w = params[:n_ch]
            bias = float(params[-1])
            preds = ch_mat_log10 @ w + bias
            err_sum = 0.0
            for i in range(n_samples):
                r = censored_log10_signed_residual(float(preds[i]), float(y_obs_log10[i]), ops[i])
                err_sum += abs(r)
            reg_w = 0.12 * float(np.sum((w - w0) ** 2))
            reg_b = 0.02 * (bias ** 2)
            return (err_sum / n_samples) + reg_w + reg_b

        x0 = np.concatenate([w0, [0.0]])
        bounds = [(0.0, 1.0)] * n_ch + [(-1.2, 1.2)]
        cons = ({"type": "eq", "fun": lambda p: float(np.sum(p[:n_ch]) - 1.0)},)
        try:
            res = minimize(_loss, x0=x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
            if res.success and np.all(np.isfinite(res.x)):
                w_fit = np.maximum(0.0, res.x[:n_ch])
                s_w = float(np.sum(w_fit))
                w_fit = w_fit / s_w if s_w > 1e-8 else w0
                return w_fit, float(res.x[-1])
        except Exception:
            logger.debug("SLSQP fallback a sesgo simple en Nivel 1", exc_info=True)
        # Fallback: pesos uniformes y mediana del residuo
        raw_res = [
            censored_log10_signed_residual(float(np.mean(ch_mat_log10[i])), float(y_obs_log10[i]), ops[i])
            for i in range(n_samples)
        ]
        return w0, float(np.clip(np.median(raw_res), -1.0, 1.0))

    def _fit_endpoint(
        self,
        endpoint: str,
        records_ep: Sequence[Dict[str, Any]],
    ) -> EndpointCalibrationState:
        n = len(records_ep)
        if n == 0:
            return EndpointCalibrationState(endpoint=endpoint, n_samples=0, status_message="Sin observaciones")

        base_l10 = np.array([float(r["base_log10"]) for r in records_ep], dtype=float)
        obs_l10 = np.array([float(r["obs_log10"]) for r in records_ep], dtype=float)
        ops = [str(r["op"]) for r in records_ep]
        delta_X = np.vstack([r["delta_vec"] for r in records_ep]).astype(float)

        base_errs = [
            censored_log10_abs_error(10.0 ** base_l10[i], 10.0 ** obs_l10[i], ops[i]) for i in range(n)
        ]
        base_mae = round(float(np.mean(base_errs)), 4)

        # Detectar canales disponibles presentes en al menos la mitad de las filas
        cand_channels = list(ENDPOINT_CHANNEL_KEYS[endpoint])
        active_channels: List[str] = []
        for ch_k in cand_channels:
            present = sum(1 for r in records_ep if ch_k in r["channels_log10"])
            if present >= max(1, n // 2):
                active_channels.append(ch_k)

        if not active_channels:
            active_channels = ["__base__"]

        ch_mat = np.zeros((n, len(active_channels)), dtype=float)
        for i, rec in enumerate(records_ep):
            for j, ch_k in enumerate(active_channels):
                ch_mat[i, j] = (
                    float(rec["channels_log10"][ch_k])
                    if ch_k in rec["channels_log10"]
                    else float(base_l10[i])
                )

        if n < 4:
            q_val = round(float(np.quantile(base_errs, 0.90)) if base_errs else 0.35, 3)
            return EndpointCalibrationState(
                endpoint=endpoint,
                n_samples=n,
                channel_names=active_channels,
                channel_weights=[round(1.0 / len(active_channels), 4)] * len(active_channels),
                base_loocv_mae_log10=base_mae,
                final_loocv_mae_log10=base_mae,
                local_conformal_q_log10=q_val,
                status_message=f"Muestra insuficiente (n={n} < 4); usando predicción base",
            )

        # Nivel 1: LOOCV estricto
        lvl1_loocv_preds = np.zeros(n, dtype=float)
        lvl1_loocv_errs: List[float] = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            w_i, b_i = self._fit_level1_params(ch_mat[mask], obs_l10[mask], [ops[k] for k in range(n) if k != i])
            pred_i = float(ch_mat[i] @ w_i + b_i)
            lvl1_loocv_preds[i] = pred_i
            lvl1_loocv_errs.append(censored_log10_abs_error(10.0 ** pred_i, 10.0 ** obs_l10[i], ops[i]))

        lvl1_mae = round(float(np.mean(lvl1_loocv_errs)), 4)
        lvl1_active = lvl1_mae < (base_mae - 0.015)

        if lvl1_active:
            w_full, b_full = self._fit_level1_params(ch_mat, obs_l10, ops)
            prev_preds = ch_mat @ w_full + b_full
            prev_loocv_errs = lvl1_loocv_errs
            best_prev_mae = lvl1_mae
        else:
            w_full = np.full(len(active_channels), 1.0 / len(active_channels), dtype=float)
            b_full = 0.0
            prev_preds = base_l10
            prev_loocv_errs = base_errs
            best_prev_mae = base_mae

        # Nivel 2: Delta-Learning residual (Ridge con selección de alpha + LOOCV Gate)
        lvl2_active = False
        lvl2_mae: Optional[float] = None
        best_alpha = 10.0
        best_lvl2_errs: List[float] = prev_loocv_errs
        final_scaler = None
        final_ridge = None

        if n >= 6 and float(np.std(delta_X)) > 1e-8:
            # Target base por muestra en LOOCV viene de prev_preds (Nivel 1 activo o base)
            base_for_res = lvl1_loocv_preds if lvl1_active else base_l10
            candidate_alphas = (2.0, 10.0, 30.0, 100.0)
            best_cand_mae = float("inf")
            best_cand_errs: List[float] = []

            for alpha_val in candidate_alphas:
                fold_errs: List[float] = []
                for i in range(n):
                    mask = np.ones(n, dtype=bool)
                    mask[i] = False
                    res_train = np.array(
                        [
                            censored_log10_signed_residual(float(base_for_res[k]), float(obs_l10[k]), ops[k])
                            for k in range(n)
                            if k != i
                        ],
                        dtype=float,
                    )
                    sc = StandardScaler()
                    X_tr_s = sc.fit_transform(delta_X[mask])
                    X_te_s = sc.transform(delta_X[i : i + 1])
                    reg = Ridge(alpha=float(alpha_val), random_state=42)
                    reg.fit(X_tr_s, res_train)
                    pred_corr = float(base_for_res[i]) + float(np.clip(reg.predict(X_te_s)[0], -0.9, 0.9))
                    fold_errs.append(censored_log10_abs_error(10.0 ** pred_corr, 10.0 ** obs_l10[i], ops[i]))
                mae_a = float(np.mean(fold_errs))
                if mae_a < best_cand_mae:
                    best_cand_mae = mae_a
                    best_alpha = float(alpha_val)
                    best_cand_errs = fold_errs

            lvl2_mae = round(best_cand_mae, 4)
            if lvl2_mae < (best_prev_mae - 0.015):
                lvl2_active = True
                best_lvl2_errs = best_cand_errs
                res_all = np.array(
                    [
                        censored_log10_signed_residual(float(prev_preds[k]), float(obs_l10[k]), ops[k])
                        for k in range(n)
                    ],
                    dtype=float,
                )
                final_scaler = StandardScaler()
                X_all_s = final_scaler.fit_transform(delta_X)
                final_ridge = Ridge(alpha=best_alpha, random_state=42)
                final_ridge.fit(X_all_s, res_all)

        final_mae = lvl2_mae if lvl2_active else best_prev_mae
        chosen_errs = best_lvl2_errs if lvl2_active else prev_loocv_errs
        q_local = round(float(np.clip(np.quantile(chosen_errs, 0.90), 0.12, 1.20)), 3)

        if lvl1_active and lvl2_active:
            msg = f"Activo Nivel 1 + Nivel 2 Delta-Ridge (α={best_alpha:.0f}): MAE LOOCV {base_mae:.3f} → {final_mae:.3f}"
        elif lvl1_active:
            msg = f"Activo Nivel 1 (Pesos+Sesgo): MAE LOOCV {base_mae:.3f} → {final_mae:.3f} (Nivel 2 omitido por LOOCV gate)"
        elif lvl2_active:
            msg = f"Activo Nivel 2 Delta-Ridge (α={best_alpha:.0f}): MAE LOOCV {base_mae:.3f} → {final_mae:.3f}"
        else:
            msg = f"Compuerta LOOCV mantuvo base sin calibrar (MAE={base_mae:.3f}; sin mejora significativa)"

        return EndpointCalibrationState(
            endpoint=endpoint,
            n_samples=n,
            channel_names=active_channels,
            channel_weights=[float(w) for w in w_full],
            bias_log10=float(b_full),
            level1_active=lvl1_active,
            level2_active=lvl2_active,
            ridge_alpha=best_alpha,
            delta_scaler=final_scaler,
            delta_ridge=final_ridge,
            base_loocv_mae_log10=base_mae,
            level1_loocv_mae_log10=lvl1_mae,
            level2_loocv_mae_log10=lvl2_mae,
            final_loocv_mae_log10=final_mae,
            local_conformal_q_log10=q_local,
            status_message=msg,
        )

    def fit(
        self,
        matched_pairs: Sequence[Dict[str, Any]],
        seed_snapshot: Optional[Dict[str, Any]] = None,
        round_num: int = 1,
    ) -> Dict[str, Any]:
        """Ajusta calibradores LOOCV-gated por endpoint sobre pares snapshot ↔ wet-lab acumulados."""
        if not matched_pairs:
            return {"fitted": False, "reason": "Sin pares emparejados para calibrar."}

        if seed_snapshot is None:
            for item in matched_pairs:
                if str(item["snapshot"].get("role") or "") == "SEED_CONTROL":
                    seed_snapshot = item["snapshot"]
                    break
            if seed_snapshot is None:
                seed_snapshot = matched_pairs[0]["snapshot"]

        self.seed_sequence = str(seed_snapshot.get("canonical_sequence") or self.seed_sequence or "")
        self.seed_features = _extract_seed_features_dict(seed_snapshot)

        ep_buckets: Dict[str, List[Dict[str, Any]]] = {"amp_mic": [], "acp_ic50": [], "hc50": []}
        for item in matched_pairs:
            snap = item["snapshot"]
            obs = item["obs"]
            cand_feats = _extract_seed_features_dict(snap)
            delta_vec = _build_seed_delta_vector(cand_feats, self.seed_features)
            raw_chs = snap.get("channel_predictions") or {}

            # AMP
            if obs.get("obs_gm_mic_um") is not None and obs["obs_gm_mic_um"] > 0:
                base_mic = float(snap.get("estimated_mic_um") or 15.0)
                chs_l10 = {
                    k: channel_value_to_log10_um("amp_mic", k, float(v))
                    for k, v in raw_chs.items()
                    if k in ENDPOINT_CHANNEL_KEYS["amp_mic"]
                }
                ep_buckets["amp_mic"].append(
                    {
                        "base_log10": math.log10(max(0.5, base_mic)),
                        "obs_log10": math.log10(max(0.5, float(obs["obs_gm_mic_um"]))),
                        "op": str(obs.get("obs_gm_mic_op") or "="),
                        "channels_log10": chs_l10,
                        "delta_vec": delta_vec,
                    }
                )

            # ACP paralelo
            if obs.get("obs_gm_ic50_um") is not None and obs["obs_gm_ic50_um"] > 0:
                base_ic50 = float(snap.get("estimated_ic50_um") or 15.0)
                chs_l10 = {
                    k: channel_value_to_log10_um("acp_ic50", k, float(v))
                    for k, v in raw_chs.items()
                    if k in ENDPOINT_CHANNEL_KEYS["acp_ic50"]
                }
                ep_buckets["acp_ic50"].append(
                    {
                        "base_log10": math.log10(max(0.5, base_ic50)),
                        "obs_log10": math.log10(max(0.5, float(obs["obs_gm_ic50_um"]))),
                        "op": str(obs.get("obs_gm_ic50_op") or "="),
                        "channels_log10": chs_l10,
                        "delta_vec": delta_vec,
                    }
                )

            # HC50
            if obs.get("obs_hc50_um") is not None and obs["obs_hc50_um"] > 0:
                base_hc = float(snap.get("hc50_um") or 120.0)
                chs_l10 = {
                    k: channel_value_to_log10_um("hc50", k, float(v))
                    for k, v in raw_chs.items()
                    if k in ENDPOINT_CHANNEL_KEYS["hc50"]
                }
                ep_buckets["hc50"].append(
                    {
                        "base_log10": math.log10(max(1.0, base_hc)),
                        "obs_log10": math.log10(max(1.0, float(obs["obs_hc50_um"]))),
                        "op": str(obs.get("obs_hc50_op") or "="),
                        "channels_log10": chs_l10,
                        "delta_vec": delta_vec,
                    }
                )

        self.endpoint_models = {
            ep: self._fit_endpoint(ep, rows) for ep, rows in ep_buckets.items() if len(rows) > 0
        }
        if round_num not in self.fitted_rounds:
            self.fitted_rounds.append(round_num)
        self.is_fitted = any(
            st.level1_active or st.level2_active for st in self.endpoint_models.values()
        )
        summary = self.get_summary_dict()
        summary["round_num"] = round_num
        summary["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.audit_history.append(summary)
        return summary

    def _predict_endpoint_calibrated_um(
        self,
        endpoint: str,
        base_um: float,
        channel_predictions: Dict[str, float],
        delta_vec: np.ndarray,
    ) -> Tuple[float, Optional[float], float]:
        """Devuelve `(calibrated_um, q_log10_local, delta_log10)` sin alterar si el calibrador no está activo."""
        state = self.endpoint_models.get(endpoint)
        if state is None:
            return float(base_um), None, 0.0

        base_l10 = math.log10(max(0.5, float(base_um)))
        pred_l10 = base_l10

        if state.level1_active and state.channel_names:
            vals = []
            for ch_k in state.channel_names:
                if ch_k in channel_predictions:
                    vals.append(channel_value_to_log10_um(endpoint, ch_k, float(channel_predictions[ch_k])))
                else:
                    vals.append(base_l10)
            pred_l10 = float(np.dot(np.asarray(vals, dtype=float), np.asarray(state.channel_weights, dtype=float)) + state.bias_log10)

        if state.level2_active and state.delta_scaler is not None and state.delta_ridge is not None:
            X_s = state.delta_scaler.transform(delta_vec.reshape(1, -1))
            corr = float(np.clip(state.delta_ridge.predict(X_s)[0], -0.9, 0.9))
            pred_l10 += corr

        cal_um = float(np.clip(10.0 ** pred_l10, 1.0, 500.0))
        return cal_um, state.local_conformal_q_log10, round(float(pred_l10 - base_l10), 4)

    def apply_to_record(
        self,
        record: PeptideRecord,
        targeting_mode: str = "AMP_FOCUSED",
    ) -> Dict[str, float]:
        """Aplica la calibración específica de familia sobre `record.functional` (AMP, ACP y HC50)."""
        if not self.endpoint_models:
            return {}

        f = record.functional
        snap_like = _record_to_snapshot_like(record)
        cand_feats = _extract_seed_features_dict(snap_like)
        delta_vec = _build_seed_delta_vector(cand_feats, self.seed_features)
        deltas_out: Dict[str, float] = {}

        # 1. AMP
        if "amp_mic" in self.endpoint_models:
            st_amp = self.endpoint_models["amp_mic"]
            if st_amp.level1_active or st_amp.level2_active:
                cal_mic, _, d_l10 = self._predict_endpoint_calibrated_um(
                    "amp_mic", f.estimated_mic_um, f.channel_predictions, delta_vec
                )
                f.estimated_mic_um = round(float(np.clip(cal_mic, 1.5, 256.0)), 2)
                f.amp_ensemble_prob = round(mic_um_to_prob(f.estimated_mic_um), 3)
                deltas_out["amp_mic_log10_delta"] = d_l10

        # 2. ACP paralelo
        if "acp_ic50" in self.endpoint_models:
            st_acp = self.endpoint_models["acp_ic50"]
            if st_acp.level1_active or st_acp.level2_active:
                cal_ic50, _, d_l10 = self._predict_endpoint_calibrated_um(
                    "acp_ic50", f.estimated_ic50_um, f.channel_predictions, delta_vec
                )
                f.estimated_ic50_um = round(float(np.clip(cal_ic50, 2.0, 256.0)), 2)
                f.acp_score = round(ic50_um_to_acp_score(f.estimated_ic50_um), 3)
                f.acp_ensemble_prob = round(float(np.clip(f.acp_score / 3.0, 0.01, 0.99)), 3)
                deltas_out["acp_ic50_log10_delta"] = d_l10

        # 3. HC50 + Intervalo Conformal local de la familia
        if "hc50" in self.endpoint_models:
            st_hc = self.endpoint_models["hc50"]
            if st_hc.level1_active or st_hc.level2_active:
                cal_hc, q_loc, d_l10 = self._predict_endpoint_calibrated_um(
                    "hc50", f.hc50_um, f.channel_predictions, delta_vec
                )
                f.hc50_um = round(float(np.clip(cal_hc, 5.0, 480.0)), 1)
                deltas_out["hc50_log10_delta"] = d_l10
                if q_loc is not None:
                    # Combinar conservadoramente cuantil local con banda actual
                    w_fam = min(0.85, st_hc.n_samples / (st_hc.n_samples + 6.0))
                    curr_q_log10 = (
                        math.log10(max(1.0, f.hc50_ci_high) / max(1.0, f.hc50_ci_low)) * 0.5
                        if f.hc50_ci_high > f.hc50_ci_low > 0
                        else q_loc
                    )
                    eff_q = w_fam * q_loc + (1.0 - w_fam) * curr_q_log10
                    f.hc50_ci_low = round(float(np.clip(f.hc50_um / (10.0 ** eff_q), 4.0, f.hc50_um)), 1)
                    f.hc50_ci_high = round(float(np.clip(f.hc50_um * (10.0 ** eff_q), f.hc50_um, 500.0)), 1)

        eff_pot = _select_effective_potency_um(targeting_mode, f.estimated_mic_um, f.estimated_ic50_um)
        f.selectivity_index = round(float(f.hc50_um / eff_pot), 2)
        if deltas_out:
            f.calibrated_by_family_id = self.campaign_id
            f.family_calibration_deltas = dict(deltas_out)
        return deltas_out

    def get_summary_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "seed_sequence": self.seed_sequence,
            "is_fitted": self.is_fitted,
            "fitted_rounds": list(self.fitted_rounds),
            "endpoints": {ep: st.to_dict() for ep, st in self.endpoint_models.items()},
        }

    def to_serialized_dict(self) -> Dict[str, Any]:
        """Serializa el calibrador completo a un diccionario JSON versionado sin pickle."""
        def _json_safe(val: Any) -> Any:
            if isinstance(val, dict):
                return {str(k): _json_safe(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_json_safe(v) for v in val]
            if isinstance(val, np.ndarray):
                return [_json_safe(v) for v in val.tolist()]
            if isinstance(val, (np.bool_, bool)):
                return bool(val)
            if isinstance(val, (np.integer, int)):
                return int(val)
            if isinstance(val, (np.floating, float)):
                return float(val)
            if val is None or isinstance(val, str):
                return val
            return str(val)

        return {
            "schema_version": FAMILY_CALIBRATOR_SCHEMA_VERSION,
            "artifact_type": "family_calibrator",
            "campaign_id": self.campaign_id,
            "seed_sequence": self.seed_sequence,
            "seed_features": _json_safe(self.seed_features or {}),
            "is_fitted": bool(self.is_fitted),
            "fitted_rounds": [int(r) for r in self.fitted_rounds],
            "endpoint_models": {
                str(ep): st.to_serialized_dict() for ep, st in self.endpoint_models.items()
            },
            "audit_history": _json_safe(list(self.audit_history)),
        }

    @classmethod
    def from_serialized_dict(cls, data: Dict[str, Any]) -> "FamilyCalibrator":
        """Reconstruye `FamilyCalibrator` desde un diccionario JSON verificado."""
        if not isinstance(data, dict) or data.get("artifact_type") not in (None, "family_calibrator"):
            raise ArtifactIntegrityError("Estructura JSON inválida para FamilyCalibrator")
        obj = cls(
            campaign_id=str(data.get("campaign_id") or ""),
            seed_sequence=str(data.get("seed_sequence") or ""),
        )
        obj.seed_features = dict(data.get("seed_features") or {})
        obj.is_fitted = bool(data.get("is_fitted", False))
        obj.fitted_rounds = [int(r) for r in data.get("fitted_rounds", [])]
        raw_eps = data.get("endpoint_models") or {}
        obj.endpoint_models = {
            str(ep): EndpointCalibrationState.from_serialized_dict(st_d)
            for ep, st_d in raw_eps.items()
        }
        obj.audit_history = list(data.get("audit_history") or [])
        return obj

    def save(self, path: Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".joblib":
            return save_verified_joblib(
                self,
                out_path,
                artifact_type="family_calibrator",
                schema_version=FAMILY_CALIBRATOR_SCHEMA_VERSION,
                extra_metadata={"campaign_id": self.campaign_id, "fitted_rounds": list(self.fitted_rounds)},
            )
        payload = json.dumps(self.to_serialized_dict(), indent=2, ensure_ascii=False)
        out_path.write_text(payload, encoding="utf-8")
        write_artifact_manifest(
            out_path,
            artifact_type="family_calibrator",
            schema_version=FAMILY_CALIBRATOR_SCHEMA_VERSION,
            extra_metadata={"campaign_id": self.campaign_id, "fitted_rounds": list(self.fitted_rounds)},
        )
        return out_path

    @classmethod
    def load(cls, path: Path, *, require_manifest: bool = False) -> "FamilyCalibrator":
        in_path = Path(path)
        if in_path.suffix.lower() == ".json":
            verify_artifact_manifest(
                in_path,
                expected_type="family_calibrator",
                require_manifest=require_manifest,
            )
            try:
                payload = json.loads(in_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactIntegrityError(f"JSON inválido para FamilyCalibrator en {in_path}: {exc}") from exc
            return cls.from_serialized_dict(payload)

        logger.warning(
            "Cargando calibrador legado en formato pickle (%s); vuelva a guardar como .json.",
            in_path,
        )
        return load_verified_joblib(
            in_path,
            expected_type="family_calibrator",
            expected_cls=cls,
            require_manifest=require_manifest,
        )


def _collect_campaign_matched_pairs(
    campaign_dir: Path,
    wetlab_log: WetLabAssayLog,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Reúne todos los pares snapshot ↔ wet-lab acumulados de todas las rondas de una campaña."""
    round_dirs = sorted(
        [p for p in Path(campaign_dir).glob("round_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0,
    )
    df_log = wetlab_log.load_dataframe()
    if df_log.empty or not round_dirs:
        return [], None

    # Convertir filas acumuladas de esta campaña a WetLabAssayRecord
    cid = Path(campaign_dir).name
    if "campaign_id" in df_log.columns:
        sub_df = df_log[
            (df_log["campaign_id"].fillna("") == cid)
            | (df_log["batch_id"].fillna("").str.startswith(cid))
        ]
        if sub_df.empty:
            sub_df = df_log
    else:
        sub_df = df_log

    all_recs: List[WetLabAssayRecord] = []
    for _, row in sub_df.iterrows():
        c_seq = str(row.get("canonical_sequence") or "").strip().upper()
        if not c_seq:
            continue
        all_recs.append(
            WetLabAssayRecord(
                batch_id=str(row.get("batch_id") or ""),
                name=str(row.get("name") or ""),
                raw_sequence=str(row.get("raw_sequence") or c_seq),
                canonical_sequence=c_seq,
                modification_signature=str(row.get("modification_signature") or "CANONICAL"),
                reported_mic_um=float(row["reported_mic_um"]) if pd.notna(row.get("reported_mic_um")) else None,
                reported_ic50_um=float(row["reported_ic50_um"]) if pd.notna(row.get("reported_ic50_um")) else None,
                reported_cc50_healthy_um=(
                    float(row["reported_cc50_healthy_um"]) if pd.notna(row.get("reported_cc50_healthy_um")) else None
                ),
                reported_hc50_um=float(row["reported_hc50_um"]) if pd.notna(row.get("reported_hc50_um")) else None,
                assay_type=str(row.get("assay_type") or "WIDE_SUMMARY"),
                target_name=str(row.get("target_name") or ""),
                measured_value_um=(
                    float(row["measured_value_um"]) if pd.notna(row.get("measured_value_um")) else None
                ),
                value_operator=str(row.get("value_operator") or "="),
                is_censored=bool(row.get("is_censored") or False),
                campaign_id=str(row.get("campaign_id") or cid),
                round_num=int(row.get("round_num") or 0),
                seed_id=str(row.get("seed_id") or ""),
            )
        )

    # Usar el snapshot más reciente de cada clave química como referencia pre-lab de su ronda
    by_chem_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
    seed_snap: Optional[Dict[str, Any]] = None
    for rdir in round_dirs:
        snap_file = rdir / "prediction_snapshot.json"
        if not snap_file.exists():
            continue
        snap_rows = json.loads(snap_file.read_text(encoding="utf-8"))
        for sr in snap_rows:
            if seed_snap is None and str(sr.get("role") or "") == "SEED_CONTROL":
                seed_snap = sr
        matched_r, _ = _match_snapshot_and_observations(snap_rows, all_recs)
        for item in matched_r:
            c_seq = str(item["snapshot"].get("canonical_sequence") or "")
            m_sig = str(item["snapshot"].get("modification_signature") or "CANONICAL")
            by_chem_pair[(c_seq, m_sig)] = item

    return list(by_chem_pair.values()), seed_snap


def ingest_campaign_wetlab_results(
    campaign_dir: Path,
    round_num: int,
    csv_text: str,
    vault: Optional[PeptideVaultDB] = None,
    assay_log_path: Path = DEFAULT_WETLAB_DB_PATH,
    retrain_global_suite: bool = False,
    global_model_path: Optional[Path] = None,
    engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Flujo completo de validación y retroalimentación para una ronda de campaña:
      1. Parsea el CSV experimental preservando operadores de censura (`>`, `<`, `=`).
      2. Etiqueta e ingesta en `WetLabAssayLog` y `PeptideVaultDB`.
      3. Compara contra `prediction_snapshot.json` de la ronda y genera `FamilyValidationScorecard`.
      4. Entrena/actualiza `FamilyCalibrator` sobre todo el historial acumulado de la campaña (LOOCV-gated).
      5. Persiste `validation_round_<N>.json`, `calibration_audit.json` y `family_calibrator.json` (+ `.sha256.json`).
    """
    c_dir = Path(campaign_dir)
    campaign_id = c_dir.name
    round_dir = c_dir / f"round_{int(round_num)}"
    snap_path = round_dir / "prediction_snapshot.json"
    if not snap_path.exists():
        raise FileNotFoundError(f"No se encontró snapshot pre-experimental en {snap_path}")

    snapshot_rows = json.loads(snap_path.read_text(encoding="utf-8"))
    batch_tag = f"{campaign_id}-R{int(round_num)}"
    parsed_recs, parse_warns = parse_wetlab_assay_csv(csv_text, default_batch_id=batch_tag)
    if not parsed_recs:
        raise ValueError(f"No se pudieron parsear ensayos válidos: {'; '.join(parse_warns)}")

    seed_row = next((r for r in snapshot_rows if r.get("role") == "SEED_CONTROL"), snapshot_rows[0])
    seed_id = str(seed_row.get("name") or "")
    for ar in parsed_recs:
        if not ar.campaign_id:
            ar.campaign_id = campaign_id
        if not ar.round_num:
            ar.round_num = int(round_num)
        if not ar.seed_id:
            ar.seed_id = seed_id
        if not ar.batch_id:
            ar.batch_id = batch_tag

    eff_vault = vault or PeptideVaultDB()
    ingest_summary = ingest_wetlab_results_to_vault(
        assay_records=parsed_recs,
        vault=eff_vault,
        assay_log_path=assay_log_path,
        retrain_suite=retrain_global_suite,
        model_path=global_model_path,
        engine=engine,
    )

    scorecard = evaluate_family_validation_scorecard(
        snapshot_rows=snapshot_rows,
        wetlab_records=parsed_recs,
        campaign_id=campaign_id,
        round_num=int(round_num),
    )
    scorecard.warnings.extend(parse_warns)

    val_path = round_dir / f"validation_round_{int(round_num)}.json"
    val_path.write_text(json.dumps(scorecard.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    # Calibrador de familia acumulado (Nivel 1 + Nivel 2 con LOOCV gate)
    existing_cal_path = resolve_campaign_calibrator_path(c_dir)
    cal_path = c_dir / DEFAULT_CALIBRATOR_FILENAME
    seed_seq_str = str(seed_row.get("canonical_sequence") or "")
    if existing_cal_path is not None:
        try:
            calibrator = FamilyCalibrator.load(existing_cal_path)
        except ArtifactIntegrityError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("No se pudo cargar calibrador previo %s (%s); iniciando limpio.", existing_cal_path, exc)
            calibrator = FamilyCalibrator(campaign_id=campaign_id, seed_sequence=seed_seq_str)
    else:
        calibrator = FamilyCalibrator(campaign_id=campaign_id, seed_sequence=seed_seq_str)

    log_db = WetLabAssayLog(db_path=assay_log_path)
    all_matched, hist_seed_snap = _collect_campaign_matched_pairs(c_dir, log_db)
    cal_summary = calibrator.fit(
        matched_pairs=all_matched,
        seed_snapshot=hist_seed_snap or seed_row,
        round_num=int(round_num),
    )
    calibrator.save(cal_path)

    audit_path = c_dir / "calibration_audit.json"
    audit_path.write_text(
        json.dumps(calibrator.audit_history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "campaign_id": campaign_id,
        "round_num": int(round_num),
        "ingest_summary": ingest_summary,
        "scorecard": scorecard,
        "calibration_summary": cal_summary,
        "calibrator_path": cal_path,
        "validation_path": val_path,
        "audit_path": audit_path,
    }
