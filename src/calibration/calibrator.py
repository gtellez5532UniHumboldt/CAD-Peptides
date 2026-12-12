"""Calibrador específico de familia en 2 niveles con compuerta LOOCV y persistencia JSON verificada."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.active_learning import (
    DEFAULT_WETLAB_DB_PATH,
    WetLabAssayLog,
    WetLabAssayRecord,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
)
from src.calibration.metrics import (
    DEFAULT_CALIBRATOR_FILENAME,
    ENDPOINT_CHANNEL_KEYS,
    FAMILY_CALIBRATOR_SCHEMA_VERSION,
    censored_log10_abs_error,
    censored_log10_signed_residual,
    channel_value_to_log10_um,
    ic50_um_to_acp_score,
    mic_um_to_prob,
    resolve_campaign_calibrator_path,
)
from src.calibration.scorecard import (
    _build_seed_delta_vector,
    _extract_seed_features_dict,
    _match_snapshot_and_observations,
    _record_to_snapshot_like,
    evaluate_family_validation_scorecard,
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


@dataclass
class EndpointCalibrationState:
    """Estado calibrado y auditado por LOOCV para un endpoint (`amp_mic`, `acp_ic50`, `hc50`)."""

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
                    [int(x) for x in n_seen.tolist()] if isinstance(n_seen, np.ndarray) else int(n_seen)
                ),
            }

        ridge_dict: Optional[Dict[str, Any]] = None
        if self.delta_ridge is not None and hasattr(self.delta_ridge, "coef_"):
            intercept_val = self.delta_ridge.intercept_
            intercept_out: Any = (
                [float(x) for x in intercept_val.tolist()]
                if isinstance(intercept_val, np.ndarray)
                else float(intercept_val)
            )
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
            reg.intercept_ = np.asarray(inter_raw, dtype=float) if isinstance(inter_raw, list) else float(inter_raw)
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


class FamilyCalibrator:
    """Calibrador específico para una familia peptídica en 2 niveles protegidos por LOOCV."""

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
            w, bias = params[:n_ch], float(params[-1])
            preds = ch_mat_log10 @ w + bias
            err_sum = sum(
                abs(censored_log10_signed_residual(float(preds[i]), float(y_obs_log10[i]), ops[i]))
                for i in range(n_samples)
            )
            return (err_sum / n_samples) + 0.12 * float(np.sum((w - w0) ** 2)) + 0.02 * (bias ** 2)

        x0 = np.concatenate([w0, [0.0]])
        bounds = [(0.0, 1.0)] * n_ch + [(-1.2, 1.2)]
        cons = ({"type": "eq", "fun": lambda p: float(np.sum(p[:n_ch]) - 1.0)},)
        try:
            res = minimize(_loss, x0=x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
            if res.success and np.all(np.isfinite(res.x)):
                w_fit = np.maximum(0.0, res.x[:n_ch])
                s_w = float(np.sum(w_fit))
                return (w_fit / s_w if s_w > 1e-8 else w0), float(res.x[-1])
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            logger.debug("SLSQP fallback a sesgo simple en Nivel 1: %s", exc)
        raw_res = [
            censored_log10_signed_residual(float(np.mean(ch_mat_log10[i])), float(y_obs_log10[i]), ops[i])
            for i in range(n_samples)
        ]
        return w0, float(np.clip(np.median(raw_res), -1.0, 1.0))

    def _run_level1_loocv(
        self,
        ch_mat: np.ndarray,
        base_l10: np.ndarray,
        obs_l10: np.ndarray,
        ops: Sequence[str],
        base_errs: List[float],
        base_mae: float,
    ) -> Tuple[bool, float, np.ndarray, float, np.ndarray, List[float], float, np.ndarray]:
        n, n_ch = ch_mat.shape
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
            return True, lvl1_mae, w_full, b_full, ch_mat @ w_full + b_full, lvl1_loocv_errs, lvl1_mae, lvl1_loocv_preds
        return (
            False,
            lvl1_mae,
            np.full(n_ch, 1.0 / n_ch, dtype=float),
            0.0,
            base_l10,
            base_errs,
            base_mae,
            base_l10,
        )

    def _run_level2_loocv(
        self,
        delta_X: np.ndarray,
        base_for_res: np.ndarray,
        prev_preds: np.ndarray,
        obs_l10: np.ndarray,
        ops: Sequence[str],
        best_prev_mae: float,
        prev_loocv_errs: List[float],
    ) -> Tuple[bool, Optional[float], float, Optional[StandardScaler], Optional[Ridge], List[float]]:
        n = len(obs_l10)
        if n < 6 or float(np.std(delta_X)) <= 1e-8:
            return False, None, 10.0, None, None, prev_loocv_errs

        best_cand_mae, best_alpha, best_cand_errs = float("inf"), 10.0, list(prev_loocv_errs)
        for alpha_val in (2.0, 10.0, 30.0, 100.0):
            fold_errs: List[float] = []
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                res_train = np.array(
                    [censored_log10_signed_residual(float(base_for_res[k]), float(obs_l10[k]), ops[k]) for k in range(n) if k != i],
                    dtype=float,
                )
                sc = StandardScaler()
                X_tr_s, X_te_s = sc.fit_transform(delta_X[mask]), sc.transform(delta_X[i : i + 1])
                reg = Ridge(alpha=float(alpha_val), random_state=42).fit(X_tr_s, res_train)
                pred_corr = float(base_for_res[i]) + float(np.clip(reg.predict(X_te_s)[0], -0.9, 0.9))
                fold_errs.append(censored_log10_abs_error(10.0 ** pred_corr, 10.0 ** obs_l10[i], ops[i]))
            mae_a = float(np.mean(fold_errs))
            if mae_a < best_cand_mae:
                best_cand_mae, best_alpha, best_cand_errs = mae_a, float(alpha_val), fold_errs

        lvl2_mae = round(best_cand_mae, 4)
        if lvl2_mae >= (best_prev_mae - 0.015):
            return False, lvl2_mae, best_alpha, None, None, prev_loocv_errs

        res_all = np.array(
            [censored_log10_signed_residual(float(prev_preds[k]), float(obs_l10[k]), ops[k]) for k in range(n)],
            dtype=float,
        )
        final_scaler = StandardScaler()
        final_ridge = Ridge(alpha=best_alpha, random_state=42).fit(final_scaler.fit_transform(delta_X), res_all)
        return True, lvl2_mae, best_alpha, final_scaler, final_ridge, best_cand_errs

    def _fit_endpoint(self, endpoint: str, records_ep: Sequence[Dict[str, Any]]) -> EndpointCalibrationState:
        n = len(records_ep)
        if n == 0:
            return EndpointCalibrationState(endpoint=endpoint, n_samples=0, status_message="Sin observaciones")

        base_l10 = np.array([float(r["base_log10"]) for r in records_ep], dtype=float)
        obs_l10 = np.array([float(r["obs_log10"]) for r in records_ep], dtype=float)
        ops = [str(r["op"]) for r in records_ep]
        delta_X = np.vstack([r["delta_vec"] for r in records_ep]).astype(float)
        base_errs = [censored_log10_abs_error(10.0 ** base_l10[i], 10.0 ** obs_l10[i], ops[i]) for i in range(n)]
        base_mae = round(float(np.mean(base_errs)), 4)

        active_channels = [
            ch_k for ch_k in ENDPOINT_CHANNEL_KEYS[endpoint]
            if sum(1 for r in records_ep if ch_k in r["channels_log10"]) >= max(1, n // 2)
        ] or ["__base__"]

        ch_mat = np.array(
            [[float(rec["channels_log10"].get(ch_k, base_l10[i])) for ch_k in active_channels] for i, rec in enumerate(records_ep)],
            dtype=float,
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

        lvl1_active, lvl1_mae, w_full, b_full, prev_preds, prev_errs, best_prev_mae, base_for_res = (
            self._run_level1_loocv(ch_mat, base_l10, obs_l10, ops, base_errs, base_mae)
        )
        lvl2_active, lvl2_mae, best_alpha, final_scaler, final_ridge, best_lvl2_errs = (
            self._run_level2_loocv(delta_X, base_for_res, prev_preds, obs_l10, ops, best_prev_mae, prev_errs)
        )

        final_mae = lvl2_mae if (lvl2_active and lvl2_mae is not None) else best_prev_mae
        chosen_errs = best_lvl2_errs if lvl2_active else prev_errs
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
        """Ajusta calibradores LOOCV-gated por endpoint sobre pares snapshot ↔ wet-lab."""
        if not matched_pairs:
            return {"fitted": False, "reason": "Sin pares emparejados para calibrar."}

        if seed_snapshot is None:
            seed_snapshot = next(
                (item["snapshot"] for item in matched_pairs if str(item["snapshot"].get("role") or "") == "SEED_CONTROL"),
                matched_pairs[0]["snapshot"],
            )

        self.seed_sequence = str(seed_snapshot.get("canonical_sequence") or self.seed_sequence or "")
        self.seed_features = _extract_seed_features_dict(seed_snapshot)

        ep_buckets: Dict[str, List[Dict[str, Any]]] = {"amp_mic": [], "acp_ic50": [], "hc50": []}
        ep_specs = (
            ("amp_mic", "obs_gm_mic_um", "obs_gm_mic_op", "estimated_mic_um", 15.0, 0.5),
            ("acp_ic50", "obs_gm_ic50_um", "obs_gm_ic50_op", "estimated_ic50_um", 15.0, 0.5),
            ("hc50", "obs_hc50_um", "obs_hc50_op", "hc50_um", 120.0, 1.0),
        )
        for item in matched_pairs:
            snap, obs = item["snapshot"], item["obs"]
            delta_vec = _build_seed_delta_vector(_extract_seed_features_dict(snap), self.seed_features)
            raw_chs = snap.get("channel_predictions") or {}
            for ep_key, obs_f, op_f, snap_f, def_val, floor_v in ep_specs:
                if obs.get(obs_f) is not None and obs[obs_f] > 0:
                    chs_l10 = {
                        k: channel_value_to_log10_um(ep_key, k, float(v))
                        for k, v in raw_chs.items()
                        if k in ENDPOINT_CHANNEL_KEYS[ep_key]
                    }
                    ep_buckets[ep_key].append(
                        {
                            "base_log10": math.log10(max(floor_v, float(snap.get(snap_f) or def_val))),
                            "obs_log10": math.log10(max(floor_v, float(obs[obs_f]))),
                            "op": str(obs.get(op_f) or "="),
                            "channels_log10": chs_l10,
                            "delta_vec": delta_vec,
                        }
                    )

        self.endpoint_models = {ep: self._fit_endpoint(ep, rows) for ep, rows in ep_buckets.items() if rows}
        if round_num not in self.fitted_rounds:
            self.fitted_rounds.append(round_num)
        self.is_fitted = any(st.level1_active or st.level2_active for st in self.endpoint_models.values())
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
        state = self.endpoint_models.get(endpoint)
        if state is None:
            return float(base_um), None, 0.0

        base_l10 = math.log10(max(0.5, float(base_um)))
        pred_l10 = base_l10
        if state.level1_active and state.channel_names:
            vals = [
                channel_value_to_log10_um(endpoint, ch_k, float(channel_predictions[ch_k]))
                if ch_k in channel_predictions
                else base_l10
                for ch_k in state.channel_names
            ]
            pred_l10 = float(
                np.dot(np.asarray(vals, dtype=float), np.asarray(state.channel_weights, dtype=float)) + state.bias_log10
            )
        if state.level2_active and state.delta_scaler is not None and state.delta_ridge is not None:
            X_s = state.delta_scaler.transform(delta_vec.reshape(1, -1))
            pred_l10 += float(np.clip(state.delta_ridge.predict(X_s)[0], -0.9, 0.9))

        cal_um = float(np.clip(10.0 ** pred_l10, 1.0, 500.0))
        return cal_um, state.local_conformal_q_log10, round(float(pred_l10 - base_l10), 4)

    def apply_to_record(self, record: PeptideRecord, targeting_mode: str = "AMP_FOCUSED") -> Dict[str, float]:
        """Aplica la calibración específica de familia sobre `record.functional` (AMP, ACP y HC50)."""
        if not self.endpoint_models:
            return {}

        f = record.functional
        delta_vec = _build_seed_delta_vector(_extract_seed_features_dict(_record_to_snapshot_like(record)), self.seed_features)
        deltas_out: Dict[str, float] = {}

        if "amp_mic" in self.endpoint_models and (
            self.endpoint_models["amp_mic"].level1_active or self.endpoint_models["amp_mic"].level2_active
        ):
            cal_mic, _, d_l10 = self._predict_endpoint_calibrated_um("amp_mic", f.estimated_mic_um, f.channel_predictions, delta_vec)
            f.estimated_mic_um = round(float(np.clip(cal_mic, 1.5, 256.0)), 2)
            f.amp_ensemble_prob = round(mic_um_to_prob(f.estimated_mic_um), 3)
            deltas_out["amp_mic_log10_delta"] = d_l10

        if "acp_ic50" in self.endpoint_models and (
            self.endpoint_models["acp_ic50"].level1_active or self.endpoint_models["acp_ic50"].level2_active
        ):
            cal_ic50, _, d_l10 = self._predict_endpoint_calibrated_um("acp_ic50", f.estimated_ic50_um, f.channel_predictions, delta_vec)
            f.estimated_ic50_um = round(float(np.clip(cal_ic50, 2.0, 256.0)), 2)
            f.acp_score = round(ic50_um_to_acp_score(f.estimated_ic50_um), 3)
            f.acp_ensemble_prob = round(float(np.clip(f.acp_score / 3.0, 0.01, 0.99)), 3)
            deltas_out["acp_ic50_log10_delta"] = d_l10

        if "hc50" in self.endpoint_models and (
            self.endpoint_models["hc50"].level1_active or self.endpoint_models["hc50"].level2_active
        ):
            st_hc = self.endpoint_models["hc50"]
            cal_hc, q_loc, d_l10 = self._predict_endpoint_calibrated_um("hc50", f.hc50_um, f.channel_predictions, delta_vec)
            f.hc50_um = round(float(np.clip(cal_hc, 5.0, 480.0)), 1)
            deltas_out["hc50_log10_delta"] = d_l10
            if q_loc is not None:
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
        return {
            "schema_version": FAMILY_CALIBRATOR_SCHEMA_VERSION,
            "artifact_type": "family_calibrator",
            "campaign_id": self.campaign_id,
            "seed_sequence": self.seed_sequence,
            "seed_features": _json_safe(self.seed_features or {}),
            "is_fitted": bool(self.is_fitted),
            "fitted_rounds": [int(r) for r in self.fitted_rounds],
            "endpoint_models": {str(ep): st.to_serialized_dict() for ep, st in self.endpoint_models.items()},
            "audit_history": _json_safe(list(self.audit_history)),
        }

    @classmethod
    def from_serialized_dict(cls, data: Dict[str, Any]) -> "FamilyCalibrator":
        """Reconstruye `FamilyCalibrator` desde un diccionario JSON verificado."""
        if not isinstance(data, dict) or data.get("artifact_type") not in (None, "family_calibrator"):
            raise ArtifactIntegrityError("Estructura JSON inválida para FamilyCalibrator")
        obj = cls(campaign_id=str(data.get("campaign_id") or ""), seed_sequence=str(data.get("seed_sequence") or ""))
        obj.seed_features = dict(data.get("seed_features") or {})
        obj.is_fitted = bool(data.get("is_fitted", False))
        obj.fitted_rounds = [int(r) for r in data.get("fitted_rounds", [])]
        obj.endpoint_models = {
            str(ep): EndpointCalibrationState.from_serialized_dict(st_d)
            for ep, st_d in (data.get("endpoint_models") or {}).items()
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
        out_path.write_text(json.dumps(self.to_serialized_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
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
            verify_artifact_manifest(in_path, expected_type="family_calibrator", require_manifest=require_manifest)
            try:
                payload = json.loads(in_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactIntegrityError(f"JSON inválido para FamilyCalibrator en {in_path}: {exc}") from exc
            return cls.from_serialized_dict(payload)

        logger.warning("Cargando calibrador legado en formato pickle (%s); vuelva a guardar como .json.", in_path)
        return load_verified_joblib(
            in_path, expected_type="family_calibrator", expected_cls=cls, require_manifest=require_manifest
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

    cid = Path(campaign_dir).name
    if "campaign_id" in df_log.columns:
        camp_col = df_log["campaign_id"].fillna("").astype(str).str.strip()
        if "batch_id" in df_log.columns:
            batch_col = df_log["batch_id"].fillna("").astype(str).str.strip()
            batch_exact = (batch_col == cid) | batch_col.str.startswith(f"{cid}_")
            mask = (camp_col == cid) | ((camp_col == "") & batch_exact)
        else:
            mask = camp_col == cid
        sub_df = df_log[mask]
    elif "batch_id" in df_log.columns:
        batch_col = df_log["batch_id"].fillna("").astype(str).str.strip()
        sub_df = df_log[(batch_col == cid) | batch_col.str.startswith(f"{cid}_")]
    else:
        return [], None
    if sub_df.empty:
        return [], None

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
                reported_mic_um=row.get("reported_mic_um"),
                reported_ic50_um=row.get("reported_ic50_um"),
                reported_cc50_healthy_um=row.get("reported_cc50_healthy_um"),
                reported_hc50_um=row.get("reported_hc50_um"),
                assay_type=str(row.get("assay_type") or "WIDE_SUMMARY"),
                target_name=str(row.get("target_name") or ""),
                value_operator=str(row.get("value_operator") or "="),
                is_censored=bool(row.get("is_censored") or False),
                campaign_id=str(row.get("campaign_id") or cid),
                round_num=int(row.get("round_num") or 0),
                seed_id=str(row.get("seed_id") or ""),
            )
        )

    seed_snap: Optional[Dict[str, Any]] = None
    by_chem_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r_dir in round_dirs:
        snap_file = r_dir / "prediction_snapshot.json"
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
    """Flujo completo de validación y retroalimentación para una ronda de campaña."""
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
        ar.campaign_id = ar.campaign_id or campaign_id
        ar.round_num = ar.round_num or int(round_num)
        ar.seed_id = ar.seed_id or seed_id
        ar.batch_id = ar.batch_id or batch_tag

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
        snapshot_rows=snapshot_rows, wetlab_records=parsed_recs, campaign_id=campaign_id, round_num=int(round_num)
    )
    scorecard.warnings.extend(parse_warns)
    val_path = round_dir / f"validation_round_{int(round_num)}.json"
    val_path.write_text(json.dumps(scorecard.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    existing_cal_path = resolve_campaign_calibrator_path(c_dir)
    cal_path = c_dir / DEFAULT_CALIBRATOR_FILENAME
    seed_seq_str = str(seed_row.get("canonical_sequence") or "")
    if existing_cal_path is not None:
        try:
            calibrator = FamilyCalibrator.load(existing_cal_path, require_manifest=True)
        except ArtifactIntegrityError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("No se pudo cargar calibrador previo %s (%s); iniciando limpio.", existing_cal_path, exc)
            calibrator = FamilyCalibrator(campaign_id=campaign_id, seed_sequence=seed_seq_str)
    else:
        calibrator = FamilyCalibrator(campaign_id=campaign_id, seed_sequence=seed_seq_str)

    all_matched, hist_seed_snap = _collect_campaign_matched_pairs(c_dir, WetLabAssayLog(db_path=assay_log_path))
    cal_summary = calibrator.fit(matched_pairs=all_matched, seed_snapshot=hist_seed_snap or seed_row, round_num=int(round_num))
    calibrator.save(cal_path)

    audit_path = c_dir / "calibration_audit.json"
    audit_path.write_text(json.dumps(calibrator.audit_history, indent=2, ensure_ascii=False), encoding="utf-8")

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
