"""Optimización Bayesiana Multiobjetivo (Optuna NSGA-II) de blancos biofísicos."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.al.wetlab_log import BAYESIAN_TARGET_FEATURES, BayesianTargetSuggestion
from src.database_mod3 import _safe_float

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    optuna = None
    HAS_OPTUNA = False


_FEATURE_PHYSICAL_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "hydrophobic_ratio": (0.0, 1.0),
    "mu_h": (0.0, 1.6),
    "aliphatic_index": (0.0, 220.0),
    "length": (5.0, 60.0),
    "pi": (2.0, 14.0),
    "net_charge_ph7_4": (-10.0, 25.0),
    "boman_index": (-4.0, 10.0),
    "gravy": (-4.5, 4.5),
    "charge_density": (-1.0, 1.0),
}


def _compute_physical_bounds(X_raw: np.ndarray, cols: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    bounds: Dict[str, Tuple[float, float]] = {}
    for j, c in enumerate(cols):
        lo = float(np.percentile(X_raw[:, j], 5))
        hi = float(np.percentile(X_raw[:, j], 95))
        phys_lo, phys_hi = _FEATURE_PHYSICAL_BOUNDS.get(c, (None, None))
        if phys_lo is not None:
            lo = max(phys_lo, lo)
            hi = max(phys_lo, hi)
        if phys_hi is not None:
            lo = min(phys_hi, lo)
            hi = min(phys_hi, hi)
        if hi <= lo:
            step = 0.05 if (phys_lo is not None and phys_hi is not None and (phys_hi - phys_lo) <= 2.0) else 0.5
            if phys_hi is not None and lo + step <= phys_hi:
                hi = lo + step
            elif phys_lo is not None and hi - step >= phys_lo:
                lo = hi - step
            elif phys_lo is not None and phys_hi is not None:
                lo, hi = phys_lo, phys_hi
            else:
                hi = lo + step
        bounds[c] = (float(lo), float(hi))
    return bounds


def _row_potency_target(row: pd.Series, targeting_mode: str, cat: str) -> float:
    mic = _safe_float(row.get("reported_mic_um"))
    ic50 = _safe_float(row.get("reported_ic50_um"))
    if targeting_mode == "AMP_FOCUSED":
        base_p = {"Dual AMP+ACP": 0.90, "AMP": 0.92, "ACP": 0.45, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
        return float(np.clip(1.0 - math.log1p(mic) / 4.8, 0.05, 0.99)) if mic is not None else base_p
    if targeting_mode == "ACP_FOCUSED":
        base_p = {"Dual AMP+ACP": 0.90, "ACP": 0.92, "AMP": 0.45, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
        return float(np.clip(1.0 - math.log1p(ic50) / 5.0, 0.05, 0.99)) if ic50 is not None else base_p
    base_p = {"Dual AMP+ACP": 0.94, "ACP": 0.80, "AMP": 0.72, "Hemolytic/Toxic": 0.10}.get(cat, 0.50)
    vals = []
    if mic is not None:
        vals.append(float(np.clip(1.0 - math.log1p(mic) / 4.8, 0.05, 0.99)))
    if ic50 is not None:
        vals.append(float(np.clip(1.0 - math.log1p(ic50) / 5.0, 0.05, 0.99)))
    return float(0.40 * base_p + 0.60 * float(np.mean(vals))) if vals else base_p


def _prepare_bo_surrogate_data(
    vault_df: pd.DataFrame,
    cols: Sequence[str],
    targeting_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    X_raw = vault_df[list(cols)].fillna(0.0).to_numpy(dtype=float)
    y_pot = np.zeros(len(vault_df), dtype=float)
    y_hc50 = np.full(len(vault_df), np.nan, dtype=float)
    hc50_mask = np.zeros(len(vault_df), dtype=bool)
    n_wetlab = 0
    weights: List[float] = []

    for i, (_, row) in enumerate(vault_df.iterrows()):
        is_wl = str(row.get("source_db", "")).lower().startswith("wetlab")
        n_wetlab += int(is_wl)
        weights.append(5.0 if is_wl else 1.0)
        cat = str(row.get("activity_category", "AMP"))
        y_pot[i] = _row_potency_target(row, targeting_mode, cat)
        hc50 = _safe_float(row.get("reported_hc50_um"))
        if hc50 is not None and hc50 > 0:
            y_hc50[i], hc50_mask[i] = float(np.clip(hc50, 10.0, 420.0)), True
        elif cat == "Hemolytic/Toxic":
            y_hc50[i], hc50_mask[i] = 35.0, True

    return X_raw, y_pot, y_hc50, hc50_mask, np.array(weights, dtype=float), n_wetlab


def _run_bo_search(
    eval_fn: Callable[[Dict[str, float]], Tuple[float, float, float]],
    bounds: Dict[str, Tuple[float, float]],
    cols: Sequence[str],
    n_trials: int,
    n_wetlab: int,
    random_seed: int,
) -> Tuple[List[Tuple[Dict[str, float], float, float, float]], str]:
    pareto_items: List[Tuple[Dict[str, float], float, float, float]] = []
    if HAS_OPTUNA and optuna is not None:
        study = optuna.create_study(
            directions=["maximize", "maximize", "maximize"],
            sampler=optuna.samplers.NSGAIISampler(seed=random_seed),
        )
        study.optimize(
            lambda trial: eval_fn({c: trial.suggest_float(c, bounds[c][0], bounds[c][1]) for c in cols}),
            n_trials=max(20, int(n_trials)),
            show_progress_bar=False,
        )
        for tr in study.best_trials:
            pareto_items.append((dict(tr.params), float(tr.values[0]), float(tr.values[1]), float(tr.values[2])))
        return pareto_items, f"Optuna NSGAIISampler ({len(study.trials)} ensayos, {n_wetlab} registros wet-lab)"

    rng = np.random.default_rng(random_seed)
    for _ in range(max(30, int(n_trials))):
        cand = {c: float(rng.uniform(bounds[c][0], bounds[c][1])) for c in cols}
        pot, hc, ad_s = eval_fn(cand)
        pareto_items.append((cand, pot, hc, ad_s))
    return pareto_items, f"Búsqueda Aleatoria Sustituta ({n_trials} muestras; Optuna no instalado)"


def suggest_bayesian_descriptor_targets(
    vault_df: pd.DataFrame,
    targeting_mode: str = "MIXED_DUAL",
    n_trials: int = 60,
    n_suggestions: int = 5,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Optimización Bayesiana Multiobjetivo sobre evidencia experimental acumulada en `PeptideVaultDB`."""
    cols = [c for c in BAYESIAN_TARGET_FEATURES if c in vault_df.columns]
    if vault_df.empty or len(vault_df) < 8 or len(cols) < 3:
        return {
            "suggestions": [],
            "optimizer_backend": "Sin suficientes registros experimentales (n < 8)",
            "n_experimental_rows": len(vault_df),
            "n_wetlab_rows": 0,
        }

    X_raw, y_pot, y_hc50, hc50_mask, sample_weights, n_wetlab = _prepare_bo_surrogate_data(
        vault_df, cols, targeting_mode
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    rf_pot = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=random_seed)
    rf_pot.fit(X_scaled, y_pot, sample_weight=sample_weights)

    rf_hc: Optional[RandomForestRegressor] = None
    if int(np.sum(hc50_mask)) >= 6:
        rf_hc = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=random_seed)
        rf_hc.fit(X_scaled[hc50_mask], np.log1p(y_hc50[hc50_mask]), sample_weight=sample_weights[hc50_mask])

    nn_ad = NearestNeighbors(n_neighbors=min(5, len(X_scaled)), metric="euclidean").fit(X_scaled)
    self_d, _ = nn_ad.kneighbors(X_scaled, n_neighbors=min(4, len(X_scaled)))
    ref_d = float(np.percentile(self_d[:, -1], 80)) if self_d.shape[1] > 1 else 2.0

    bounds = _compute_physical_bounds(X_raw, cols)

    def _eval_vec(vec_dict: Dict[str, float]) -> Tuple[float, float, float]:
        x_s = scaler.transform(np.array([[vec_dict[c] for c in cols]], dtype=float))
        pot = float(np.clip(rf_pot.predict(x_s)[0], 0.0, 1.0))
        if rf_hc is not None:
            hc = float(np.clip(math.expm1(float(rf_hc.predict(x_s)[0])), 10.0, 420.0))
        else:
            hr_v, bom_v = float(vec_dict.get("hydrophobic_ratio", 0.44)), float(vec_dict.get("boman_index", 0.2))
            hc = float(np.clip(240.0 - 420.0 * max(-0.08, hr_v - 0.40) + min(40.0, bom_v * 35.0), 15.0, 350.0))
        dists, _ = nn_ad.kneighbors(x_s, n_neighbors=min(3, len(X_scaled)))
        return pot, hc, float(np.clip(1.0 - float(np.mean(dists)) / max(1.0, 2.0 * ref_d), 0.0, 1.0))

    pareto_items, backend_label = _run_bo_search(_eval_vec, bounds, cols, n_trials, n_wetlab, random_seed)
    pareto_items.sort(key=lambda item: -(0.45 * item[1] + 0.35 * min(1.0, item[2] / 250.0) + 0.20 * item[3]))

    suggestions: List[BayesianTargetSuggestion] = []
    chosen_scaled: List[np.ndarray] = []
    for params, pot, hc, ad_s in pareto_items:
        x_s = scaler.transform(np.array([[params[c] for c in cols]], dtype=float))[0]
        if any(float(np.linalg.norm(x_s - prev)) < 0.45 for prev in chosen_scaled):
            continue
        chosen_scaled.append(x_s)
        rounded = {c: round(float(params[c]), 3) for c in cols}
        suggestions.append(
            BayesianTargetSuggestion(
                suggestion_id=f"BO-{len(suggestions) + 1:02d}",
                predicted_potency=round(pot, 3),
                predicted_hc50_um=round(hc, 1),
                ad_support_score=round(ad_s, 3),
                target_descriptors=rounded,
                rationale=(
                    f"Óptimo Pareto Bayesiano [{targeting_mode}]: Potencia={pot:.2f}, "
                    f"HC50~{hc:.0f} µM, Soporte AD={ad_s:.2f} | "
                    f"Carga={rounded.get('net_charge_ph7_4', 0.0):+.2f}, μH={rounded.get('mu_h', 0.0):.2f}, "
                    f"HR={rounded.get('hydrophobic_ratio', 0.0):.2f}."
                ),
            )
        )
        if len(suggestions) >= n_suggestions:
            break

    return {
        "suggestions": suggestions,
        "optimizer_backend": backend_label,
        "n_experimental_rows": len(vault_df),
        "n_wetlab_rows": n_wetlab,
    }
