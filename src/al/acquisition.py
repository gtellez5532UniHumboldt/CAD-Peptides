"""Adquisición multiobjetivo con diversidad MaxMin y gráfico Pareto de Active Learning."""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

from src.al.wetlab_log import AL_STRATEGIES, ActiveLearningCandidate
from src.models import PeptideRecord

logger = logging.getLogger(__name__)


def _score_single_al_candidate(
    r: PeptideRecord,
    targeting_mode: str,
    w_exp: float,
    w_unc: float,
    ood_w: float,
) -> ActiveLearningCandidate:
    f = r.functional
    has_conformal = bool(f.plm_model_id) and (f.acp_ci_high > f.acp_ci_low or f.hc50_ci_high > f.hc50_ci_low)
    base_d = float(0.65 * f.desirability_score + 0.35 * f.conservative_desirability) if (has_conformal and f.conservative_desirability > 0) else float(f.desirability_score)

    dev = r.developability
    dev_mult = 1.0
    if not dev.developability_pass:
        dev_mult *= 0.84
    if dev.max_aggregation_window > 1.0:
        dev_mult *= 0.88
    if dev.solubility_score < 0.30:
        dev_mult *= 0.90
    if dev.spps_difficulty_score > 60.0:
        dev_mult *= 0.88

    struct_mult = 1.0
    has_real_3d = r.helical.structure_3d_is_fallback is False
    if has_real_3d:
        if r.helical.mean_plddt_3d is not None and r.helical.mean_plddt_3d < 65.0:
            struct_mult *= 0.82
        if r.helical.helix_content_3d_pct is not None and r.helical.helix_content_3d_pct < 35.0:
            struct_mult *= 0.85

    exploit = float(np.clip(base_d * dev_mult * struct_mult + (0.08 if f.passes_exclusion_filters else -0.05), 0.0, 1.0))

    disagree_term = 0.25 * min(1.0, float(f.epistemic_disagreement) * 2.5)
    if has_conformal:
        w_acp = max(0.0, (f.acp_ci_high - f.acp_ci_low) / 3.0)
        w_amp = max(0.0, f.amp_ci_high - f.amp_ci_low)
        w_hc = max(0.0, (f.hc50_ci_high - f.hc50_ci_low) / 250.0)
        if targeting_mode == "AMP_FOCUSED":
            base_u = 0.50 * w_amp + 0.35 * w_hc + 0.15 * w_acp
        elif targeting_mode == "ACP_FOCUSED":
            base_u = 0.50 * w_acp + 0.35 * w_hc + 0.15 * w_amp
        else:
            base_u = 0.35 * w_acp + 0.35 * w_amp + 0.30 * w_hc
        uncert = float(np.clip(0.80 * base_u + disagree_term, 0.0, 1.0))
    else:
        acp_spread = float(np.std([f.anticp2_prob, f.mlacp2_prob, f.xdeep_acpep_prob, f.acp_bc_prob, f.ennaact_prob]))
        amp_spread = float(np.std([f.amp_probability, f.macrel_amp_prob, f.ampeppy_prob, f.campr4_prob, f.dbaasp_pga_prob]))
        uncert = float(np.clip(2.2 * (acp_spread + amp_spread) + disagree_term, 0.05, 0.95))

    ad_stat = str(f.ad_status or "Not Evaluated")
    ad_mult = {"In-Domain": 1.00, "Borderline": 0.96, "Out-of-Domain": ood_w}.get(ad_stat, 0.90)
    acq = float(np.clip((w_exp * exploit + w_unc * uncert) * ad_mult, 0.0, 1.0))

    reasons = [
        f"Explotación={exploit:.2f}",
        f"Incertidumbre={uncert:.2f}",
        f"AD={ad_stat}",
        "Dev=OK" if dev.developability_pass else "Dev=Alerta",
        f"3D=pLDDT {r.helical.mean_plddt_3d:.0f}" if (has_real_3d and r.helical.mean_plddt_3d is not None) else "3D=Pendiente",
    ]
    if not has_conformal:
        reasons.append("Sin Conformal (usar Módulo 2 PLM para mayor precisión)")

    return ActiveLearningCandidate(
        record_id=r.id,
        name=r.name,
        sequence=r.canonical_sequence,
        generation=r.generation,
        exploit_score=round(exploit, 4),
        uncertainty_score=round(uncert, 4),
        ad_status=ad_stat,
        ad_distance=round(float(f.ad_distance), 4),
        acquisition_score=round(acq, 4),
        rationale=" | ".join(reasons),
    )


def _compute_diversity_distance_matrix(valid: Sequence[PeptideRecord], engine: Optional[Any]) -> np.ndarray:
    feat_mat = None
    if engine is not None:
        try:
            feat_mat, _ = engine.embed_sequences([r.canonical_sequence for r in valid])
        except Exception as exc:
            logger.debug("Fallback to M1 descriptors for MaxMin diversity: %s", exc)
            feat_mat = None

    if feat_mat is None:
        raw_feats = np.array(
            [
                [
                    r.descriptors.net_charge_ph7_4,
                    r.helical.mu_h,
                    r.descriptors.hydrophobic_ratio,
                    r.descriptors.aliphatic_index,
                    r.descriptors.boman_index,
                    r.descriptors.length,
                ]
                for r in valid
            ],
            dtype=float,
        )
        feat_mat = StandardScaler().fit_transform(raw_feats) if len(valid) >= 2 else raw_feats

    dist_mat = np.linalg.norm(feat_mat[:, None, :] - feat_mat[None, :, :], axis=-1)
    max_d = float(np.max(dist_mat)) if float(np.max(dist_mat)) > 1e-6 else 1.0
    return dist_mat / max_d


def rank_candidates_active_learning(
    records: Sequence[PeptideRecord],
    batch_size: int = 5,
    strategy: str = "balanced",
    targeting_mode: str = "MIXED_DUAL",
    engine: Optional[Any] = None,
) -> List[ActiveLearningCandidate]:
    """Prioriza candidatos del pool activo para síntesis experimental *wet-lab*."""
    valid = [r for r in records if r.canonical_sequence]
    if not valid:
        return []

    cfg = AL_STRATEGIES.get(strategy, AL_STRATEGIES["balanced"])
    scored = [
        _score_single_al_candidate(r, targeting_mode, float(cfg["w_exploit"]), float(cfg["w_uncert"]), float(cfg["ood_weight"]))
        for r in valid
    ]
    dist_norm = _compute_diversity_distance_matrix(valid, engine)

    n = len(valid)
    k_select = min(max(1, int(batch_size)), n)
    remaining = set(range(n))
    selected_idxs: List[int] = []

    for rank_pos in range(1, k_select + 1):
        best_i, best_val, best_div = -1, -1.0, 1.0
        for i in remaining:
            div_gain = 1.0 if not selected_idxs else float(min(dist_norm[i, j] for j in selected_idxs))
            combined = scored[i].acquisition_score * (0.65 + 0.35 * div_gain)
            if combined > best_val:
                best_val, best_i, best_div = combined, i, div_gain
        if best_i >= 0:
            remaining.remove(best_i)
            selected_idxs.append(best_i)
            scored[best_i].selected_for_batch = True
            scored[best_i].batch_rank = rank_pos
            scored[best_i].diversity_gain = round(float(best_div), 3)

    scored.sort(
        key=lambda c: (0 if c.selected_for_batch else 1, c.batch_rank if c.batch_rank is not None else 9999, -c.acquisition_score)
    )
    return scored


def plot_active_learning_pareto(candidates: Sequence[ActiveLearningCandidate]) -> go.Figure:
    """Visualiza Explotación (LCB) vs. Incertidumbre Epistémica destacando el lote seleccionado."""
    fig = go.Figure()
    if not candidates:
        return fig

    ad_colors = {
        "In-Domain": "#10B981",
        "Borderline": "#F59E0B",
        "Out-of-Domain": "#EF4444",
        "Not Evaluated": "#94A3B8",
        "Not_Evaluated": "#94A3B8",
    }
    non_sel = [c for c in candidates if not c.selected_for_batch]
    sel = [c for c in candidates if c.selected_for_batch]

    if non_sel:
        fig.add_trace(
            go.Scatter(
                x=[c.exploit_score for c in non_sel],
                y=[c.uncertainty_score for c in non_sel],
                mode="markers",
                name="Pool Restante",
                marker=dict(
                    size=10,
                    color=[ad_colors.get(c.ad_status, "#94A3B8") for c in non_sel],
                    opacity=0.68,
                    line=dict(color="#0F172A", width=1),
                ),
                text=[c.name for c in non_sel],
                customdata=[[c.ad_status, c.acquisition_score] for c in non_sel],
                hovertemplate=(
                    "<b>%{text}</b><br>Explotación: %{x:.3f}<br>Incertidumbre: %{y:.3f}<br>"
                    "AD: %{customdata[0]} | Adquisición: %{customdata[1]:.3f}<extra></extra>"
                ),
            )
        )

    if sel:
        fig.add_trace(
            go.Scatter(
                x=[c.exploit_score for c in sel],
                y=[c.uncertainty_score for c in sel],
                mode="markers+text",
                name=f"🧪 Lote Seleccionado Wet-Lab ({len(sel)})",
                text=[f"#{c.batch_rank} {c.name}" for c in sel],
                textposition="top center",
                textfont=dict(size=11, color="#38BDF8"),
                marker=dict(
                    symbol="star",
                    size=18,
                    color=[ad_colors.get(c.ad_status, "#38BDF8") for c in sel],
                    line=dict(color="#FFFFFF", width=2.0),
                ),
                customdata=[[c.ad_status, c.acquisition_score, c.diversity_gain] for c in sel],
                hovertemplate=(
                    "<b>🧪 %{text}</b><br>Explotación: %{x:.3f}<br>Incertidumbre: %{y:.3f}<br>"
                    "AD: %{customdata[0]} | Adquisición: %{customdata[1]:.3f} | Diversidad: %{customdata[2]:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text="Active Learning DBTL: Explotación Conservadora (LCB) vs. Incertidumbre Epistémica (Conformal)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis=dict(title="Explotación Conservadora (Deseabilidad LCB)", range=[-0.02, 1.05]),
        yaxis=dict(title="Incertidumbre Epistémica (Ancho Conformal 90%)", range=[-0.02, 1.05]),
        template="plotly_dark",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig
