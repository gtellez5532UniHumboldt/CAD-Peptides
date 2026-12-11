"""Visualizaciones interactivas en Plotly del Módulo 2."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.functional.connectors import PYAMPA_STRAINS, XDEEP_ACPEP_TISSUES
from src.models import FilterConfig, PeptideRecord

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None  # type: ignore
    HAS_PLOTLY = False


def plot_viability_quadrants(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """Gráfico interactivo de los cuadrantes de viabilidad terapéutica (HC50 vs. Potencia activa)."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar los cuadrantes de viabilidad.")

    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    fig = go.Figure()
    if not records:
        fig.update_layout(title="Sin péptidos para evaluar viabilidad")
        return fig

    df = pd.DataFrame([r.to_flat_dict() for r in records])
    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()

    if mode == "AMP_FOCUSED":
        use_ens = (df["amp_ensemble_prob"].astype(float) > 0).any()
        x_col = "amp_ensemble_prob" if use_ens else "amp_probability"
        x_cut = float(getattr(cfg, "min_amp_prob", 0.75))
        x_min = max(0.0, min(float(df[x_col].min()) - 0.05, x_cut - 0.12))
        x_max = min(1.05, max(1.02, float(df[x_col].max()) + 0.05))
        x_title = "Probabilidad Consenso Antimicrobiana (AMP, Escala 0 a 1)"
        cut_label = f"Corte AMP > {x_cut:.2f}"
        plot_title = "Mapa de Viabilidad Terapéutica: Seguridad (HC50) vs. Potencia Antimicrobiana (AMP)"
        x_hover_line = "Consenso AMP: %{x:.2f}<br>"
    else:
        x_col = "acp_score"
        x_cut = float(cfg.min_acp_score)
        x_min = max(0.0, min(float(df["acp_score"].min()) - 0.15, x_cut - 0.30))
        x_max = max(3.05, float(df["acp_score"].max()) + 0.15)
        x_title = "Puntaje Integral Anticancerígeno (Escala 0 a 3)"
        cut_label = f"Corte ACP > {x_cut:.2f}"
        plot_title = "Mapa de Viabilidad Terapéutica: Seguridad Eritrocitaria (HC50) vs. Potencia Anticancerígena (Score ACP)"
        x_hover_line = "Score ACP: %{x:.2f} / 3.0<br>"

    y_max = max(350.0, float(df["hc50_um"].max()) * 1.15)
    fig.add_shape(
        type="rect",
        x0=x_cut,
        x1=x_max,
        y0=cfg.min_hc50_um,
        y1=y_max,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="rgba(16, 185, 129, 0.65)", width=2, dash="dash"),
        layer="below",
    )
    fig.add_vline(
        x=x_cut, line_width=2, line_dash="dash", line_color="#DC2626", annotation_text=cut_label, annotation_position="bottom right"
    )
    fig.add_hline(
        y=cfg.min_hc50_um,
        line_width=2,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Corte HC50 > {cfg.min_hc50_um:.0f} µM",
        annotation_position="top left",
    )

    symbols = ["circle" if p else "x" for p in df["passes_filters"]]
    sizes = np.clip(df["desirability_score"].astype(float).to_numpy() * 28.0 + 8.0, 12.0, 34.0)
    if sel_set:
        sizes = np.where(is_sel, sizes + 8.0, sizes)
        line_colors: object = ["#F59E0B" if s else "#0F172A" for s in is_sel]
        line_widths: object = [3.5 if s else 1.4 for s in is_sel]
        labels: object = [f"⭐ {n}" if s else ("" if len(df) > 15 else n) for n, s in zip(df["name"], is_sel, strict=False)]
        opacities: object = [1.0 if s else 0.65 for s in is_sel]
    else:
        line_colors, line_widths, opacities = "#0F172A", 1.8, 0.92
        if len(df) > 15:
            top5_idx = set(df["desirability_score"].astype(float).nlargest(5).index.tolist())
            labels = [n if idx in top5_idx else "" for idx, n in zip(df.index, df["name"], strict=False)]
        else:
            labels = df["name"]

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df["hc50_um"],
            mode="markers+text",
            text=labels,
            hovertext=df["name"],
            textposition="top center",
            marker=dict(
                size=sizes,
                symbol=symbols,
                color=df["tox_hemo_sum"],
                colorscale="RdYlGn_r",
                cmin=0.0,
                cmax=1.2,
                showscale=True,
                colorbar=dict(title="Tox + Hemo"),
                line=dict(color=line_colors, width=line_widths),
                opacity=opacities,
            ),
            customdata=df[
                [
                    "viability_status",
                    "selectivity_index",
                    "desirability_score",
                    "half_life_min",
                    "amp_ensemble_prob",
                    "filter_reasons",
                    "id",
                ]
            ].values,
            hovertemplate=(
                "<b>%{hovertext}</b> (%{customdata[0]})<br>"
                + x_hover_line
                + "HC50 Predicha: %{y:.1f} µM<br>"
                "Tox + Hemo: %{marker.color:.2f}<br>"
                "Índice de Selectividad (SI): %{customdata[1]:.2f}<br>"
                "Deseabilidad (D): %{customdata[2]:.3f}<br>"
                "Vida Media (t1/2): %{customdata[3]:.2f} min | Consenso AMP: %{customdata[4]:.2f}<br>"
                "Diagnóstico: %{customdata[5]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=plot_title,
        xaxis=dict(title=x_title, range=[x_min, x_max]),
        yaxis=dict(title="HC50 Predicha (µM)", range=[0.0, y_max]),
        template="plotly_white",
        height=500,
        clickmode="event+select",
    )
    return fig


def plot_multiobjective_radar(
    records: Sequence[PeptideRecord],
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """Gráfico radar multiobjetivo comparando las dimensiones normalizadas `[0, 1]`."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el radar multiobjetivo.")

    categories = [
        "Consenso ACP (5 modelos)",
        "Consenso AMP (5 modelos)",
        "Seguridad HC50 (norm)",
        "Baja Tox+Hemo (1 - T+H/2)",
        "Penetración CPP",
        "Deseabilidad Global (D)",
    ]
    sel_set = set(selected_ids or [])
    fig = go.Figure()
    for rec in records[:8]:
        f = rec.functional
        is_sel = rec.id in sel_set
        vals = [
            float(np.clip(f.acp_ensemble_prob, 0.0, 1.0)),
            float(np.clip(f.amp_ensemble_prob, 0.0, 1.0)),
            float(np.clip(f.hc50_um / 320.0, 0.0, 1.0)),
            float(np.clip(1.0 - (f.tox_hemo_sum / 2.0), 0.0, 1.0)),
            float(np.clip(f.cpp_probability, 0.0, 1.0)),
            float(np.clip(f.desirability_score, 0.0, 1.0)),
        ]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=f"{'⭐ ' if is_sel else ''}{rec.name} (SI={f.selectivity_index:.1f})",
                opacity=0.92 if is_sel else (0.35 if sel_set else 0.72),
                line=dict(width=3.5 if is_sel else 1.8),
            )
        )
    fig.update_layout(
        title="Perfil Multiobjetivo Comparado (Consenso ACP, Consenso AMP, Seguridad, CPP y D)",
        polar=dict(radialaxis=dict(visible=True, range=[0.0, 1.0])),
        template="plotly_white",
        height=500,
    )
    return fig


def plot_redundant_predictors_comparison(
    records: Sequence[PeptideRecord],
    domain: str = "ACP",
) -> "go.Figure":
    """Compara las probabilidades predichas por los 5 motores redundantes ACP o AMP."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar el consenso de predictores.")

    fig = go.Figure()
    if not records:
        return fig

    names = [r.name for r in records]
    if domain.upper() == "ACP":
        models = [
            ("AntiCP 2.0 (DPC/MERCI)", [r.functional.anticp2_prob for r in records], "#2563EB"),
            ("MLACP 2.0 (RF+SVM+CNN)", [r.functional.mlacp2_prob for r in records], "#7C3AED"),
            ("xDeep-AcPEP (CNN 6 Tejidos)", [r.functional.xdeep_acpep_prob for r in records], "#059669"),
            ("ACP-BC (Bi-LSTM/BERT)", [r.functional.acp_bc_prob for r in records], "#D97706"),
            ("ENNAACT / ACPP (ANN)", [r.functional.ennaact_prob for r in records], "#DC2626"),
            ("⭐ Consenso ACP", [r.functional.acp_ensemble_prob for r in records], "#0F172A"),
        ]
        title_txt = "Comparación de 5 Predictores Redundantes de Actividad Anticancerígena (ACP)"
    else:
        models = [
            ("PyAMPA (RF 2-mers)", [r.functional.amp_probability for r in records], "#0284C7"),
            ("Macrel (RF Baja Tasa FP)", [r.functional.macrel_amp_prob for r in records], "#0D9488"),
            ("amPEPpy (RF CTD)", [r.functional.ampeppy_prob for r in records], "#16A34A"),
            ("CAMPr4 (RF+SVM+ANN)", [r.functional.campr4_prob for r in records], "#CA8A04"),
            ("DBAASP-PGA (Biofísico)", [r.functional.dbaasp_pga_prob for r in records], "#9333EA"),
            ("⭐ Consenso AMP", [r.functional.amp_ensemble_prob for r in records], "#0F172A"),
        ]
        title_txt = "Comparación de 5 Predictores Redundantes de Actividad Antimicrobiana (AMP)"

    for label, vals, color in models:
        fig.add_trace(
            go.Bar(name=label, x=names, y=vals, marker_color=color, text=[f"{v:.2f}" for v in vals], textposition="auto")
        )
    fig.update_layout(
        title=title_txt,
        barmode="group",
        xaxis_title="Péptidos",
        yaxis=dict(title="Probabilidad Predicha (0 a 1)", range=[0.0, 1.08]),
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


def plot_xdeep_acpep_tissues_heatmap(records: Sequence[PeptideRecord]) -> "go.Figure":
    """Mapa de calor con IC50 (µM) frente a los 6 tejidos tumorales de xDeep-AcPEP."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el mapa de calor de tejidos.")

    fig = go.Figure()
    if not records:
        return fig

    pep_names = [r.name for r in records]
    z_mat: List[List[float]] = []
    text_mat: List[List[str]] = []
    for r in records:
        row_vals = [float(r.functional.tissue_ic50_um.get(t_name, r.functional.estimated_ic50_um)) for t_name in XDEEP_ACPEP_TISSUES]
        z_mat.append(row_vals)
        text_mat.append([f"{v:.1f} µM" for v in row_vals])

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=list(XDEEP_ACPEP_TISSUES),
            y=pep_names,
            text=text_mat,
            texttemplate="%{text}",
            colorscale="YlOrRd_r",
            colorbar=dict(title="IC50 (µM)"),
            hovertemplate="Péptido: %{y}<br>Tejido Tumoral: %{x}<br>IC50 Predicha (xDeep-AcPEP): %{z:.2f} µM<extra></extra>",
        )
    )
    fig.update_layout(
        title="Potencia Cuantitativa Multi-Tejido: IC50 Predicha (µM) en 6 Tejidos Tumorales (xDeep-AcPEP)",
        xaxis_title="Tejidos Tumorales",
        yaxis_title="Péptidos",
        template="plotly_white",
        height=max(360, 55 * len(records) + 130),
    )
    return fig


def plot_pyampa_strain_heatmap(records: Sequence[PeptideRecord]) -> "go.Figure":
    """Mapa de calor interactivo con la actividad predicha frente a las 11 cepas de PyAMPA."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el mapa de calor por cepa.")

    fig = go.Figure()
    if not records:
        fig.update_layout(title="Sin péptidos para perfilar cepas")
        return fig

    pep_names = [r.name for r in records]
    z_mat: List[List[float]] = []
    text_mat: List[List[str]] = []
    for r in records:
        row_vals = [float(r.functional.strain_activities.get(st_name, r.functional.amp_probability)) for st_name in PYAMPA_STRAINS]
        z_mat.append(row_vals)
        text_mat.append([f"{v:.2f}" for v in row_vals])

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=list(PYAMPA_STRAINS),
            y=pep_names,
            text=text_mat,
            texttemplate="%{text}",
            colorscale="YlGnBu",
            zmin=0.3,
            zmax=1.0,
            colorbar=dict(title="Prob. Activo"),
            hovertemplate="Péptido: %{y}<br>Cepa: %{x}<br>Probabilidad PyAMPA: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Espectro Antimicrobiano Predicho contra 11 Cepas Patógenas (PyAMPA)",
        xaxis_title="Cepas Bacterianas y Fúngicas de Referencia",
        yaxis_title="Péptidos",
        template="plotly_white",
        height=max(380, 55 * len(records) + 140),
    )
    return fig


def plot_cavaco_halflife_breakdown(records: Sequence[PeptideRecord]) -> "go.Figure":
    """Gráfico comparativo de la Vida Media Peptídica analítica (t1/2 en minutos, Cavaco et al.)."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar la vida media de Cavaco.")

    fig = go.Figure()
    if not records:
        return fig

    names = [r.name for r in records]
    t_vals = [r.functional.half_life_min if r.functional.half_life_min > 0 else r.descriptors.half_life_min for r in records]
    np_pcts = [r.descriptors.non_polar_pct for r in records]
    has_trp = ["Con Trp (W_flag=1)" if "W" in r.canonical_sequence else "Sin Trp (W_flag=0)" for r in records]
    colors = ["#64748B" if "W" in r.canonical_sequence else "#2563EB" for r in records]

    fig.add_trace(
        go.Bar(
            x=names,
            y=t_vals,
            text=[f"{v:.1f} min" for v in t_vals],
            textposition="outside",
            marker_color=colors,
            customdata=list(zip(np_pcts, has_trp, [r.descriptors.pi for r in records], strict=False)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Vida Media (t1/2 Cavaco): %{y:.2f} min<br>"
                "% No Polares (NP_pct): %{customdata[0]:.1f}%<br>"
                "Estado Triptófano: %{customdata[1]}<br>"
                "Punto Isoeléctrico (pI): %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Estabilidad Proteolítica Estimada: Vida Media t1/2 (Ecuación de Cavaco et al.)",
        xaxis_title="Péptido",
        yaxis_title="Vida Media Estimada t1/2 (minutos)",
        template="plotly_white",
        height=420,
    )
    return fig
