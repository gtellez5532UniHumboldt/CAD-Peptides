"""Visualizaciones interactivas en Plotly del Módulo 1."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.interpolate import griddata
from scipy.spatial.distance import pdist

from src.descriptors.physics import records_to_dataframe
from src.descriptors.scales import (
    CATEGORY_COLORS,
    CATEGORY_LABELS_ES,
    PLOTTABLE_DESCRIPTOR_LABELS,
)
from src.models import PeptideRecord

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None
    make_subplots = None
    HAS_PLOTLY = False


def plot_helical_wheel(
    record: PeptideRecord,
    polar_arc_half_width_deg: float = 70.0,
    title_prefix: str = "",
) -> "go.Figure":
    """Genera una proyección de rueda helicoidal interactiva en Plotly (100°/residuo)."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar la rueda helicoidal.")

    hel = record.helical
    pts = hel.wheel_points
    fig = go.Figure()
    if not pts:
        fig.update_layout(title="Secuencia vacía")
        return fig

    theta_circle = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(
        go.Scatter(
            x=np.cos(theta_circle),
            y=np.sin(theta_circle),
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=2, dash="dot"),
            name="Cilindro Hélice α",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    r_arc = 1.38
    arc_angles = np.radians(
        np.linspace(hel.phi_polar_deg - polar_arc_half_width_deg, hel.phi_polar_deg + polar_arc_half_width_deg, 60)
    )
    fig.add_trace(
        go.Scatter(
            x=r_arc * np.cos(arc_angles),
            y=r_arc * np.sin(arc_angles),
            mode="lines",
            line=dict(color="rgba(37, 99, 235, 0.65)", width=6),
            name=f"Cara Polar ({hel.phi_polar_deg:.1f}° ± {polar_arc_half_width_deg:.0f}°)",
            hoverinfo="name",
        )
    )

    apolar_arc_angles = np.radians(
        np.linspace(hel.phi_apolar_deg - polar_arc_half_width_deg, hel.phi_apolar_deg + polar_arc_half_width_deg, 60)
    )
    fig.add_trace(
        go.Scatter(
            x=r_arc * np.cos(apolar_arc_angles),
            y=r_arc * np.sin(apolar_arc_angles),
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.78)", width=7),
            name=f"Cara Apolar (Gris, {hel.phi_apolar_deg:.1f}° ± {polar_arc_half_width_deg:.0f}°)",
            hoverinfo="name",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[p.x for p in pts],
            y=[p.y for p in pts],
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.40)", width=1.5),
            name="Esqueleto (i → i+1)",
            hoverinfo="skip",
        )
    )

    vec_scale = min(1.15, max(0.35, hel.mu_h * 1.15))
    vx = vec_scale * math.cos(math.radians(hel.phi_apolar_deg))
    vy = vec_scale * math.sin(math.radians(hel.phi_apolar_deg))
    fig.add_trace(
        go.Scatter(
            x=[0.0, vx],
            y=[0.0, vy],
            mode="lines+markers",
            line=dict(color="#475569", width=4),
            marker=dict(size=[6, 12], symbol=["circle", "arrow"], angleref="previous", color="#334155"),
            name=f"Vector μH = {hel.mu_h:.2f} (φ_apolar = {hel.phi_apolar_deg:.1f}°)",
            hovertemplate=(
                f"<b>Momento Hidrofóbico (μH):</b> {hel.mu_h:.3f}<br>"
                f"<b>μx:</b> {hel.mu_x:.3f} | <b>μy:</b> {hel.mu_y:.3f}<br>"
                f"<b>φ_apolar:</b> {hel.phi_apolar_deg:.1f}°<br>"
                f"<b>φ_polar:</b> {hel.phi_polar_deg:.1f}°<extra></extra>"
            ),
        )
    )

    for cat_key, cat_label in CATEGORY_LABELS_ES.items():
        cat_pts = [p for p in pts if p.category == cat_key]
        if not cat_pts:
            continue
        labels = [f"🔒{p.token}{p.index}" if p.is_locked else f"{p.token}{p.index}" for p in cat_pts]
        border_colors = ["#111827" if p.is_locked else "#FFFFFF" for p in cat_pts]
        border_widths = [3.5 if p.is_locked else 1.5 for p in cat_pts]
        hover_texts = [
            (
                f"<b>Posición {p.index}: {p.token}</b> (Canónico: {p.canonical_aa})<br>"
                f"Clase: {cat_label}<br>"
                f"Ángulo (δ_i): {p.angle_deg:.1f}°<br>"
                f"Δφ respecto al centro polar: {p.delta_phi_polar_deg:.1f}°<br>"
                f"Hidrofobicidad (Eisenberg): {p.hydrophobicity:+.2f}<br>"
                f"Estado: {'🔒 BLOQUEADO' if p.is_locked else 'Libre para mutación'}"
                + (f"<br>Modificación: {p.modification_name}" if p.is_modified else "")
            )
            for p in cat_pts
        ]
        fig.add_trace(
            go.Scatter(
                x=[p.x for p in cat_pts],
                y=[p.y for p in cat_pts],
                mode="markers+text",
                name=cat_label,
                text=labels,
                textposition="middle center",
                textfont=dict(color="#FFFFFF", size=11, family="Arial Black"),
                marker=dict(
                    size=34,
                    color=CATEGORY_COLORS[cat_key],
                    line=dict(color=border_colors, width=border_widths),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            )
        )

    title_str = (
        f"{title_prefix}{record.name} ({record.descriptors.length} aa) — "
        f"μH = {hel.mu_h:.2f} | Z = {record.descriptors.net_charge_ph7_4:+.2f} | "
        f"φ_apolar = {hel.phi_apolar_deg:.1f}° / φ_polar = {hel.phi_polar_deg:.1f}°"
    )
    fig.update_layout(
        title=dict(text=title_str, x=0.5, font=dict(size=14)),
        xaxis=dict(visible=False, range=[-1.65, 1.65], scaleanchor="y", scaleratio=1.0),
        yaxis=dict(visible=False, range=[-1.65, 1.65]),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=560,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    return fig


def plot_chemical_space_2d(
    records: Sequence[PeptideRecord],
    x_col: str = "hydrophobic_ratio",
    y_col: str = "net_charge_ph7_4",
    color_col: str = "hc50_um",
    size_col: str = "mu_h",
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """Gráfico de dispersión 2D interactivo del espacio químico."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar el espacio químico 2D.")

    df = records_to_dataframe(records)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title="Sin péptidos en el pool activo")
        return fig

    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()
    x_label = PLOTTABLE_DESCRIPTOR_LABELS.get(x_col, x_col)
    y_label = PLOTTABLE_DESCRIPTOR_LABELS.get(y_col, y_col)
    c_label = PLOTTABLE_DESCRIPTOR_LABELS.get(color_col, color_col)

    if size_col in df:
        raw_sz = np.abs(df[size_col].astype(float).to_numpy())
        sz_max = max(float(np.max(raw_sz)), 1e-6)
        sizes = np.clip((raw_sz / sz_max) * 22.0 + 10.0, 12.0, 32.0)
    else:
        sizes = np.full(len(df), 16.0)

    line_colors: Any
    line_widths: Any
    opacities: Any
    if sel_set:
        sizes = np.where(is_sel, sizes + 9.0, sizes)
        line_colors = ["#F59E0B" if s else "#1E293B" for s in is_sel]
        line_widths = [3.5 if s else 1.2 for s in is_sel]
        labels = [
            f"⭐ {n}" if s else ("" if len(df) > 15 else n)
            for n, s in zip(df["name"], is_sel, strict=False)
        ]
        opacities = [1.0 if s else 0.65 for s in is_sel]
    else:
        line_colors = "#1E293B"
        line_widths = 1.5
        if len(df) > 15:
            rank_col = "desirability_score" if "desirability_score" in df else "hc50_um"
            top5_idx = set(df[rank_col].astype(float).nlargest(5).index.tolist()) if rank_col in df else set()
            labels = [n if idx in top5_idx else "" for idx, n in zip(df.index, df["name"], strict=False)]
        else:
            labels = df["name"]
        opacities = 0.92

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="markers+text",
            text=labels,
            hovertext=df["name"],
            textposition="top center",
            marker=dict(
                size=sizes,
                color=df[color_col] if color_col in df else "#2563EB",
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=color_col),
                line=dict(color=line_colors, width=line_widths),
                opacity=opacities,
            ),
            customdata=df[
                [
                    "raw_sequence",
                    "length",
                    "mw",
                    "mu_h",
                    "boman_index",
                    "aliphatic_index",
                    "hc50_um",
                    "acp_score",
                    color_col,
                    "id",
                ]
            ].values,
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                f"{x_label}: %{{x:.2f}}<br>"
                f"{y_label}: %{{y:.2f}}<br>"
                f"{c_label}: %{{customdata[8]:.2f}}<br>"
                "Secuencia: %{customdata[0]}<br>"
                "Longitud: %{customdata[1]} aa | MW: %{customdata[2]:.2f} Da<br>"
                "μH: %{customdata[3]:.2f} | Boman: %{customdata[4]:.2f} | Alifático: %{customdata[5]:.2f}<br>"
                "HC50: %{customdata[6]:.1f} µM | Score ACP: %{customdata[7]:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Espacio Químico 2D: {y_col} vs. {x_col} (Color: {color_col})",
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        height=490,
        clickmode="event+select",
    )
    return fig


def plot_response_surface_3d(
    records: Sequence[PeptideRecord],
    x_col: str = "aliphatic_index",
    y_col: str = "boman_index",
    z_col: str = "hc50_um",
    grid_res: int = 45,
    selected_ids: Optional[Sequence[str]] = None,
    height: int = 560,
) -> "go.Figure":
    """Genera una superficie topográfica 3D interpolada con `scipy.interpolate.griddata`."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar la superficie 3D.")

    df = records_to_dataframe(records)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title="Sin datos para interpolar superficie 3D")
        return fig

    x_obs = df[x_col].astype(float).to_numpy()
    y_obs = df[y_col].astype(float).to_numpy()
    z_obs = df[z_col].astype(float).to_numpy()

    x_min, x_max = float(np.min(x_obs)), float(np.max(x_obs))
    y_min, y_max = float(np.min(y_obs)), float(np.max(y_obs))
    x_pad = max((x_max - x_min) * 0.18, 0.08)
    y_pad = max((y_max - y_min) * 0.18, 0.08)

    xi = np.linspace(x_min - x_pad, x_max + x_pad, grid_res)
    yi = np.linspace(y_min - y_pad, y_max + y_pad, grid_res)
    gx, gy = np.meshgrid(xi, yi)

    sx_grid, sy_grid = np.meshgrid(
        np.linspace(x_min - x_pad, x_max + x_pad, 6),
        np.linspace(y_min - y_pad, y_max + y_pad, 6),
    )
    sx_flat, sy_flat = sx_grid.ravel(), sy_grid.ravel()
    scale_x = max(x_max - x_min, 1e-3)
    scale_y = max(y_max - y_min, 1e-3)
    sz_list = []
    for sx, sy in zip(sx_flat, sy_flat, strict=False):
        weights = 1.0 / (((x_obs - sx) / scale_x) ** 2 + ((y_obs - sy) / scale_y) ** 2 + 0.08)
        sz_list.append(float(np.sum(weights * z_obs) / np.sum(weights)))

    pts_x = np.concatenate([x_obs, sx_flat])
    pts_y = np.concatenate([y_obs, sy_flat])
    pts_z = np.concatenate([z_obs, np.array(sz_list)])

    gz = griddata((pts_x, pts_y), pts_z, (gx, gy), method="cubic")
    if np.isnan(gz).any():
        gz_lin = griddata((pts_x, pts_y), pts_z, (gx, gy), method="linear")
        gz_near = griddata((pts_x, pts_y), pts_z, (gx, gy), method="nearest")
        gz = np.where(np.isnan(gz), gz_lin, gz)
        gz = np.where(np.isnan(gz), gz_near, gz)

    fig.add_trace(
        go.Surface(
            x=gx,
            y=gy,
            z=gz,
            colorscale="Turbo",
            opacity=0.84,
            colorbar=dict(title=z_col, x=1.02),
            contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project_z=True)),
            name="Superficie Interpolada",
        )
    )

    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()
    fig.add_trace(
        go.Scatter3d(
            x=x_obs,
            y=y_obs,
            z=z_obs,
            mode="markers+text",
            text=[f"⭐ {n}" if s else n for n, s in zip(df["name"], is_sel, strict=False)] if sel_set else df["name"],
            textposition="top center",
            marker=dict(
                size=[13 if s else 8 for s in is_sel] if sel_set else 8,
                color=["#F59E0B" if s else "#FFFFFF" for s in is_sel] if sel_set else "#FFFFFF",
                symbol=["diamond" if s else "circle" for s in is_sel] if sel_set else "circle",
                line=dict(color="#0F172A", width=3),
            ),
            name="Péptidos en Pool",
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{x_col}: %{{x:.2f}}<br>"
                f"{y_col}: %{{y:.2f}}<br>"
                f"{z_col}: %{{z:.2f}}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Superficie 3D: {z_col} = f({x_col}, {y_col})",
        scene=dict(
            xaxis_title=x_col,
            yaxis_title=y_col,
            zaxis_title=z_col,
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.15)),
        ),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def plot_hierarchical_clustering(
    records: Sequence[PeptideRecord],
    feature_cols: Optional[Sequence[str]] = None,
    method: str = "ward",
    metric: str = "euclidean",
) -> "go.Figure":
    """Ejecuta clustering jerárquico aglomerativo sobre matriz Z-score y genera dendrograma + heatmap."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el clustering jerárquico.")

    default_cols = (
        "mw",
        "net_charge_ph7_4",
        "pi",
        "mu_h",
        "hydrophobic_ratio",
        "aliphatic_index",
        "boman_index",
        "gravy",
        "instability_index",
        "half_life_min",
    )
    cols = list(feature_cols or default_cols)
    df = records_to_dataframe(records)
    if len(df) < 2 or len(cols) < 2:
        fig = go.Figure()
        fig.update_layout(title="Se requieren al menos 2 péptidos y 2 descriptores para el clustering jerárquico.")
        return fig

    names = df["name"].tolist()
    raw_mat = df[cols].astype(float).to_numpy()
    means = np.mean(raw_mat, axis=0)
    stds = np.std(raw_mat, axis=0)
    z_mat = (raw_mat - means) / np.where(stds < 1e-8, 1.0, stds)

    dist_vec = pdist(z_mat, metric=metric)
    if np.allclose(dist_vec, 0.0):
        dist_vec = dist_vec + 1e-6
    link_method = method if (method != "ward" or metric == "euclidean") else "average"
    dendro_info = dendrogram(linkage(dist_vec, method=link_method), labels=names, no_plot=True)

    ordered_indices = dendro_info["leaves"]
    ordered_names = [names[i] for i in ordered_indices]
    ordered_z = z_mat[ordered_indices, :]
    ordered_raw = raw_mat[ordered_indices, :]

    fig = make_subplots(rows=2, cols=1, row_heights=[0.28, 0.72], vertical_spacing=0.03, shared_xaxes=False)
    for icoord, dcoord in zip(dendro_info["icoord"], dendro_info["dcoord"], strict=False):
        fig.add_trace(
            go.Scatter(
                x=[(x - 5.0) / 10.0 for x in icoord],
                y=dcoord,
                mode="lines",
                line=dict(color="#334155", width=2),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Heatmap(
            z=ordered_z.T,
            x=list(range(len(ordered_names))),
            y=cols,
            text=[[f"{val:.2f}" for val in row] for row in ordered_raw.T],
            texttemplate="%{text}",
            colorscale="RdBu_r",
            zmid=0.0,
            colorbar=dict(title="Z-score", len=0.70, y=0.35),
            hovertemplate=(
                "Péptido: %{customdata}<br>"
                "Descriptor: %{y}<br>"
                "Valor Real: %{text}<br>"
                "Z-score: %{z:.2f}<extra></extra>"
            ),
            customdata=[ordered_names for _ in cols],
        ),
        row=2,
        col=1,
    )

    x_range = [-0.5, len(ordered_names) - 0.5]
    fig.update_xaxes(range=x_range, showticklabels=False, showgrid=False, zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text=f"Distancia ({link_method})", row=1, col=1)
    fig.update_xaxes(
        range=x_range,
        tickmode="array",
        tickvals=list(range(len(ordered_names))),
        ticktext=ordered_names,
        title_text="Péptidos Agrupados por Similitud Multidimensional",
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Descriptores M1", autorange="reversed", row=2, col=1)
    fig.update_layout(
        title=f"Clustering Jerárquico Aglomerativo + Clustermap Z-Score ({link_method.capitalize()}, {metric})",
        template="plotly_white",
        height=640,
        margin=dict(l=40, r=40, t=60, b=50),
    )
    return fig
