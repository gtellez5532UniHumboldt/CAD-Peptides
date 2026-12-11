"""
Visualizaciones interactivas Plotly para topología del espacio químico (Módulo 3).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS
from src.models import NeighborHit, UnexploredHotspot
from src.vault.store_duckdb import ACTIVITY_CATEGORY_COLORS


def plot_chemical_space_manifold_2d(
    proj_df: pd.DataFrame,
    method_label: str,
    color_by: str = "activity_category",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Construye el mapa interactivo 2D del espacio químico global (UMAP / t-SNE / PCA)."""
    fig = go.Figure()
    if proj_df.empty:
        return fig

    db_sub = proj_df[~proj_df["is_pool"]].copy()
    pool_sub = proj_df[proj_df["is_pool"]].copy()

    if color_by == "activity_category" or color_by not in proj_df.columns:
        for cat, color in ACTIVITY_CATEGORY_COLORS.items():
            sub = db_sub[db_sub["activity_category"] == cat]
            if sub.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub["proj_x"],
                    y=sub["proj_y"],
                    mode="markers",
                    name=f"DB: {cat} ({len(sub)})",
                    marker=dict(
                        size=10,
                        color=color,
                        opacity=0.82,
                        line=dict(color="#0F172A", width=1),
                    ),
                    text=sub["name"],
                    customdata=np.stack([sub["id"], sub["source_db"], sub["sequence"]], axis=-1),
                    hovertemplate=(
                        "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                        f"Categoría: {cat}<br>"
                        "Coord 2D: (%{x:.2f}, %{y:.2f})<br>"
                        "Secuencia: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
    else:
        col_title = PLOTTABLE_DESCRIPTOR_LABELS.get(color_by, color_by)
        fig.add_trace(
            go.Scatter(
                x=db_sub["proj_x"],
                y=db_sub["proj_y"],
                mode="markers",
                name="Secuencias Base de Datos",
                marker=dict(
                    size=10,
                    color=db_sub[color_by],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title=col_title, len=0.75),
                    opacity=0.85,
                    line=dict(color="#0F172A", width=1),
                ),
                text=db_sub["name"],
                customdata=np.stack([db_sub["id"], db_sub["source_db"], db_sub[color_by]], axis=-1),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    f"{col_title}: %{{customdata[2]:.2f}}<br>"
                    "Coord 2D: (%{x:.2f}, %{y:.2f})<extra></extra>"
                ),
            )
        )

    if not pool_sub.empty:
        sel_set = set(selected_ids or [])
        is_sel = pool_sub["id"].isin(sel_set).to_numpy()
        pool_sizes = [22 if s else 16 for s in is_sel] if sel_set else 16
        pool_colors = ["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B"
        pool_labels = [f"⭐ {n}" if s else n for n, s in zip(pool_sub["name"], is_sel, strict=False)] if sel_set else pool_sub["name"]
        fig.add_trace(
            go.Scatter(
                x=pool_sub["proj_x"],
                y=pool_sub["proj_y"],
                mode="markers+text",
                name=f"⭐ Pool Activo ({len(pool_sub)})",
                text=pool_labels,
                textposition="top center",
                textfont=dict(size=11, color="#F8FAFC"),
                marker=dict(
                    symbol="star",
                    size=pool_sizes,
                    color=pool_colors,
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                customdata=np.stack([pool_sub["activity_category"], pool_sub["sequence"], pool_sub["id"]], axis=-1),
                hovertemplate=(
                    "<b>⭐ %{text} (Pool Activo)</b><br>"
                    "Estado: %{customdata[0]}<br>"
                    "Coord 2D: (%{x:.2f}, %{y:.2f})<br>"
                    "Secuencia: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=f"Topología 2D del Espacio Químico — {method_label}", x=0.5, font=dict(size=15)),
        xaxis_title="Dimensión Topológica 1",
        yaxis_title="Dimensión Topológica 2",
        template="plotly_dark",
        height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_som_kohonen_map(
    som_result: Dict[str, Any],
    metric_mode: str = "potential",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Construye el mapa interactivo de Kohonen (MiniSom) con ocupación y Hotspots `HS-ij`."""
    nx, ny = som_result["grid_size"]
    occ_grid: np.ndarray = som_result["occupancy_grid"]
    pot_grid: np.ndarray = som_result["potential_grid"]
    weights_real: np.ndarray = som_result["weights_real"]
    features: List[str] = som_result["features"]
    node_peptides: Dict[Tuple[int, int], List[str]] = som_result["node_peptides"]
    pool_bmus: List[Dict[str, Any]] = som_result["pool_bmus"]
    hotspots: List[UnexploredHotspot] = som_result["hotspots"]

    z_mat = pot_grid.T if metric_mode == "potential" else occ_grid.T.astype(float)
    colorbar_title = "Potencial Dual AMP+ACP" if metric_mode == "potential" else "Nº Secuencias DB"
    colorscale = "YlGnBu" if metric_mode == "potential" else "Blues"

    hover_texts: List[List[str]] = []
    text_labels: List[List[str]] = []
    hotspot_nodes = {h.som_node: h.hotspot_id for h in hotspots}

    for iy in range(ny):
        row_hover: List[str] = []
        row_label: List[str] = []
        for ix in range(nx):
            occ = int(occ_grid[ix, iy])
            pot = float(pot_grid[ix, iy])
            peps = node_peptides.get((ix, iy), [])
            pep_preview = ", ".join(peps[:4]) + ("..." if len(peps) > 4 else "")
            if not pep_preview:
                pep_preview = "Vacía (0 secuencias en DB)"

            desc_str = " | ".join(f"{f_name}: {weights_real[ix, iy, f_i]:.2f}" for f_i, f_name in enumerate(features[:5]))
            hs_tag = hotspot_nodes.get((ix, iy), "")
            row_label.append(f"🎯 {hs_tag}\n(n={occ})" if hs_tag else f"n={occ}\n({pot:.2f})")
            row_hover.append(
                f"<b>Neurona SOM ({ix}, {iy})</b> "
                + (f"[{hs_tag} — ZONA INEXPLORADA]" if hs_tag else "")
                + f"<br>Ocupación DB: {occ} secuencia(s)"
                + f"<br>Potencial Anfipático Dual: {pot:.3f}"
                + f"<br>Prototipo M1: {desc_str}"
                + f"<br>Secuencias DB: {pep_preview}"
            )
        hover_texts.append(row_hover)
        text_labels.append(row_label)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=[f"SOM_X{i}" for i in range(nx)],
            y=[f"SOM_Y{j}" for j in range(ny)],
            text=text_labels,
            texttemplate="%{text}",
            hovertext=hover_texts,
            hoverinfo="text",
            colorscale=colorscale,
            colorbar=dict(title=colorbar_title),
        )
    )

    if pool_bmus:
        sel_set = set(selected_ids or [])
        is_sel = [str(b.get("id", "")) in sel_set for b in pool_bmus]
        sizes = [22 if s else 15 for s in is_sel] if sel_set else 15
        colors = ["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B"
        labels = [f"⭐ {b['name']}" if s else b["name"] for b, s in zip(pool_bmus, is_sel, strict=False)] if sel_set else [b["name"] for b in pool_bmus]
        fig.add_trace(
            go.Scatter(
                x=[f"SOM_X{b['bmu_x']}" for b in pool_bmus],
                y=[f"SOM_Y{b['bmu_y']}" for b in pool_bmus],
                mode="markers+text",
                name="⭐ Pool Activo (BMU)",
                text=labels,
                textposition="bottom center",
                textfont=dict(color="#FDE047", size=11),
                marker=dict(symbol="star", size=sizes, color=colors, line=dict(color="#0F172A", width=1.5)),
            )
        )

    fig.update_layout(
        title=dict(
            text="Mapa Autoorganizado de Kohonen (MiniSom) — Ocupación vs. Hotspots Vacíos (🎯 HS)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Coordenada Neuronal X (Kohonen SOM)",
        yaxis_title="Coordenada Neuronal Y (Kohonen SOM)",
        template="plotly_dark",
        height=540,
        margin=dict(l=40, r=40, t=75, b=40),
    )
    return fig


def plot_knn_distance_comparison(
    query_name: str, hits: Sequence[NeighborHit]
) -> go.Figure:
    """Visualiza los k vecinos comparando distancia M1 vs. porcentaje de identidad global."""
    fig = go.Figure()
    if not hits:
        return fig

    for cat, color in ACTIVITY_CATEGORY_COLORS.items():
        sub = [h for h in hits if h.activity_category == cat]
        if not sub:
            continue
        fig.add_trace(
            go.Scatter(
                x=[h.descriptor_distance for h in sub],
                y=[h.sequence_identity_pct for h in sub],
                mode="markers+text",
                name=cat,
                text=[h.neighbor_name for h in sub],
                textposition="top center",
                marker=dict(size=13, color=color, line=dict(color="#FFFFFF", width=1.2)),
                customdata=np.stack(
                    [
                        [h.db_id for h in sub],
                        [h.source_db for h in sub],
                        [h.levenshtein_distance for h in sub],
                        [h.sequence for h in sub],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    "Distancia Descriptores M1 (Z-score): %{x:.3f}<br>"
                    "Identidad Secuencia Global: %{y:.1f}%<br>"
                    "Distancia Edición Levenshtein: %{customdata[2]} aa<br>"
                    "Secuencia: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Vecindario k-NN para {query_name}: Similitud Fisicoquímica (M1) vs. Identidad de Secuencia",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Distancia en Espacio de Descriptores M1 (Menor = Más similar fisicoquímicamente)",
        yaxis_title="Identidad Global de Secuencia (%) [Biopython]",
        template="plotly_dark",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=75, b=40),
    )
    return fig


def plot_kde_chemical_space_hotspots(
    kde_result: Dict[str, Any],
    surface_mode: str = "potential",
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Visualiza el espacio químico 2D con superficie KDE acotada al Convex Hull (AD)."""
    fig = go.Figure()
    proj_df: pd.DataFrame = kde_result.get("proj_df", pd.DataFrame())
    if proj_df.empty:
        return fig

    gx = kde_result["grid_x"]
    gy = kde_result["grid_y"]
    z_grid = kde_result["potential_grid"] if surface_mode == "potential" else kde_result["density_grid"]
    cbar_title = "Potencial KDE (Evidencia + Hueco)" if surface_mode == "potential" else "Densidad KDE (DB)"
    cscale = "Viridis" if surface_mode == "potential" else "Blues"

    if gx.size > 0 and gy.size > 0:
        fig.add_trace(
            go.Contour(
                x=gx,
                y=gy,
                z=z_grid,
                colorscale=cscale,
                opacity=0.68,
                contours=dict(coloring="heatmap", showlabels=False),
                colorbar=dict(title=cbar_title, len=0.78),
                hovertemplate="Coord: (%{x:.2f}, %{y:.2f})<br>Valor KDE: %{z:.3f}<extra></extra>",
                name="Superficie KDE (Interior Convex Hull)",
                showscale=True,
            )
        )

    hull_xy = kde_result.get("hull_xy")
    if hull_xy is not None and len(hull_xy) >= 3:
        fig.add_trace(
            go.Scatter(
                x=hull_xy[:, 0],
                y=hull_xy[:, 1],
                mode="lines",
                name="Frontera AD (Convex Hull DB)",
                line=dict(color="#38BDF8", width=2.2, dash="dash"),
                hoverinfo="skip",
            )
        )

    db_sub = proj_df[~proj_df["is_pool"]]
    for cat, color in ACTIVITY_CATEGORY_COLORS.items():
        sub = db_sub[db_sub["activity_category"] == cat]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["proj_x"],
                y=sub["proj_y"],
                mode="markers",
                name=f"DB: {cat} ({len(sub)})",
                marker=dict(size=8, color=color, opacity=0.88, line=dict(color="#0F172A", width=1)),
                text=sub["name"],
                customdata=np.stack([sub["id"], sub["source_db"], sub["evidence_weight"]], axis=-1),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]} — %{customdata[1]})<br>"
                    f"Categoría: {cat}<br>"
                    "Peso Evidencia Exp.: %{customdata[2]:.2f}<extra></extra>"
                ),
            )
        )

    pool_sub = proj_df[proj_df["is_pool"]]
    if not pool_sub.empty:
        sel_set = set(selected_ids or [])
        is_sel = pool_sub["id"].isin(sel_set).to_numpy()
        fig.add_trace(
            go.Scatter(
                x=pool_sub["proj_x"],
                y=pool_sub["proj_y"],
                mode="markers+text",
                name=f"⭐ Pool Activo ({len(pool_sub)})",
                text=pool_sub["name"],
                textposition="top center",
                textfont=dict(size=10, color="#F8FAFC"),
                marker=dict(
                    symbol="star",
                    size=[20 if s else 15 for s in is_sel] if sel_set else 15,
                    color=["#38BDF8" if s else "#F59E0B" for s in is_sel] if sel_set else "#F59E0B",
                    line=dict(color="#FFFFFF", width=1.6),
                ),
                customdata=pool_sub["id"].astype(str).tolist(),
                hovertemplate="<b>⭐ %{text}</b><br>Coord: (%{x:.2f}, %{y:.2f})<extra></extra>",
            )
        )

    hotspots: List[UnexploredHotspot] = kde_result.get("hotspots", [])
    if hotspots:
        fig.add_trace(
            go.Scatter(
                x=[h.proj_x for h in hotspots],
                y=[h.proj_y for h in hotspots],
                mode="markers+text",
                name=f"🎯 Hotspots KDE-AD ({len(hotspots)})",
                text=[h.hotspot_id for h in hotspots],
                textposition="bottom center",
                textfont=dict(size=11, color="#22D3EE"),
                marker=dict(symbol="diamond", size=16, color="#06B6D4", line=dict(color="#FFFFFF", width=2.0)),
                customdata=[h.rationale for h in hotspots],
                hovertemplate="<b>🎯 %{text}</b><br>%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Espacio Químico Robusto — {kde_result.get('method_label', 'KDE + Convex Hull')}",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Dimensión Topológica 1",
        yaxis_title="Dimensión Topológica 2",
        template="plotly_dark",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=85, b=40),
    )
    return fig
