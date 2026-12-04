"""
Visualizaciones Plotly interactivas, conversión tabular y reinyección al Pool (Panel 4).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.descriptors_mod1 import EISENBERG_SCALE, PLOTTABLE_DESCRIPTOR_LABELS
from src.ingest_panel0 import record_chemical_key
from src.models import MutantCandidate, PeptideRecord


def candidates_to_dataframe(
    candidates: Sequence[MutantCandidate],
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
) -> pd.DataFrame:
    """Convierte una lista de `MutantCandidate` en un DataFrame tabular con métricas diferenciales."""
    rows: List[Dict[str, Any]] = []
    for c in candidates:
        flat = c.record.to_flat_dict()
        row: Dict[str, Any] = {
            "name": c.record.name,
            "generation": f"Gen_{c.record.generation}",
            "pareto_rank": "🏆 Rodilla (F1)" if c.is_knee_point else f"Frente {c.pareto_rank}",
            "mutations": ", ".join(c.mutations),
            "hamming_distance": c.hamming_distance,
            "viability_status": flat["viability_status"],
            "desirability_score": flat["desirability_score"],
            "potency_score": round(c.potency_score, 3),
            "safety_score": round(c.safety_score, 3),
            "esm2_llr_delta": round(c.esm2_llr_delta, 3),
            "selectivity_index": flat["selectivity_index"],
            "target_distance_xy": round(c.target_distance_xy, 3),
            "net_charge_ph7_4": flat["net_charge_ph7_4"],
            "delta_charge": c.delta_charge,
            "mu_h": flat["mu_h"],
            "delta_mu_h": c.delta_mu_h,
            "hydrophobic_ratio": flat["hydrophobic_ratio"],
            "aliphatic_index": flat["aliphatic_index"],
            "boman_index": flat["boman_index"],
            "acp_score": flat["acp_score"],
            "delta_acp_score": c.delta_acp_score,
            "hc50_um": flat["hc50_um"],
            "delta_hc50_um": c.delta_hc50_um,
            "tox_hemo_sum": flat["tox_hemo_sum"],
            "half_life_min": flat["half_life_min"],
            "delta_half_life_min": c.delta_half_life_min,
            "developability_score": flat["developability_score"],
            "conservative_desirability": flat["conservative_desirability"],
            "ad_status": flat["ad_status"],
            "ad_distance": flat["ad_distance"],
            "trypsin_sites": flat["trypsin_sites"],
            "spps_difficulty_score": flat["spps_difficulty_score"],
            "raw_sequence": c.record.raw_sequence,
            "canonical_sequence": c.record.canonical_sequence,
        }
        if x_col and x_col not in row:
            row[x_col] = flat.get(x_col, 0.0)
        if y_col and y_col not in row:
            row[y_col] = flat.get(y_col, 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def reinject_mutants_into_pool(
    peptide_pool: List[PeptideRecord],
    selected_candidates: Sequence[MutantCandidate],
) -> int:
    """
    Reinyecta los mutantes seleccionados hacia `st.session_state["peptide_pool"]`
    como nueva generación (`Gen_N+1`), verificando trazabilidad completa y
    evitando duplicados equivalentes por `(canonical_sequence, modification_signature)`.
    """
    existing_keys = {record_chemical_key(r) for r in peptide_pool}
    added = 0
    for cand in selected_candidates:
        rec = cand.record
        c_key = record_chemical_key(rec)
        if c_key in existing_keys:
            continue
        peptide_pool.append(rec)
        existing_keys.add(c_key)
        added += 1
    return added


def plot_infill_chemical_space_trajectory(
    seed_record: PeptideRecord,
    pool_records: Sequence[PeptideRecord],
    infill_result: Dict[str, Any],
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Visualiza en el espacio químico 2D `(x_col, y_col)` la trayectoria NSGA-II hacia `(X*, Y*)`."""
    x_col = infill_result["x_col"]
    y_col = infill_result["y_col"]
    target_x = float(infill_result["target_x"])
    target_y = float(infill_result["target_y"])
    tol_x = float(infill_result["tol_x"])
    tol_y = float(infill_result["tol_y"])
    all_cands: Sequence[MutantCandidate] = infill_result.get("all_candidates", [])
    pareto_cands: Sequence[MutantCandidate] = infill_result.get("pareto_candidates", [])

    x_title = PLOTTABLE_DESCRIPTOR_LABELS.get(x_col, x_col)
    y_title = PLOTTABLE_DESCRIPTOR_LABELS.get(y_col, y_col)

    fig = go.Figure()
    fig.add_shape(
        type="rect",
        x0=target_x - tol_x,
        x1=target_x + tol_x,
        y0=target_y - tol_y,
        y1=target_y + tol_y,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="#10B981", width=2, dash="dash"),
    )

    if pool_records:
        sel_set = set(selected_ids or [])
        px = [float(r.to_flat_dict().get(x_col, 0.0)) for r in pool_records]
        py = [float(r.to_flat_dict().get(y_col, 0.0)) for r in pool_records]
        pnames = [f"⭐ {r.name}" if r.id in sel_set else r.name for r in pool_records]
        psizes = [15 if r.id in sel_set else 10 for r in pool_records]
        pcolors = ["#F59E0B" if r.id in sel_set else "#64748B" for r in pool_records]
        fig.add_trace(
            go.Scatter(
                x=px,
                y=py,
                mode="markers+text",
                name="Pool Activo",
                text=pnames,
                textposition="bottom center",
                textfont=dict(size=10, color="#94A3B8"),
                marker=dict(size=psizes, color=pcolors, symbol="circle", opacity=0.85),
            )
        )

    non_pareto = [c for c in all_cands if c.pareto_rank > 1]
    if non_pareto:
        nx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in non_pareto]
        ny_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in non_pareto]
        fig.add_trace(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers",
                name=f"Exploración NSGA-II ({len(non_pareto)})",
                marker=dict(size=8, color="#3B82F6", opacity=0.45),
                text=[f"{c.record.name} ({', '.join(c.mutations)})" for c in non_pareto],
                hovertemplate="<b>%{text}</b><br>X: %{x:.2f} | Y: %{y:.2f}<extra></extra>",
            )
        )

    if pareto_cands:
        fx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in pareto_cands]
        fy_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in pareto_cands]
        fig.add_trace(
            go.Scatter(
                x=fx_vals,
                y=fy_vals,
                mode="markers+text",
                name=f"🏆 Frente de Pareto / Óptimos ({len(pareto_cands)})",
                text=[",".join(c.mutations[:2]) for c in pareto_cands],
                textposition="top center",
                textfont=dict(size=10, color="#A7F3D0"),
                marker=dict(
                    size=13,
                    color="#10B981",
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=1.4),
                ),
                customdata=np.stack(
                    [
                        [c.record.name for c in pareto_cands],
                        [", ".join(c.mutations) for c in pareto_cands],
                        [c.hamming_distance for c in pareto_cands],
                        [c.target_distance_xy for c in pareto_cands],
                        [c.record.functional.desirability_score for c in pareto_cands],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Mutaciones (%{customdata[2]} aa): %{customdata[1]}<br>"
                    "X: %{x:.2f} | Y: %{y:.2f}<br>"
                    "Dist. al Objetivo (X*, Y*): %{customdata[3]:.3f}<br>"
                    "Deseabilidad M2: %{customdata[4]:.3f}<extra></extra>"
                ),
            )
        )

    knee_cands = [c for c in pareto_cands if c.is_knee_point]
    if knee_cands:
        kx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in knee_cands]
        ky_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in knee_cands]
        fig.add_trace(
            go.Scatter(
                x=kx_vals,
                y=ky_vals,
                mode="markers+text",
                name=f"🏆 Knee Points ({len(knee_cands)})",
                text=[f"🏆 {','.join(c.mutations[:2])}" for c in knee_cands],
                textposition="bottom center",
                textfont=dict(size=10, color="#FDE68A"),
                marker=dict(
                    size=17,
                    color="#F59E0B",
                    symbol="star",
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                hovertext=[
                    f"<b>🏆 Knee Point: {c.record.name}</b><br>Mutaciones: {', '.join(c.mutations)}"
                    f"<br>Potencia: {c.potency_score:.2f} | Seguridad: {c.safety_score:.2f}"
                    f"<br>Deseabilidad: {c.record.functional.desirability_score:.3f}"
                    for c in knee_cands
                ],
                hoverinfo="text",
            )
        )

    seed_flat = seed_record.to_flat_dict()
    sx = float(seed_flat.get(x_col, 0.0))
    sy = float(seed_flat.get(y_col, 0.0))

    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[sy],
            mode="markers+text",
            name=f"🌱 Semilla ({seed_record.name})",
            text=[f"🌱 {seed_record.name}"],
            textposition="bottom right",
            marker=dict(
                size=16,
                color="#F59E0B",
                symbol="star",
                line=dict(color="#FFFFFF", width=1.8),
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[target_x],
            y=[target_y],
            mode="markers+text",
            name="🎯 Objetivo Vacío (X*, Y*)",
            text=["🎯 Diana (X*, Y*)"],
            textposition="top right",
            textfont=dict(size=12, color="#F43F5E"),
            marker=dict(
                size=18,
                color="#F43F5E",
                symbol="cross",
                line=dict(color="#FFFFFF", width=2.0),
            ),
        )
    )

    top_closest = sorted(all_cands, key=lambda c: c.target_distance_xy)[:3]
    for c_best in top_closest:
        bx = float(c_best.record.to_flat_dict().get(x_col, 0.0))
        by = float(c_best.record.to_flat_dict().get(y_col, 0.0))
        fig.add_annotation(
            x=bx,
            y=by,
            ax=sx,
            ay=sy,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=1.8,
            arrowcolor="#38BDF8",
            opacity=0.8,
        )

    fig.update_layout(
        title=dict(
            text=f"Extrapolación Evolutiva NSGA-II desde {seed_record.name} hacia Diana Vacía (X*, Y*)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_pareto_front_tradeoff(
    candidates: Sequence[MutantCandidate],
    objective_mode: str = "infill_3obj",
) -> go.Figure:
    """Grafica el compromiso multiobjetivo (Frente de Pareto)."""
    fig = go.Figure()
    if not candidates:
        return fig

    free_mode = objective_mode == "pareto_free_3obj"
    x_vals = [c.potency_score for c in candidates] if free_mode else [c.target_distance_xy for c in candidates]
    y_vals = [c.safety_score for c in candidates] if free_mode else [c.record.functional.desirability_score for c in candidates]
    hamming_vals = [c.hamming_distance for c in candidates]
    labels = [f"{c.record.name} ({', '.join(c.mutations)})" for c in candidates]

    symbols = [
        "star" if c.is_knee_point else ("diamond" if c.pareto_rank == 1 else "circle")
        for c in candidates
    ]
    sizes = [
        18 if c.is_knee_point else (14 if c.pareto_rank == 1 else 9)
        for c in candidates
    ]

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers+text",
            name="Variantes Evaluadas",
            text=[("🏆 " if c.is_knee_point else "") + ",".join(c.mutations[:2]) for c in candidates],
            textposition="top center",
            marker=dict(
                size=sizes,
                color=hamming_vals,
                colorscale="Plasma",
                showscale=True,
                colorbar=dict(title="Mutaciones (d_H)", dtick=1),
                symbol=symbols,
                line=dict(color="#FFFFFF", width=1.3),
            ),
            customdata=np.stack(
                [
                    labels,
                    [c.pareto_rank for c in candidates],
                    [c.record.functional.hc50_um for c in candidates],
                    [c.record.functional.acp_score for c in candidates],
                    [c.potency_score for c in candidates],
                    [c.safety_score for c in candidates],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Frente Pareto #%{customdata[1]})<br>"
                + (
                    "Potencia: %{x:.3f} | Seguridad: %{y:.3f}<br>"
                    if free_mode
                    else "Distancia al Objetivo (X*, Y*): %{x:.3f}<br>Deseabilidad Compuesta M2: %{y:.3f}<br>"
                )
                + "HC50 Predicha: %{customdata[2]:.1f} µM | Score ACP: %{customdata[3]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                "Frente de Pareto Libre: Potencia Terapéutica vs. Seguridad/Estabilidad (★ = Knee Points)"
                if free_mode
                else "Frente de Pareto Multiobjetivo: Cercanía a (X*, Y*) vs. Deseabilidad M2 (★ = Knee Points)"
            ),
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=(
            "Potencia Terapéutica [0–1] (Mayor = Mejor)"
            if free_mode
            else "Distancia Normalizada a (X*, Y*) [Menor = Más cercano a la diana]"
        ),
        yaxis_title=(
            "Seguridad y Estabilidad [0–1] (Mayor = Mejor)"
            if free_mode
            else "Puntaje de Deseabilidad Multiobjetivo M2 [Mayor = Mejor]"
        ),
        template="plotly_dark",
        height=520,
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_nsga_convergence_history(
    convergence_history: Sequence[Dict[str, Any]],
    algorithm_label: str = "SMS-EMOA",
) -> go.Figure:
    """Grafica la curva de convergencia evolutiva por generación (HV + factibilidad)."""
    fig = go.Figure()
    if not convergence_history:
        return fig

    gens = [int(r["generation"]) for r in convergence_history]
    hvs = [float(r["hypervolume"]) for r in convergence_history]
    feas_pct = [round(100.0 * float(r["feasible_ratio"]), 1) for r in convergence_history]
    uniq = [int(r["unique_evaluated"]) for r in convergence_history]

    fig.add_trace(
        go.Scatter(
            x=gens,
            y=hvs,
            mode="lines+markers",
            name="Hipervolumen Normalizado (HV)",
            line=dict(color="#10B981", width=3),
            marker=dict(size=8, color="#34D399"),
            customdata=uniq,
            hovertemplate="Gen %{x}<br>HV: %{y:.4f}<br>Secuencias únicas: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gens,
            y=feas_pct,
            mode="lines+markers",
            name="% Soluciones Factibles (M2 + Dev)",
            yaxis="y2",
            line=dict(color="#38BDF8", width=2, dash="dash"),
            marker=dict(size=6, color="#7DD3FC"),
            hovertemplate="Gen %{x}<br>Factibles: %{y:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Convergencia de Hipervolumen ({algorithm_label}) y Tasa de Factibilidad",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Generación Evolutiva",
        yaxis=dict(title="Hipervolumen Normalizado [0–1]", range=[0, max(0.05, max(hvs) * 1.12)]),
        yaxis2=dict(
            title="% Soluciones Factibles",
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False,
        ),
        template="plotly_dark",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=50, r=55, t=75, b=45),
    )
    return fig


def plot_map_elites_grid(map_elites: Dict[str, Any]) -> go.Figure:
    """Visualiza el archivo Calidad-Diversidad **MAP-Elites (MOQD)** (grilla 5×5)."""
    fig = go.Figure()
    score_grid = map_elites.get("score_grid") or []
    if not score_grid:
        return fig

    x_centers = [f"{v:.2f}" for v in map_elites.get("x_centers", [])]
    y_centers = [f"{v:.2f}" for v in map_elites.get("y_centers", [])]
    text_grid = map_elites.get("text_grid", [])
    hover_grid = map_elites.get("hover_grid", [])

    fig.add_trace(
        go.Heatmap(
            z=score_grid,
            x=x_centers,
            y=y_centers,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=10),
            hovertext=hover_grid,
            hoverinfo="text",
            colorscale="Viridis",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Deseabilidad"),
            xgap=3,
            ygap=3,
        )
    )

    cov = map_elites.get("coverage_pct", 0.0)
    qd = map_elites.get("qd_score", 0.0)
    fig.update_layout(
        title=dict(
            text=f"Archivo Calidad-Diversidad MAP-Elites (Cobertura={cov:.1f}% | QD-Score={qd:.2f})",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=str(map_elites.get("x_label", "Eje X")),
        yaxis_title=str(map_elites.get("y_label", "Eje Y")),
        template="plotly_dark",
        height=390,
        margin=dict(l=55, r=40, t=75, b=50),
    )
    return fig


def plot_mutation_alignment_matrix(
    seed_record: PeptideRecord,
    candidates: Sequence[MutantCandidate],
    max_rows: int = 12,
) -> go.Figure:
    """Construye un mapa de alineamiento posicional comparando semilla vs. mutantes."""
    fig = go.Figure()
    base_seq = seed_record.canonical_sequence
    locked_set = set(seed_record.locked_positions or [])
    shown = list(candidates[:max_rows])

    row_names = [f"🌱 {seed_record.name} (Semilla)"] + [
        f"{c.record.name} (d_H={c.hamming_distance})" for c in shown
    ]
    seqs = [base_seq] + [c.record.canonical_sequence for c in shown]

    z_matrix: List[List[float]] = []
    text_matrix: List[List[str]] = []
    hover_matrix: List[List[str]] = []

    for r_idx, seq_str in enumerate(seqs):
        z_row: List[float] = []
        t_row: List[str] = []
        h_row: List[str] = []
        for pos_idx, aa in enumerate(seq_str, start=1):
            is_locked = pos_idx in locked_set
            is_mutated = (r_idx > 0) and (aa != base_seq[pos_idx - 1])

            if is_mutated:
                z_val = 2.0
                cell_lbl = f"*{aa}"
                status_str = f"Mutado ({base_seq[pos_idx - 1]}{pos_idx}{aa})"
            elif is_locked:
                z_val = 1.0
                cell_lbl = f"🔒{aa}" if r_idx == 0 else aa
                status_str = "Bloqueado manualmente (Conservado)"
            else:
                z_val = 0.2
                cell_lbl = aa
                status_str = "Conservado (Libre)"

            z_row.append(z_val)
            t_row.append(cell_lbl)
            h_row.append(
                f"<b>{row_names[r_idx]}</b><br>"
                f"Posición {pos_idx}: {aa}<br>"
                f"Estado: {status_str}<br>"
                f"H (Eisenberg): {EISENBERG_SCALE.get(aa, 0.0):.2f}"
            )
        z_matrix.append(z_row)
        text_matrix.append(t_row)
        hover_matrix.append(h_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix[::-1],
            x=[f"{i}:{base_seq[i-1]}" for i in range(1, len(base_seq) + 1)],
            y=row_names[::-1],
            text=text_matrix[::-1],
            texttemplate="%{text}",
            hovertext=hover_matrix[::-1],
            hoverinfo="text",
            colorscale=[
                [0.0, "#1E293B"],
                [0.5, "#334155"],
                [1.0, "#10B981"],
            ],
            showscale=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="Matriz de Alineamiento de Secuencias Mutadas (* = Sustitución puntual | 🔒 = Posición bloqueada)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Posición y Residuo en Secuencia Semilla",
        yaxis_title="Secuencia / Mutante",
        template="plotly_dark",
        height=max(320, 42 * len(row_names) + 110),
        margin=dict(l=40, r=40, t=70, b=40),
    )
    return fig
