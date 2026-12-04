"""
Componentes visuales compartidos (tablas, sincronización de selección Plotly, CSS y encabezado).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import streamlit as st

from src.models import PeptideRecord


def inject_global_css() -> None:
    """Aplica reglas CSS para flujo elástico de tablas y botones de autoverificación."""
    st.markdown(
        """
        <style>
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {
            position: relative !important;
            margin-bottom: 1.25rem !important;
            overflow: visible !important;
        }
        div[data-testid="stVerticalBlock"] > div {
            height: auto !important;
        }
        .st-key-btn_sys_ctrl_verify button {
            background-color: #16a34a !important;
            color: #ffffff !important;
            border: 1px solid #15803d !important;
            font-weight: 600 !important;
        }
        .st-key-btn_sys_ctrl_verify button:hover {
            background-color: #15803d !important;
            border-color: #166534 !important;
        }
        .st-key-btn_sys_ctrl_verify_err button {
            background-color: #dc2626 !important;
            color: #ffffff !important;
            border: 1px solid #b91c1c !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_numeric_dataframe(
    df: pd.DataFrame,
    cmap: str = "YlGnBu",
    reverse_cols: Optional[Sequence[str]] = None,
    highlight_col: Optional[str] = None,
) -> "pd.io.formats.style.Styler":
    """
    Aplica gradiente cromático sobre columnas numéricas evitando errores en varianza cero
    y resalta visualmente filas marcadas en `highlight_col`.
    """
    rev_set = set(reverse_cols or ("tox_hemo_sum", "toxicity_prob", "hemolysis_prob", "instability_index"))
    styler = df.style
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in num_cols:
        col_vals = df[col].dropna()
        if len(col_vals) >= 2 and float(col_vals.max() - col_vals.min()) > 1e-9:
            col_cmap = "OrRd" if col in rev_set else cmap
            styler = styler.background_gradient(subset=[col], cmap=col_cmap)

    if highlight_col and highlight_col in df.columns:
        def _highlight_selected_row(row: pd.Series) -> List[str]:
            if str(row.get(highlight_col, "")).startswith("⭐"):
                return ["background-color: rgba(245, 158, 11, 0.25); font-weight: 600;" for _ in row]
            return ["" for _ in row]

        styler = styler.apply(_highlight_selected_row, axis=1)

    format_map: Dict[str, str] = {}
    for col in num_cols:
        if col in {"length", "start_pos", "end_pos", "generation_num", "n_non_natural", "w_flag", "y_flag", "ip_flag"}:
            format_map[col] = "{:.0f}"
        elif col in {"hc50_um", "tpsa", "phi_apolar_deg", "phi_polar_deg", "helix_propensity_pct"}:
            format_map[col] = "{:.1f}"
        elif col in {
            "charge_density",
            "aromaticity",
            "flexibility_avg",
            "shannon_entropy",
            "desirability_score",
            "membrane_matching_score",
            "acp_ensemble_prob",
            "amp_ensemble_prob",
        }:
            format_map[col] = "{:.3f}"
        else:
            format_map[col] = "{:.2f}"

    return styler.format(format_map, na_rep="-")


def render_selectable_dataframe(
    df_full: pd.DataFrame,
    display_cols: Sequence[str],
    widget_key: str,
    id_col: str = "id",
) -> None:
    """
    Renderiza una tabla interactiva sincronizada con `st.session_state['selected_peptide_ids']`.
    """
    if df_full.empty:
        return
    sel_set = set(st.session_state.get("selected_peptide_ids", []))
    df_view = df_full[[c for c in display_cols if c in df_full.columns]].copy()
    if id_col in df_full.columns:
        df_view.insert(
            0,
            "Sel",
            ["⭐" if str(pid) in sel_set else "" for pid in df_full[id_col].tolist()],
        )

    event = st.dataframe(
        style_numeric_dataframe(df_view, highlight_col="Sel"),
        width="stretch",
        key=widget_key,
        on_select="rerun",
        selection_mode="multi-row",
    )
    if id_col in df_full.columns and event is not None:
        sel_rows = list(event.get("selection", {}).get("rows", []))
        prev_key = f"_prev_tbl_{widget_key}"
        prev_rows = st.session_state.get(prev_key, [])
        if sel_rows != prev_rows:
            st.session_state[prev_key] = sel_rows
            if sel_rows:
                id_list = df_full[id_col].astype(str).tolist()
                chosen_ids = [id_list[i] for i in sel_rows if 0 <= i < len(id_list)]
                if chosen_ids != st.session_state.get("selected_peptide_ids", []):
                    st.session_state["selected_peptide_ids"] = chosen_ids
                    st.rerun()


def sync_plotly_selection(
    event_state: Any,
    id_list: Sequence[str],
    widget_key: str,
) -> None:
    """Captura la selección de puntos/lazo en Plotly y sincroniza `selected_peptide_ids`."""
    if not event_state or not id_list:
        return
    points = event_state.get("selection", {}).get("points", []) if isinstance(event_state, dict) else []
    indices = sorted({int(pt["point_index"]) for pt in points if "point_index" in pt})
    prev_key = f"_prev_plt_{widget_key}"
    prev_indices = st.session_state.get(prev_key, [])
    if indices != prev_indices:
        st.session_state[prev_key] = indices
        if indices:
            chosen_ids = [str(id_list[i]) for i in indices if 0 <= i < len(id_list)]
            if chosen_ids != st.session_state.get("selected_peptide_ids", []):
                st.session_state["selected_peptide_ids"] = chosen_ids
                st.rerun()


def sync_pool_plotly_customdata_selection(
    event_state: Any,
    valid_pool_ids: Sequence[str],
    widget_key: str,
) -> None:
    """
    Sincroniza clics/selecciones en gráficos multitrazas DB+Pool (UMAP/KDE) filtrando
    exclusivamente los puntos cuyo `customdata` contenga un ID del pool activo.
    """
    if not event_state or not valid_pool_ids:
        return
    valid_set = set(valid_pool_ids)
    points = event_state.get("selection", {}).get("points", []) if isinstance(event_state, dict) else []
    extracted_ids: List[str] = []
    for pt in points:
        cd = pt.get("customdata")
        if isinstance(cd, str) and cd in valid_set:
            extracted_ids.append(cd)
        elif isinstance(cd, (list, tuple)):
            for item in cd:
                if isinstance(item, str) and item in valid_set:
                    extracted_ids.append(item)
                    break
    chosen_ids = list(dict.fromkeys(extracted_ids))
    prev_key = f"_prev_plt_{widget_key}"
    if chosen_ids != st.session_state.get(prev_key, []):
        st.session_state[prev_key] = chosen_ids
        if chosen_ids and chosen_ids != st.session_state.get("selected_peptide_ids", []):
            st.session_state["selected_peptide_ids"] = chosen_ids
            st.rerun()


def render_campaign_header(
    filtered_pool: Sequence[PeptideRecord],
    peptide_pool: Sequence[PeptideRecord],
    targeting_mode: str,
) -> None:
    """Renderiza el encabezado superior con proyecto, tamaño de pool, diana activa y salto a Panel 4."""
    col_hdr_left, col_hdr_right = st.columns([2.2, 1.0])
    with col_hdr_left:
        st.markdown(
            "### 🧬 CAD-Peptides — Arquitectura Modular para Péptidos Catiónicos Anfipáticos en Hélice α"
        )
    with col_hdr_right:
        proj_display = st.session_state.get("project_name", "Proyecto_Sin_Nombre")
        hdr_target = st.session_state.get("infill_target_point")
        target_badge_html = ""
        has_target = isinstance(hdr_target, dict) and bool(hdr_target)
        if has_target:
            q_t = hdr_target.get("net_charge_ph7_4")
            mu_t = hdr_target.get("mu_h")
            if q_t is not None and mu_t is not None:
                target_badge_html = (
                    f'<div style="font-size:0.71rem; color:#FBBF24;">'
                    f"🎯 Diana (X*,Y*): Q={float(q_t):+.2f} | μH={float(mu_t):.2f}"
                    f"</div>"
                )
        st.markdown(
            f"""
            <div style="text-align:right; padding:0.45rem 0.85rem; border-radius:0.6rem;
                        border:1px solid rgba(56,189,248,0.45); background:rgba(15,23,42,0.75);">
                <div style="font-size:0.72rem; color:#94A3B8; letter-spacing:0.04em; text-transform:uppercase;">
                    Proyecto / Sesión Activa
                </div>
                <div style="font-size:1.0rem; font-weight:700; color:#38BDF8;">
                    📁 {proj_display}
                </div>
                <div style="font-size:0.74rem; color:#CBD5E1;">
                    Pool activo: {len(filtered_pool)} / {len(peptide_pool)} | Plan: {targeting_mode}
                </div>
                {target_badge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if has_target:
            if st.button("🎯 Ir a Panel 4 (Motor B)", width="stretch", key="btn_hdr_go_p4"):
                st.switch_page("ui/pages/p4_mutator.py")
