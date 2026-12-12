"""Secciones visuales del Módulo 2: tabla semáforo, consenso, cuadrantes, tejidos/cepas y Cavaco."""

from __future__ import annotations

from typing import List

import pandas as pd
import streamlit as st

from src.descriptors_mod1 import records_to_dataframe
from src.functional_mod2 import (
    compute_cavaco_half_life_detailed,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
    suggest_next_best_action,
)
from src.models import FilterConfig, PeptideRecord
from ui.components import render_selectable_dataframe, style_numeric_dataframe, sync_plotly_selection
from ui.session_schema import ActivePageContext

_M2_ALL_COLS = (
    "name", "viability_status", "prediction_source", "ad_status", "ad_distance",
    "desirability_score", "conservative_desirability", "selectivity_index",
    "acp_score", "acp_ci_low", "acp_ci_high", "acp_ensemble_prob",
    "anticp2_prob", "mlacp2_prob", "xdeep_acpep_prob", "acp_bc_prob", "ennaact_prob",
    "amp_ensemble_prob", "amp_probability", "macrel_amp_prob", "ampeppy_prob",
    "campr4_prob", "dbaasp_pga_prob", "cpp_probability",
    "hc50_um", "hc50_ci_low", "hc50_ci_high", "tox_hemo_sum",
    "toxicity_prob", "hemolysis_prob", "half_life_min",
    "merci_acp_motifs", "filter_reasons", "advisor_suggestion",
)


def render_m2_semaphore_table(
    ctx: ActivePageContext,
    active_filter_cfg: FilterConfig,
    viable_list: List[PeptideRecord],
    only_show_viable: bool,
) -> None:
    display_records_m2 = viable_list if only_show_viable else ctx.filtered_pool
    df_m2 = records_to_dataframe(display_records_m2)
    if df_m2.empty:
        return
    rec_by_id = {r.id: r for r in display_records_m2}
    df_m2["advisor_suggestion"] = [
        suggest_next_best_action(rec_by_id[pid], active_filter_cfg) if pid in rec_by_id else "-"
        for pid in df_m2["id"]
    ]
    df_m2 = df_m2.sort_values(
        by=["passes_filters", "desirability_score", "selectivity_index"],
        ascending=[False, False, False],
    )
    m2_view_presets = {
        "Decisional": [
            "name", "viability_status", "prediction_source", "ad_status", "desirability_score",
            "conservative_desirability", "selectivity_index", "acp_score", "amp_ensemble_prob",
            "hc50_um", "tox_hemo_sum", "half_life_min", "advisor_suggestion",
        ],
        "Conformal + AD": [
            "name", "viability_status", "ad_status", "ad_distance", "desirability_score",
            "conservative_desirability", "acp_score", "acp_ci_low", "acp_ci_high",
            "hc50_um", "hc50_ci_low", "hc50_ci_high", "filter_reasons",
        ],
        "5x ACP + 5x AMP": [
            "name", "acp_ensemble_prob", "anticp2_prob", "mlacp2_prob", "xdeep_acpep_prob",
            "acp_bc_prob", "ennaact_prob", "amp_ensemble_prob", "amp_probability",
            "macrel_amp_prob", "ampeppy_prob", "campr4_prob", "dbaasp_pga_prob", "cpp_probability",
        ],
        f"Completa ({len(_M2_ALL_COLS)} cols)": list(_M2_ALL_COLS),
    }
    m2_table_view = st.radio(
        "Vista de tabla:",
        options=list(m2_view_presets.keys()),
        index=0,
        horizontal=True,
        key="m2_table_view",
    )
    m2_display_cols = [c for c in m2_view_presets[m2_table_view] if c in df_m2.columns]
    with st.container():
        render_selectable_dataframe(
            df_full=df_m2,
            display_cols=m2_display_cols,
            widget_key="tbl_m2_functional",
            id_col="id",
        )


def render_m2_redundant_and_quadrant_charts(
    ctx: ActivePageContext,
    active_filter_cfg: FilterConfig,
) -> None:
    pool = ctx.filtered_pool
    st.markdown("#### 🔬 Consenso y Comparación de Herramientas Redundantes (5 Modelos Anticáncer + 5 Modelos Antimicrobianos)")
    has_real_pub_batch = any(
        r.functional.prediction_source in ("Published_Local_Models_Batch", "Hybrid_Published_Local_Plus_QSAR")
        for r in pool
    )
    if not has_real_pub_batch:
        st.info(
            "ℹ️ **Estado actual — Perfiles QSAR locales:** Todavía no ejecutaste **🔌 Evaluar Pool con Modelos Publicados Locales** "
            "para esta cohorte. Los canales `Macrel`, `amPEPpy`, `PyAMPA`, `ToxinPred3` y `HemoPI2` pueden evaluarse localmente con modelos publicados reales; "
            "los canales ACP (`MLACP2`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`), `CAMPr4` y `DBAASP-PGA` permanecen como aproximaciones QSAR."
        )
    else:
        st.caption(
            "🔌 **Canales AMP (`Macrel`, `amPEPpy`, `PyAMPA`)** actualizados con modelos publicados locales; "
            "los 5 canales ACP (`AntiCP2`, `MLACP2`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`), `CAMPr4` y `DBAASP-PGA` "
            "siguen siendo aproximaciones QSAR locales (sin paquete/CLI local oficial)."
        )
    col_red_acp, col_red_amp = st.columns(2)
    with col_red_acp:
        st.plotly_chart(plot_redundant_predictors_comparison(pool, domain="ACP"), width="stretch")
    with col_red_amp:
        st.plotly_chart(plot_redundant_predictors_comparison(pool, domain="AMP"), width="stretch")

    st.divider()
    col_v1, col_v2 = st.columns([1.15, 1.0])
    with col_v1:
        fig_quad = plot_viability_quadrants(pool, filter_cfg=active_filter_cfg, selected_ids=ctx.selected_ids)
        ev_quad = st.plotly_chart(
            fig_quad, width="stretch", key="plt_m2_quad", on_select="rerun", selection_mode=("points", "box", "lasso")
        )
        sync_plotly_selection(ev_quad, [r.id for r in pool], widget_key="plt_m2_quad")
    with col_v2:
        st.plotly_chart(plot_multiobjective_radar(pool, selected_ids=ctx.selected_ids), width="stretch")


def render_m2_tissue_strain_heatmaps(ctx: ActivePageContext) -> None:
    pool = ctx.filtered_pool
    st.markdown("#### 🧫 Mapas de Actividad Específica por Tejido Tumoral (`xDeep-AcPEP`) y Cepa Microbiana (`PyAMPA`)")
    has_real_pyampa_strains = any("PyAMPA" in str(r.functional.connector_backends.get("pyampa", "")) for r in pool)
    if has_real_pyampa_strains:
        st.caption(
            "🧪 **Cepas `PyAMPA`**: predicción real desde `activities_model.pkl` (transformada de MIC a actividad [0–1]). "
            "**Tejidos `xDeep-AcPEP`**: estimación paramétrica local (herramienta solo disponible en servidor web)."
        )
    else:
        st.info(
            "ℹ️ **Simulación heurística por tejido/cepa:** Ejecuta **🔌 Evaluar Pool con Modelos Publicados Locales** "
            "para poblar el mapa de 11 cepas con el modelo `PyAMPA` real; el mapa `xDeep-AcPEP` permanece como guía exploratoria local."
        )
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.plotly_chart(plot_xdeep_acpep_tissues_heatmap(pool), width="stretch")
    with col_t2:
        st.plotly_chart(plot_pyampa_strain_heatmap(pool), width="stretch")


def render_m2_cavaco_halflife(ctx: ActivePageContext) -> None:
    pool = ctx.filtered_pool
    st.markdown("#### ⏱️ Estabilidad Proteolítica: Vida Media Analítica de Cavaco (`t1/2`)")
    st.plotly_chart(plot_cavaco_halflife_breakdown(pool), width="stretch")

    with st.expander("⏱️ Ver Desglose Matemático de la Ecuación de Vida Media de Cavaco (`ln(t1/2)`)"):
        st.latex(
            r"\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} "
            r"+ 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}"
        )
        cavaco_rows = []
        for r in pool:
            has_d = any(
                str(c).lower().startswith("d") and len(str(c)) == 2
                for c in (r.chem_info.non_natural_positions or {}).values()
            )
            c_det = compute_cavaco_half_life_detailed(
                r.canonical_sequence,
                pi_value=r.descriptors.pi,
                n_term_mod=r.chem_info.n_term_mod,
                c_term_mod=r.chem_info.c_term_mod,
                has_d_amino_acids=has_d,
                non_natural_positions=r.chem_info.non_natural_positions,
                proteolysis_protection_pct=r.developability.proteolysis_protection_pct,
            )
            cavaco_rows.append(
                {
                    "Péptido": r.name,
                    "% No Polares (NP_pct)": round(c_det["np_pct"], 2),
                    "W_flag (>=1 Trp)": c_det["w_flag"],
                    "Y_flag (>=2 Tyr)": c_det["y_flag"],
                    "IP_flag (pI > 10)": c_det["ip_flag"],
                    "ln(t1/2) Base": round(c_det["ln_t_half"], 3),
                    "t1/2 Base (min)": round(c_det["t_half_min"], 2),
                    "t1/2 con Modificaciones (min)": round(c_det["t_half_modified_min"], 2),
                }
            )
        st.dataframe(style_numeric_dataframe(pd.DataFrame(cavaco_rows)), width="stretch")
