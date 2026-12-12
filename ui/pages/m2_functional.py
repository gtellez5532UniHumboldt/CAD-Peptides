"""Página Módulo 2: Predicción Multimodelo (ESM-2/Conformal + QSAR), Vida Media y Selectividad."""

from __future__ import annotations

import streamlit as st

from ui.sections.m2_charts import (
    render_m2_cavaco_halflife,
    render_m2_redundant_and_quadrant_charts,
    render_m2_semaphore_table,
    render_m2_tissue_strain_heatmaps,
)
from ui.sections.m2_controls import (
    render_m2_conformal_suite,
    render_m2_epistemic_metrics,
    render_m2_exclusion_filters,
    render_m2_external_connectors,
)
from ui.state import get_page_context

ctx = get_page_context()

if not ctx.filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader(
        "Módulo 2: Predicción Funcional Multimodelo (5 Predictores ACP + 5 Predictores AMP), "
        "Vida Media (Cavaco) y Selectividad"
    )
    render_m2_epistemic_metrics(ctx)
    render_m2_external_connectors(ctx)
    render_m2_conformal_suite(ctx)

    active_filter_cfg, viable_list, only_show_viable = render_m2_exclusion_filters(ctx)
    render_m2_semaphore_table(ctx, active_filter_cfg, viable_list, only_show_viable)
    st.divider()
    render_m2_redundant_and_quadrant_charts(ctx, active_filter_cfg)
    st.divider()
    render_m2_tissue_strain_heatmaps(ctx)
    st.divider()
    render_m2_cavaco_halflife(ctx)
