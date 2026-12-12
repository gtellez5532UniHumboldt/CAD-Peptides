"""Página Módulo 1: Descriptores 1D/2D, Rueda Helicoidal, Superficie 3D y Clustering."""

from __future__ import annotations

import streamlit as st

from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS, records_to_dataframe
from ui.sections.m1_sections import (
    render_m1_3d_surfaces_fragment,
    render_m1_chemical_space_2d,
    render_m1_clustering_fragment,
    render_m1_helical_wheels_and_locks,
    render_m1_master_table_and_lineage,
)
from ui.state import get_page_context

ctx = get_page_context()

if not ctx.filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader("Módulo 1: Caracterización Fisicoquímica 1D/2D (Escala de Colores) y Topografía Estructural")

    df_master = records_to_dataframe(ctx.filtered_pool)
    render_m1_master_table_and_lineage(ctx, df_master)
    st.divider()
    render_m1_helical_wheels_and_locks(ctx)
    st.divider()

    plottable_keys = [k for k in PLOTTABLE_DESCRIPTOR_LABELS if k in df_master.columns]
    render_m1_chemical_space_2d(ctx, df_master, plottable_keys)
    render_m1_3d_surfaces_fragment(ctx.filtered_pool, plottable_keys, ctx.selected_ids)
    st.divider()
    render_m1_clustering_fragment(ctx.filtered_pool, plottable_keys)
