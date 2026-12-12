"""Página Módulo 3: Bases de Datos Públicas, Bóveda DuckDB, k-NN, Topología KDE/UMAP/SOM y MSA RasMol."""

from __future__ import annotations

import streamlit as st

from ui.sections.m3_sync_and_vault import (
    render_m3_file_import,
    render_m3_knn_search,
    render_m3_vault_explorer,
    render_m3_vault_metrics_and_sync,
)
from ui.sections.m3_topology_and_msa import render_m3_global_msa, render_m3_topology_and_hotspots
from ui.state import get_page_context, load_vault_df_cached

ctx = get_page_context()

st.subheader(
    "Módulo 3: Bases de Datos Públicas (DBAASP / DRAMP / APD3 / CancerPPD), "
    "Caché Analítico Local, Vecindad k-NN y Topología UMAP / Kohonen SOM"
)

df_vault_all = load_vault_df_cached(ctx.state.vault_version)

col_db_sync1, col_db_sync2 = st.columns([1.35, 1.0])
with col_db_sync1:
    render_m3_vault_metrics_and_sync(ctx, df_vault_all)
with col_db_sync2:
    render_m3_file_import(ctx)

render_m3_vault_explorer(ctx, df_vault_all)
st.divider()
knn_feature_cols = render_m3_knn_search(ctx, df_vault_all)
st.divider()
render_m3_topology_and_hotspots(ctx, df_vault_all, knn_feature_cols)
st.divider()
render_m3_global_msa(ctx, df_vault_all)
