"""Página Panel 0: Ingesta Multimodal, Modificaciones Químicas y Ajuste Racional de Longitud."""

from __future__ import annotations

import streamlit as st

from ui.sections.p0_sections import (
    render_p0_monomer_catalog,
    render_p0_seed_library_generator,
    render_p0_sequence_ingest,
    render_p0_truncation_scanner,
)
from ui.state import get_page_context

ctx = get_page_context()

st.subheader("Panel 0: Ingesta Multimodal, Modificaciones Químicas y Ajuste Racional de Longitud")

col_ing_left, col_ing_right = st.columns([1.25, 1.0])
with col_ing_left:
    render_p0_sequence_ingest(ctx)
with col_ing_right:
    render_p0_monomer_catalog(ctx)

st.divider()
render_p0_truncation_scanner(ctx)
st.divider()
render_p0_seed_library_generator(ctx)
