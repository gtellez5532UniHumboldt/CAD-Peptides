"""Página Panel 4: Cruce Multidimensional, Mutador Anfipático, Infill NSGA-II y Reinyección Cíclica."""

from __future__ import annotations

import streamlit as st

from ui.sections.p4_cross_and_motor_a import (
    render_p4_cross_module_table,
    render_p4_motor_a_tab,
    render_p4_reinject_banner,
    render_p4_seed_and_locks,
)
from ui.sections.p4_motor_b import render_p4_motor_b_tab
from ui.state import get_page_context

ctx = get_page_context()

if not ctx.filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader(
        "Panel 4: Cruce Multidimensional (M1 + M2 + M3), Mutador Anfipático por Intencionalidad, "
        "Infill Mutator (NSGA-II) y Reinyección Cíclica (Gen_N+1)"
    )
    render_p4_reinject_banner(ctx)
    render_p4_cross_module_table(ctx)
    st.divider()
    p4_seed_rec, p4_max_mutations, p4_polar_half_angle, p4_locked_indices = render_p4_seed_and_locks(ctx)
    st.divider()

    subtab_motor_a, subtab_motor_b = st.tabs(
        [
            "⚡ Motor A: Mutador Guiado por Intencionalidad Fisicoquímica (Cara Polar K/R y Anfipaticidad μH)",
            "🎯 Motor B: Explorador de Espacios Vacíos (Infill Mutator Evolutivo con pymoo NSGA-II)",
        ]
    )
    with subtab_motor_a:
        render_p4_motor_a_tab(ctx, p4_seed_rec, p4_max_mutations, p4_polar_half_angle, p4_locked_indices)
    with subtab_motor_b:
        render_p4_motor_b_tab(ctx, p4_seed_rec, p4_max_mutations, p4_locked_indices)
