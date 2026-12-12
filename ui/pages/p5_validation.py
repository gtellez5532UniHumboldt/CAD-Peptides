"""Página Panel 5: Validación Estructural 3D Top-K y Ciclo Wet-Lab Active Learning (DBTL)."""

from __future__ import annotations

import streamlit as st

from ui.sections.p5_active_learning import render_p5_active_learning_tab
from ui.sections.p5_structure_3d import render_p5_structure_3d_tab
from ui.state import get_page_context

ctx = get_page_context()

st.subheader(
    "Panel 5: Validación Estructural 3D Top-K (`ESMFold` / `PEP-FOLD4` PDB / `py3Dmol`) "
    "y Ciclo Wet-Lab *Active Learning* (DBTL)"
)

subtab_3d, subtab_al = st.tabs(
    [
        "🧊 1. Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (`3D-HM`)",
        "🧪 2. Active Learning Multiobjetivo, Ingesta Wet-Lab y Optuna NSGA-II",
    ]
)

with subtab_3d:
    render_p5_structure_3d_tab(ctx)

with subtab_al:
    render_p5_active_learning_tab(ctx)
