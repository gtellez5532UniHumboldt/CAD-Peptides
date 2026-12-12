"""Página Panel 6: Agente Automático DBTL desde Semilla y Validación/Calibración Wet-Lab por Familia."""

from __future__ import annotations

import streamlit as st

from src.autopilot_agent import DEFAULT_CAMPAIGNS_ROOT, list_campaigns
from ui.sections.p6_autopilot_calibration import render_p6_calibration_tab
from ui.sections.p6_autopilot_run import render_p6_autopilot_run_tab
from ui.state import get_page_context

ctx = get_page_context()

st.subheader("Panel 6: Autopilot DBTL desde Semilla y Calibración Wet-Lab por Familia")
st.caption(
    "Flujo automático en bucle cerrado (**AMP-first con canal paralelo ACP**): audita una secuencia semilla, "
    "genera candidatos respetando tus casillas químicas y bloqueos manuales, ejecuta el embudo multi-fidelidad, "
    "congela el snapshot de predicciones y calibra los errores reales por familia sin dilución en la bóveda."
)

tab_run, tab_cal = st.tabs(
    [
        "🚀 1. Lanzar Ronda Automática (Semilla → Lote Experimental)",
        "🧪 2. Validación y Calibración Wet-Lab por Familia (R1 → R2 → R3)",
    ]
)

campaigns_list = list_campaigns(DEFAULT_CAMPAIGNS_ROOT)

with tab_run:
    render_p6_autopilot_run_tab(ctx, campaigns_list)

with tab_cal:
    render_p6_calibration_tab(ctx)
