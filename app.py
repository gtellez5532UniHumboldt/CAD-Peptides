"""
CAD-Peptides — Punto de entrada multipágina en Streamlit (`app.py`).

Orquesta el estado compartido, la barra lateral de campaña, el encabezado persistente,
el diálogo de confirmación de acciones destructivas y la navegación perezosa (`st.navigation`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ui.components import inject_global_css, render_campaign_header
from ui.sidebar import render_sidebar
from ui.state import (
    apply_pending_widget_updates,
    init_session_state,
    render_destructive_action_dialog,
)

st.set_page_config(
    page_title="CAD-Peptides | Diseño Racional de AMPs y ACPs",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()
init_session_state()
apply_pending_widget_updates()

filtered_pool, _selected_ids = render_sidebar()
peptide_pool = st.session_state["peptide_pool"]
cfg_active = st.session_state["filter_config"]

render_campaign_header(
    filtered_pool=filtered_pool,
    peptide_pool=peptide_pool,
    targeting_mode=cfg_active.targeting_mode,
)

pages = [
    st.Page("ui/pages/p0_ingest.py", title="Panel 0: Ingesta", icon="📥", url_path="panel0", default=True),
    st.Page("ui/pages/m1_descriptors.py", title="Módulo 1: Descriptores", icon="📊", url_path="mod1"),
    st.Page("ui/pages/m2_functional.py", title="Módulo 2: Predicción", icon="🎯", url_path="mod2"),
    st.Page("ui/pages/m3_database.py", title="Módulo 3: Bases y Topología", icon="🌐", url_path="mod3"),
    st.Page("ui/pages/p4_mutator.py", title="Panel 4: Mutador", icon="🧬", url_path="panel4"),
    st.Page("ui/pages/p5_validation.py", title="Panel 5: 3D y Wet-Lab", icon="🔬", url_path="panel5"),
    st.Page("ui/pages/p6_autopilot.py", title="Autopilot DBTL", icon="🤖", url_path="autopilot"),
    st.Page("ui/pages/manual.py", title="Manual", icon="📖", url_path="manual"),
]

pg = st.navigation(pages, position="top")
pg.run()

if st.session_state.get("_pending_destructive_action"):
    render_destructive_action_dialog()
