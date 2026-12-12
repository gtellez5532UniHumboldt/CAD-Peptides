"""
Regression tests for Streamlit multipage session-state, lazy topology, and widget mutations (`app.py` + `ui/`).
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _find_button(at: AppTest, substring: str):
    matches = [b for b in at.button if substring in b.label]
    assert matches, f"Button containing {substring!r} not found"
    return matches[0]


def test_panel0_ingest_and_sidebar_resets_have_no_widget_state_errors() -> None:
    """Reproduces Panel 0 ingest, lazy Mod3, Panel 4 lock sync, and destructive dialog/undo flows."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"

    # H-05: La topología de Módulo 3 (UMAP/KDE/SOM) NO debe ejecutarse en el render inicial de Panel 0
    assert at.session_state["mod3_topology_cache"] == {}

    initial_count = len(at.session_state["peptide_pool"])
    assert initial_count > 0

    # 1. Panel 0: ingest sequences into Gen_0
    _find_button(at, "Procesar e Incorporar").click().run()
    assert not at.exception, f"Panel 0 ingest failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) > initial_count
    assert at.session_state["toggle_pool_Gen_0"] is True

    # 1b. Module 3 (navegación multipágina): ejecutar topología lazy + Global MSA
    at.switch_page("ui/pages/m3_database.py").run()
    assert not at.exception, f"Module 3 switch_page failed: {at.exception}"
    assert at.session_state["mod3_topology_cache"] != {}
    _find_button(at, "Ejecutar Alineamiento Global").click().run()
    assert not at.exception, f"Module 3 MSA failed: {at.exception}"
    assert at.session_state.get("mod3_msa_result") is not None
    assert len(at.session_state["mod3_msa_result"].aligned_sequences) >= 2

    # 2. Panel 4 -> Module 1 lock sync
    at.switch_page("ui/pages/p4_mutator.py").run()
    assert not at.exception, f"Panel 4 switch_page failed: {at.exception}"
    p4_lock_widgets = [
        m for m in at.multiselect if m.key and m.key.startswith("p4_lock_multiselect_")
    ]
    assert p4_lock_widgets, "Panel 4 lock multiselect not found"
    first_opt = p4_lock_widgets[0].options[0]
    p4_lock_widgets[0].select(first_opt).run()
    assert not at.exception, f"Panel 4 lock sync failed: {at.exception}"

    # 3. Sidebar: Vaciar Pool requiere confirmación modal y soporta Deshacer (H-04)
    count_before_clear = len(at.session_state["peptide_pool"])
    _find_button(at, "Vaciar Pool").click().run()
    assert not at.exception, f"Vaciar Pool dialog open failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) == count_before_clear

    _find_button(at, "Confirmar acción").click().run()
    assert not at.exception, f"Vaciar Pool confirm failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) == 0

    _find_button(at, "Deshacer").click().run()
    assert not at.exception, f"Deshacer failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) == count_before_clear

    _find_button(at, "Vaciar Pool").click().run()
    _find_button(at, "Confirmar acción").click().run()
    assert len(at.session_state["peptide_pool"]) == 0

    # 4. Sidebar: Restaurar Controles con confirmación modal
    _find_button(at, "Restaurar Controles").click().run()
    assert not at.exception, f"Restaurar Controles dialog open failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) == 0
    _find_button(at, "Confirmar acción").click().run()
    assert not at.exception, f"Restaurar Controles confirm failed: {at.exception}"
    assert len(at.session_state["peptide_pool"]) == initial_count
    assert at.session_state["toggle_pool_Gen_0"] is True

    # 5. Sidebar: Crear Nueva Sesión Limpia
    _find_button(at, "Crear Nueva Sesión Limpia").click().run()
    assert not at.exception, f"Crear Nueva Sesión Limpia failed: {at.exception}"
    assert at.session_state["session_name_input"] == at.session_state["project_name"]

    # 6. Hidden system verification panel button
    assert at.session_state.get("show_hidden_sys_controls", False) is False
    sys_btn = _find_button(at, "Controles del Sistema: OK (5/5)")
    sys_btn.click().run()
    assert not at.exception, f"Hidden system verification toggle failed: {at.exception}"
    assert at.session_state.get("show_hidden_sys_controls") is True


def test_all_multipage_views_render_without_exceptions() -> None:
    """Smoke-test de navegación multipágina por las 8 páginas de st.navigation."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception

    for page_rel in (
        "ui/pages/m1_descriptors.py",
        "ui/pages/m2_functional.py",
        "ui/pages/m3_database.py",
        "ui/pages/p4_mutator.py",
        "ui/pages/p5_validation.py",
        "ui/pages/p6_autopilot.py",
        "ui/pages/manual.py",
        "ui/pages/p0_ingest.py",
    ):
        at.switch_page(page_rel).run()
        assert not at.exception, f"Exception rendering {page_rel}: {at.exception}"


def test_mod2_targeting_profile_disables_irrelevant_slider_and_preserves_ood_guard() -> None:
    """H-18 / H-09: El perfil terapéutico deshabilita el slider irrelevante y respeta el guard AD."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.switch_page("ui/pages/m2_functional.py").run()
    assert not at.exception

    assert at.checkbox(key="m2_exclude_ood_chk").value is True

    targeting_sb = [sb for sb in at.sidebar.selectbox if "Objetivo terapéutico" in sb.label][0]
    targeting_sb.select("AMP_FOCUSED").run()
    assert not at.exception
    assert at.slider(key="m2_min_acp_slider").disabled is True
    assert at.slider(key="m2_min_amp_slider").disabled is False

    targeting_sb = [sb for sb in at.sidebar.selectbox if "Objetivo terapéutico" in sb.label][0]
    targeting_sb.select("ACP_FOCUSED").run()
    assert not at.exception
    assert at.slider(key="m2_min_acp_slider").disabled is False
    assert at.slider(key="m2_min_amp_slider").disabled is True


def test_mod3_hotspot_handoff_updates_panel4_motor_b_target_version() -> None:
    """H-18 / H-06: Fijar un Hotspot en M3 incrementa infill_target_version y sincroniza Motor B en P4."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.switch_page("ui/pages/m3_database.py").run()
    assert not at.exception

    hotspot_btns = [btn for btn in at.button if "Fijar Punto Objetivo" in btn.label]
    assert hotspot_btns, "Expected at least one hotspot button in M3."

    hotspot_btns[0].click().run()
    assert not at.exception
    target_pt = at.session_state["infill_target_point"]
    assert isinstance(target_pt, dict) and "net_charge_ph7_4" in target_pt
    target_ver = int(at.session_state["infill_target_version"])
    assert target_ver >= 1

    at.switch_page("ui/pages/p4_mutator.py").run()
    assert not at.exception
    tx_inputs = [
        ni for ni in at.number_input if (ni.key or "").startswith("mb_tx_") and (ni.key or "").endswith(f"_{target_ver}")
    ]
    assert tx_inputs, "No se encontró el number_input mb_tx_* versionado en Motor B."
    assert abs(float(tx_inputs[0].value) - round(float(target_pt["net_charge_ph7_4"]), 2)) <= 0.05


def test_panel5_upload_pdb_requires_file_and_warns_without_crashing() -> None:
    """H-18 / H-08: En modo upload_pdb sin archivo subido, Panel 5 advierte sin hacer fallback silencioso."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.switch_page("ui/pages/p5_validation.py").run()
    assert not at.exception

    at.selectbox(key="p5_backend_3d").select("upload_pdb").run()
    assert not at.exception
    at.button(key="btn_run_p5_3d").click().run()
    assert not at.exception
    assert any(".pdb" in e.value.lower() or "archivo" in e.value.lower() for e in at.error)
    assert not at.session_state["p5_structure_3d_reports"]
