"""Pruebas unitarias aisladas para el esquema tipado `AppSessionState` y `ActivePageContext`."""

from __future__ import annotations

from typing import Any, Dict

from src.models import FilterConfig, PeptideRecord
from ui.session_schema import (
    DYNAMIC_WIDGET_EXACT_KEYS,
    DYNAMIC_WIDGET_PREFIXES,
    STATE_DEFAULT_FACTORIES,
    ActivePageContext,
    AppSessionState,
    get_app_state,
)


def test_app_session_state_ensure_defaults_populates_backing_dict() -> None:
    backing: Dict[str, Any] = {}
    state = get_app_state(backing)
    state.ensure_defaults()

    for key in STATE_DEFAULT_FACTORIES:
        assert key in backing
    assert state.project_name == "Proyecto_Demo_CAD_Peptides"
    assert state.vault_version == 0
    assert state.infill_target_version == 0
    assert state.selected_peptide_ids == []
    assert state.mod3_topology_cache == {}
    assert state.p5_structure_3d_reports == {}
    assert state.show_hidden_sys_controls is False


def test_app_session_state_typed_round_trip_and_filtered_fallback() -> None:
    backing: Dict[str, Any] = {}
    state = AppSessionState(backing)
    state.ensure_defaults()

    rec = PeptideRecord(id="pep_1", name="P1", raw_sequence="GFLKAIK", canonical_sequence="GFLKAIK")
    state.peptide_pool = [rec]
    assert backing["peptide_pool"] == [rec]
    # Sin _active_filtered_pool explícito, filtered_pool cae al peptide_pool activo
    assert state.filtered_pool == [rec]

    state.filtered_pool = []
    assert backing["_active_filtered_pool"] == []
    assert state.filtered_pool == []

    cfg = FilterConfig(targeting_mode="AMP_FOCUSED", min_hc50_um=150.0)
    state.filter_config = cfg
    assert backing["filter_config"].targeting_mode == "AMP_FOCUSED"

    state.infill_target_point = {"net_charge_ph7_4": 7.5, "mu_h": 0.72}
    state.infill_target_version += 1
    assert backing["infill_target_version"] == 1
    assert backing["infill_target_point"]["mu_h"] == 0.72

    state.pending_destructive_action = {"action": "clear_pool"}
    assert backing["_pending_destructive_action"] == {"action": "clear_pool"}
    state.pending_destructive_action = None
    assert "_pending_destructive_action" not in backing


def test_dynamic_widget_keys_and_active_page_context() -> None:
    assert "toggle_pool_" in DYNAMIC_WIDGET_PREFIXES
    assert "mb_tx_" in DYNAMIC_WIDGET_PREFIXES
    assert "m2_exclude_ood_chk" in DYNAMIC_WIDGET_EXACT_KEYS
    assert "p5_bo_sel" in DYNAMIC_WIDGET_EXACT_KEYS

    backing: Dict[str, Any] = {}
    state = get_app_state(backing)
    state.ensure_defaults()
    ctx = ActivePageContext(
        monomer_dict={},
        peptide_pool=state.peptide_pool,
        filtered_pool=state.filtered_pool,
        vault_db=None,  # type: ignore[arg-type]
        selected_ids=state.selected_peptide_ids,
        filter_config=state.filter_config,
        state=state,
    )
    assert ctx.state is state
    assert ctx.filter_config.targeting_mode == "MIXED_DUAL"
