"""Esquema tipado del estado de sesión compartido (`AppSessionState`) y contexto de página."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Tuple

import streamlit as st

from src.database_mod3 import PeptideVaultDB
from src.models import FilterConfig, PeptideRecord

STATE_DEFAULT_FACTORIES: Dict[str, Callable[[], Any]] = {
    "project_name": lambda: "Proyecto_Demo_CAD_Peptides",
    "vault_version": lambda: 0,
    "infill_target_point": lambda: None,
    "infill_target_version": lambda: 0,
    "selected_peptide_ids": list,
    "active_generations": dict,
    "conformal_plm_suite": lambda: None,
    "mod3_topology_cache": dict,
    "mod3_last_knn_hits": list,
    "mod3_msa_result": lambda: None,
    "last_sync_report": lambda: None,
    "m2_last_ext_batch_summary": lambda: None,
    "p0_seed_nonce": lambda: 0,
    "p4_motor_a_results": lambda: None,
    "p4_motor_b_results": lambda: None,
    "p4_cross_cache": dict,
    "p4_last_reinject_msg": lambda: None,
    "prepared_session_json_bytes": lambda: None,
    "prepared_global_report": lambda: None,
    "p5_structure_3d_reports": dict,
    "p5_al_candidates": lambda: None,
    "p5_al_sig": lambda: None,
    "p5_bo_result": lambda: None,
    "p6_last_autopilot_result": lambda: None,
    "show_hidden_sys_controls": lambda: False,
}

DYNAMIC_WIDGET_PREFIXES: Tuple[str, ...] = (
    "toggle_pool_",
    "sb_highlight_gen_",
    "sb_rename_",
    "lock_sel_",
    "p4_lock_multiselect_",
    "chk_esm2_guide_",
    "mb_tx_",
    "mb_ty_",
    "mb_tolx_",
    "mb_toly_",
    "_prev_tbl_",
    "_prev_plt_",
)

DYNAMIC_WIDGET_EXACT_KEYS: Tuple[str, ...] = (
    "_sb_last_synced_sel",
    "_m3_knn_last_sel",
    "knn_query_id_sel",
    "mod3_msa_gens_sel",
    "mod3_msa_extra_db_sel",
    "mod3_msa_ref_sel",
    "m1_primary_pep_sel",
    "m1_secondary_pep_sel",
    "p0_trunc_parent_id",
    "seed_parent_select_id",
    "p4_seed_selector_id",
    "ma_wheel_inspect",
    "ma_reinject_multiselect",
    "mb_reinject_multiselect",
    "p5_selected_3d_ids",
    "p5_inspect_3d_id",
    "p5_bo_sel",
    "m2_min_acp_slider",
    "m2_min_amp_slider",
    "m2_max_tox_slider",
    "m2_min_hc50_slider",
    "m2_exclude_ood_chk",
)


class AppSessionState:
    """Envoltorio tipado en vivo sobre `st.session_state` o un `MutableMapping` en pruebas."""

    def __init__(self, backing: MutableMapping[str, Any]) -> None:
        self._backing = backing

    @property
    def raw(self) -> MutableMapping[str, Any]:
        return self._backing

    def ensure_defaults(self) -> None:
        for key, factory in STATE_DEFAULT_FACTORIES.items():
            if key not in self._backing:
                self._backing[key] = factory()

    @property
    def peptide_pool(self) -> List[PeptideRecord]:
        return self._backing.setdefault("peptide_pool", [])

    @peptide_pool.setter
    def peptide_pool(self, value: List[PeptideRecord]) -> None:
        self._backing["peptide_pool"] = value

    @property
    def filtered_pool(self) -> List[PeptideRecord]:
        return self._backing.get("_active_filtered_pool", self.peptide_pool)

    @filtered_pool.setter
    def filtered_pool(self, value: List[PeptideRecord]) -> None:
        self._backing["_active_filtered_pool"] = value

    @property
    def selected_peptide_ids(self) -> List[str]:
        return self._backing.setdefault("selected_peptide_ids", [])

    @selected_peptide_ids.setter
    def selected_peptide_ids(self, value: List[str]) -> None:
        self._backing["selected_peptide_ids"] = value

    @property
    def filter_config(self) -> FilterConfig:
        if "filter_config" not in self._backing:
            self._backing["filter_config"] = FilterConfig()
        return self._backing["filter_config"]

    @filter_config.setter
    def filter_config(self, value: FilterConfig) -> None:
        self._backing["filter_config"] = value

    @property
    def monomer_dict(self) -> Dict[str, dict]:
        return self._backing.setdefault("monomer_dict", {})

    @monomer_dict.setter
    def monomer_dict(self, value: Dict[str, dict]) -> None:
        self._backing["monomer_dict"] = value

    @property
    def vault_db(self) -> Optional[PeptideVaultDB]:
        return self._backing.get("vault_db")

    @vault_db.setter
    def vault_db(self, value: Optional[PeptideVaultDB]) -> None:
        self._backing["vault_db"] = value

    @property
    def vault_version(self) -> int:
        return int(self._backing.get("vault_version", 0))

    @vault_version.setter
    def vault_version(self, value: int) -> None:
        self._backing["vault_version"] = int(value)

    @property
    def project_name(self) -> str:
        return str(self._backing.get("project_name", "Proyecto_Demo_CAD_Peptides"))

    @project_name.setter
    def project_name(self, value: str) -> None:
        self._backing["project_name"] = str(value)

    @property
    def pool_initialized(self) -> bool:
        return bool(self._backing.get("pool_initialized", False))

    @pool_initialized.setter
    def pool_initialized(self, value: bool) -> None:
        self._backing["pool_initialized"] = bool(value)

    @property
    def active_generations(self) -> Dict[str, bool]:
        return self._backing.setdefault("active_generations", {})

    @active_generations.setter
    def active_generations(self, value: Dict[str, bool]) -> None:
        self._backing["active_generations"] = value

    @property
    def infill_target_point(self) -> Optional[Dict[str, float]]:
        return self._backing.get("infill_target_point")

    @infill_target_point.setter
    def infill_target_point(self, value: Optional[Dict[str, float]]) -> None:
        self._backing["infill_target_point"] = value

    @property
    def infill_target_version(self) -> int:
        return int(self._backing.get("infill_target_version", 0))

    @infill_target_version.setter
    def infill_target_version(self, value: int) -> None:
        self._backing["infill_target_version"] = int(value)

    @property
    def conformal_plm_suite(self) -> Optional[Any]:
        return self._backing.get("conformal_plm_suite")

    @conformal_plm_suite.setter
    def conformal_plm_suite(self, value: Optional[Any]) -> None:
        self._backing["conformal_plm_suite"] = value

    @property
    def mod3_topology_cache(self) -> Dict[str, Any]:
        return self._backing.setdefault("mod3_topology_cache", {})

    @mod3_topology_cache.setter
    def mod3_topology_cache(self, value: Dict[str, Any]) -> None:
        self._backing["mod3_topology_cache"] = value

    @property
    def mod3_last_knn_hits(self) -> List[Any]:
        return self._backing.setdefault("mod3_last_knn_hits", [])

    @mod3_last_knn_hits.setter
    def mod3_last_knn_hits(self, value: List[Any]) -> None:
        self._backing["mod3_last_knn_hits"] = value

    @property
    def mod3_msa_result(self) -> Optional[Any]:
        return self._backing.get("mod3_msa_result")

    @mod3_msa_result.setter
    def mod3_msa_result(self, value: Optional[Any]) -> None:
        self._backing["mod3_msa_result"] = value

    @property
    def last_sync_report(self) -> Optional[Any]:
        return self._backing.get("last_sync_report")

    @last_sync_report.setter
    def last_sync_report(self, value: Optional[Any]) -> None:
        self._backing["last_sync_report"] = value

    @property
    def m2_last_ext_batch_summary(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("m2_last_ext_batch_summary")

    @m2_last_ext_batch_summary.setter
    def m2_last_ext_batch_summary(self, value: Optional[Dict[str, Any]]) -> None:
        self._backing["m2_last_ext_batch_summary"] = value

    @property
    def p0_seed_nonce(self) -> int:
        return int(self._backing.get("p0_seed_nonce", 0))

    @p0_seed_nonce.setter
    def p0_seed_nonce(self, value: int) -> None:
        self._backing["p0_seed_nonce"] = int(value)

    @property
    def p4_motor_a_results(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("p4_motor_a_results")

    @p4_motor_a_results.setter
    def p4_motor_a_results(self, value: Optional[Dict[str, Any]]) -> None:
        self._backing["p4_motor_a_results"] = value

    @property
    def p4_motor_b_results(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("p4_motor_b_results")

    @p4_motor_b_results.setter
    def p4_motor_b_results(self, value: Optional[Dict[str, Any]]) -> None:
        self._backing["p4_motor_b_results"] = value

    @property
    def p4_cross_cache(self) -> Dict[str, Any]:
        return self._backing.setdefault("p4_cross_cache", {})

    @p4_cross_cache.setter
    def p4_cross_cache(self, value: Dict[str, Any]) -> None:
        self._backing["p4_cross_cache"] = value

    @property
    def p4_last_reinject_msg(self) -> Optional[str]:
        return self._backing.get("p4_last_reinject_msg")

    @p4_last_reinject_msg.setter
    def p4_last_reinject_msg(self, value: Optional[str]) -> None:
        self._backing["p4_last_reinject_msg"] = value

    @property
    def p5_structure_3d_reports(self) -> Dict[str, Any]:
        return self._backing.setdefault("p5_structure_3d_reports", {})

    @p5_structure_3d_reports.setter
    def p5_structure_3d_reports(self, value: Dict[str, Any]) -> None:
        self._backing["p5_structure_3d_reports"] = value

    @property
    def p5_al_candidates(self) -> Optional[List[Any]]:
        return self._backing.get("p5_al_candidates")

    @p5_al_candidates.setter
    def p5_al_candidates(self, value: Optional[List[Any]]) -> None:
        self._backing["p5_al_candidates"] = value

    @property
    def p5_al_sig(self) -> Optional[Tuple[Any, ...]]:
        return self._backing.get("p5_al_sig")

    @p5_al_sig.setter
    def p5_al_sig(self, value: Optional[Tuple[Any, ...]]) -> None:
        self._backing["p5_al_sig"] = value

    @property
    def p5_bo_result(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("p5_bo_result")

    @p5_bo_result.setter
    def p5_bo_result(self, value: Optional[Dict[str, Any]]) -> None:
        self._backing["p5_bo_result"] = value

    @property
    def p6_last_autopilot_result(self) -> Optional[Any]:
        return self._backing.get("p6_last_autopilot_result")

    @p6_last_autopilot_result.setter
    def p6_last_autopilot_result(self, value: Optional[Any]) -> None:
        self._backing["p6_last_autopilot_result"] = value

    @property
    def prepared_session_json_bytes(self) -> Optional[bytes]:
        return self._backing.get("prepared_session_json_bytes")

    @prepared_session_json_bytes.setter
    def prepared_session_json_bytes(self, value: Optional[bytes]) -> None:
        self._backing["prepared_session_json_bytes"] = value

    @property
    def prepared_global_report(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("prepared_global_report")

    @prepared_global_report.setter
    def prepared_global_report(self, value: Optional[Dict[str, Any]]) -> None:
        self._backing["prepared_global_report"] = value

    @property
    def show_hidden_sys_controls(self) -> bool:
        return bool(self._backing.get("show_hidden_sys_controls", False))

    @show_hidden_sys_controls.setter
    def show_hidden_sys_controls(self, value: bool) -> None:
        self._backing["show_hidden_sys_controls"] = bool(value)

    @property
    def pending_destructive_action(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("_pending_destructive_action")

    @pending_destructive_action.setter
    def pending_destructive_action(self, value: Optional[Dict[str, Any]]) -> None:
        if value is None:
            self._backing.pop("_pending_destructive_action", None)
        else:
            self._backing["_pending_destructive_action"] = value

    @property
    def undo_pool_snapshot(self) -> Optional[Dict[str, Any]]:
        return self._backing.get("_undo_pool_snapshot")

    @undo_pool_snapshot.setter
    def undo_pool_snapshot(self, value: Optional[Dict[str, Any]]) -> None:
        if value is None:
            self._backing.pop("_undo_pool_snapshot", None)
        else:
            self._backing["_undo_pool_snapshot"] = value


def get_app_state(backing: Optional[MutableMapping[str, Any]] = None) -> AppSessionState:
    """Devuelve la vista tipada sobre `st.session_state` (o un dict en pruebas unitarias)."""
    return AppSessionState(backing if backing is not None else st.session_state)


@dataclass
class ActivePageContext:
    """Contexto tipado compartido para las páginas de UI."""

    monomer_dict: Dict[str, dict]
    peptide_pool: List[PeptideRecord]
    filtered_pool: List[PeptideRecord]
    vault_db: PeptideVaultDB
    selected_ids: List[str]
    filter_config: FilterConfig
    state: AppSessionState
