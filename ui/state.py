"""
Gestión centralizada de estado de sesión, cachés derivados y diálogos de seguridad (`ui/state.py`).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from src.database_mod3 import PeptideVaultDB
from src.embeddings_plm import DEFAULT_ESM2_MODEL_ID, PLMEmbeddingEngine, get_default_plm_engine
from src.functional_mod2 import apply_viability_filters_to_pool
from src.ingest_panel0 import (
    get_reference_control_records,
    load_monomer_dictionary,
    verify_system_controls,
)
from src.models import FilterConfig, PeptideRecord
from src.session_manager import delete_peptides_from_pool
from src.structure_3d import LocalESMFoldEngine, get_default_local_esmfold_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def get_cached_monomer_dict() -> Dict[str, dict]:
    return load_monomer_dictionary()


@st.cache_data(show_spinner=False)
def get_cached_system_control_check() -> Dict[str, Any]:
    return verify_system_controls(monomer_dict=get_cached_monomer_dict())


@st.cache_resource
def get_cached_vault_db() -> PeptideVaultDB:
    vault = PeptideVaultDB()
    vault.ensure_populated()
    return vault


@st.cache_resource
def get_cached_plm_engine() -> PLMEmbeddingEngine:
    return get_default_plm_engine(model_id=DEFAULT_ESM2_MODEL_ID)


@st.cache_resource
def get_cached_local_esmfold_engine() -> LocalESMFoldEngine:
    return get_default_local_esmfold_engine(prefer_cuda=True)


@st.cache_data(ttl=120, show_spinner=False)
def load_vault_df_cached(vault_version: int) -> pd.DataFrame:
    _ = vault_version
    return get_cached_vault_db().load_dataframe()


def clear_selection_trackers() -> None:
    """Limpia los trackers internos de filas/puntos para permitir re-seleccionar el mismo ítem."""
    for k in list(st.session_state.keys()):
        if k.startswith("_prev_tbl_") or k.startswith("_prev_plt_"):
            st.session_state.pop(k, None)


def update_selected_peptide_ids(
    new_ids: Sequence[str],
    source_tracker_key: Optional[str] = None,
    allow_clear: bool = True,
    trigger_rerun: bool = True,
    st_mod: Any = None,
) -> bool:
    """
    Sincroniza `selected_peptide_ids` de forma centralizada y atómica.
    Actualiza `source_tracker_key` si se proveyó, evita `st.rerun()` cuando no hay
    cambio real y retorna `True` si modificó la selección global.
    """
    mod = st_mod if st_mod is not None else st
    normalized = list(dict.fromkeys(str(x) for x in new_ids if x is not None and str(x) != ""))

    prev_ids: List[str] = []
    if source_tracker_key is not None:
        prev_ids = list(mod.session_state.get(source_tracker_key, []))
        if normalized == prev_ids:
            return False
        mod.session_state[source_tracker_key] = normalized

    current_sel = list(mod.session_state.get("selected_peptide_ids", []))
    changed = False
    if normalized:
        if normalized != current_sel:
            mod.session_state["selected_peptide_ids"] = normalized
            changed = True
    elif allow_clear and (prev_ids or source_tracker_key is None) and current_sel:
        mod.session_state["selected_peptide_ids"] = []
        changed = True

    if changed and trigger_rerun:
        mod.rerun()
    return changed


def invalidate_derived_caches(
    clear_3d: bool = False,
    keep_3d_ids: Optional[Sequence[str]] = None,
) -> None:
    """
    Invalida todos los cachés analíticos derivados tras cualquier mutación del pool
    (ingesta, renombrado, borrado, depuración, reinyección o cambio de sesión).
    """
    st.session_state["mod3_topology_cache"] = {}
    st.session_state["mod3_last_knn_hits"] = []
    st.session_state["mod3_msa_result"] = None
    st.session_state["p4_motor_a_results"] = None
    st.session_state["p4_motor_b_results"] = None
    st.session_state["p4_cross_cache"] = {}
    st.session_state["p5_al_candidates"] = None
    st.session_state["p5_bo_result"] = None
    st.session_state["prepared_session_json_bytes"] = None
    st.session_state["prepared_global_report"] = None
    if clear_3d:
        st.session_state["p5_structure_3d_reports"] = {}
    elif keep_3d_ids is not None:
        keep_set = set(keep_3d_ids)
        curr_3d = st.session_state.get("p5_structure_3d_reports", {})
        st.session_state["p5_structure_3d_reports"] = {
            rid: rep for rid, rep in curr_3d.items() if rid in keep_set
        }


def ensure_generation_active(gen_num: int) -> None:
    """Garantiza que el toggle de la generación `Gen_<gen_num>` quede encendido al añadir péptidos."""
    gen_lbl = f"Gen_{int(gen_num)}"
    active_map = st.session_state.setdefault("active_generations", {})
    active_map[gen_lbl] = True
    pending = set(st.session_state.get("_pending_enable_gens", []))
    pending.add(gen_lbl)
    st.session_state["_pending_enable_gens"] = pending


def apply_pending_widget_updates() -> None:
    """
    Aplica mutaciones diferidas sobre claves de widgets ANTES de instanciar cualquier
    componente en el rerun actual, evitando `StreamlitWidgetAlreadyInstantiatedError`.
    """
    if st.session_state.pop("_pending_purge_widgets", False):
        purge_dynamic_widget_keys()

    pending_session_name = st.session_state.pop("_pending_session_name_sync", None)
    if pending_session_name is not None:
        st.session_state["session_name_input"] = pending_session_name

    pending_gens = st.session_state.pop("_pending_enable_gens", None)
    if pending_gens:
        for gen_lbl in pending_gens:
            st.session_state[f"toggle_pool_{gen_lbl}"] = True

    pending_lock_sync = st.session_state.pop("_pending_lock_sync_ids", None)
    if pending_lock_sync:
        for pid in pending_lock_sync:
            st.session_state.pop(f"lock_sel_{pid}", None)
            st.session_state.pop(f"p4_lock_multiselect_{pid}", None)


def purge_dynamic_widget_keys() -> None:
    """Elimina claves de widgets dinámicos al cargar/reiniciar una sesión para evitar fugas."""
    prefixes = (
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
    exact_keys = (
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
    for k in list(st.session_state.keys()):
        if k.startswith(prefixes) or k in exact_keys:
            st.session_state.pop(k, None)


def set_infill_target_point(target_dict: Optional[Dict[str, float]]) -> None:
    """Actualiza la diana (X*, Y*) e incrementa la versión para refrescar widgets de Motor B."""
    st.session_state["infill_target_point"] = dict(target_dict) if target_dict else None
    st.session_state["infill_target_version"] = int(st.session_state.get("infill_target_version", 0)) + 1


def reset_session_for_new_project(
    new_project_name: str,
    load_controls: bool = False,
    custom_pool: Optional[List[PeptideRecord]] = None,
    custom_filter_cfg: Optional[FilterConfig] = None,
    custom_active_gens: Optional[Dict[str, bool]] = None,
    custom_selected_ids: Optional[List[str]] = None,
    custom_infill_target: Optional[Dict[str, float]] = None,
    clear_3d: bool = True,
) -> None:
    """
    Reinicia limpiamente el proyecto/sesión (Empezar de 0, Cargar Sesión o Nuevo Pool),
    purgando generaciones previas, cachés derivados y widgets dinámicos sin tocar `vault_db`.
    """
    clean_name = (new_project_name or "nuevo_proyecto").strip() or "nuevo_proyecto"
    mon_dict = st.session_state.get("monomer_dict") or get_cached_monomer_dict()

    if custom_pool is not None:
        new_pool = list(custom_pool)
    elif load_controls:
        new_pool = get_reference_control_records(monomer_dict=mon_dict)
    else:
        new_pool = []

    new_cfg = custom_filter_cfg or FilterConfig(
        min_acp_score=2.5,
        min_amp_prob=0.75,
        max_tox_hemo_sum=0.7,
        min_hc50_um=120.0,
        targeting_mode="MIXED_DUAL",
    )
    if new_pool:
        apply_viability_filters_to_pool(new_pool, filter_cfg=new_cfg)

    st.session_state["pool_initialized"] = True
    st.session_state["project_name"] = clean_name
    st.session_state["peptide_pool"] = new_pool
    st.session_state["filter_config"] = new_cfg
    st.session_state["active_generations"] = (
        dict(custom_active_gens)
        if custom_active_gens is not None
        else {f"Gen_{r.generation}": True for r in new_pool}
    )
    st.session_state["selected_peptide_ids"] = list(custom_selected_ids or [])
    set_infill_target_point(custom_infill_target)
    st.session_state["_pending_purge_widgets"] = True
    st.session_state["_pending_session_name_sync"] = clean_name
    st.session_state.pop("_pending_enable_gens", None)
    st.session_state.pop("_pending_lock_sync_ids", None)
    st.session_state.pop("p4_last_reinject_msg", None)
    invalidate_derived_caches(
        clear_3d=clear_3d,
        keep_3d_ids=None if clear_3d else [r.id for r in new_pool],
    )


def capture_undo_snapshot(action_label: str) -> None:
    """Guarda una instantánea profunda del pool activo antes de una acción destructiva."""
    st.session_state["_undo_pool_snapshot"] = {
        "label": action_label,
        "peptide_pool": copy.deepcopy(st.session_state.get("peptide_pool", [])),
        "selected_peptide_ids": list(st.session_state.get("selected_peptide_ids", [])),
        "active_generations": dict(st.session_state.get("active_generations", {})),
        "project_name": str(st.session_state.get("project_name", "Proyecto_Demo_CAD_Peptides")),
        "filter_config": copy.deepcopy(st.session_state.get("filter_config")),
    }


def restore_undo_snapshot() -> bool:
    """Restaura la instantánea previa del pool y limpia los trackers de widgets."""
    snap = st.session_state.pop("_undo_pool_snapshot", None)
    if not isinstance(snap, dict):
        return False
    restored_pool = list(snap.get("peptide_pool") or [])
    st.session_state["peptide_pool"] = restored_pool
    st.session_state["selected_peptide_ids"] = list(snap.get("selected_peptide_ids") or [])
    st.session_state["active_generations"] = dict(snap.get("active_generations") or {})
    st.session_state["project_name"] = str(snap.get("project_name") or st.session_state.get("project_name", ""))
    if snap.get("filter_config") is not None:
        st.session_state["filter_config"] = snap["filter_config"]
    st.session_state["_pending_purge_widgets"] = True
    st.session_state["_pending_session_name_sync"] = st.session_state["project_name"]
    clear_selection_trackers()
    invalidate_derived_caches(keep_3d_ids=[r.id for r in restored_pool])
    return True


def clear_pending_destructive_action() -> None:
    st.session_state.pop("_pending_destructive_action", None)


def execute_destructive_action(pending: Dict[str, Any]) -> None:
    """Ejecuta la acción destructiva confirmada dejando respaldo para deshacer."""
    action = str(pending.get("action", ""))
    curr_pool: List[PeptideRecord] = list(st.session_state.get("peptide_pool", []))
    curr_cfg: FilterConfig = st.session_state["filter_config"]

    if action == "delete_selected":
        target_ids = list(pending.get("ids") or st.session_state.get("selected_peptide_ids", []))
        capture_undo_snapshot(f"Eliminar {len(target_ids)} seleccionada(s)")
        kept_pool, n_del = delete_peptides_from_pool(curr_pool, target_ids)
        if n_del > 0:
            st.session_state["peptide_pool"] = kept_pool
            st.session_state["selected_peptide_ids"] = []
            st.session_state["_sb_last_synced_sel"] = ()
            clear_selection_trackers()
            invalidate_derived_caches(keep_3d_ids=[r.id for r in kept_pool])
    elif action == "restore_controls":
        capture_undo_snapshot("Restaurar controles")
        reset_session_for_new_project(
            new_project_name=st.session_state.get("project_name", "Proyecto_Demo_CAD_Peptides"),
            load_controls=True,
            custom_filter_cfg=curr_cfg,
            clear_3d=True,
        )
    elif action == "clear_pool":
        capture_undo_snapshot(f"Vaciar pool ({len(curr_pool)})")
        reset_session_for_new_project(
            new_project_name=st.session_state.get("project_name", "Proyecto_Vacio"),
            load_controls=False,
            custom_filter_cfg=curr_cfg,
            clear_3d=True,
        )
    elif action == "prune_non_viable":
        all_viable = [r for r in curr_pool if r.functional.passes_exclusion_filters]
        if all_viable:
            n_removed = len(curr_pool) - len(all_viable)
            capture_undo_snapshot(f"Depurar pool (-{n_removed})")
            st.session_state["peptide_pool"] = all_viable
            st.session_state["selected_peptide_ids"] = [
                rid for rid in st.session_state.get("selected_peptide_ids", [])
                if rid in {r.id for r in all_viable}
            ]
            clear_selection_trackers()
            invalidate_derived_caches(keep_3d_ids=[r.id for r in all_viable])


@st.dialog("Confirmar acción sobre el pool", on_dismiss=clear_pending_destructive_action)
def render_destructive_action_dialog() -> None:
    pending = st.session_state.get("_pending_destructive_action")
    if not isinstance(pending, dict):
        return
    action = str(pending.get("action", ""))
    pool_now: List[PeptideRecord] = st.session_state.get("peptide_pool", [])
    n_gens = len({r.generation for r in pool_now})

    if action == "delete_selected":
        n_sel = len(pending.get("ids") or st.session_state.get("selected_peptide_ids", []))
        st.warning(f"Se eliminarán **{n_sel} secuencia(s)** del pool activo ({len(pool_now)} totales).")
    elif action == "restore_controls":
        st.warning(
            f"Se reemplazará el pool actual (**{len(pool_now)} péptidos** en **{n_gens} generación(es)**) "
            "por los controles de referencia C0–C4."
        )
    elif action == "clear_pool":
        st.warning(
            f"Se vaciará completamente el pool activo (**{len(pool_now)} péptidos** en **{n_gens} generación(es)**)."
        )
    elif action == "prune_non_viable":
        n_viable = sum(1 for r in pool_now if r.functional.passes_exclusion_filters)
        n_drop = len(pool_now) - n_viable
        st.warning(
            f"Se eliminarán **{n_drop} péptido(s) excluidos** y se conservarán únicamente **{n_viable} viable(s)**."
        )

    st.caption("Podrás revertir esta acción inmediatamente desde el botón Deshacer en la barra lateral.")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("✅ Confirmar acción", type="primary", width="stretch", key="btn_dlg_confirm_destructive"):
            execute_destructive_action(pending)
            clear_pending_destructive_action()
            st.rerun()
    with col_d2:
        if st.button("Cancelar", width="stretch", key="btn_dlg_cancel_destructive"):
            clear_pending_destructive_action()
            st.rerun()


def init_session_state() -> None:
    """Inicializa el pool activo, bóveda analítica, selección sincronizada y controles de sesión."""
    if "monomer_dict" not in st.session_state:
        st.session_state["monomer_dict"] = get_cached_monomer_dict()
    if "filter_config" not in st.session_state:
        st.session_state["filter_config"] = FilterConfig(
            min_acp_score=2.5,
            min_amp_prob=0.75,
            max_tox_hemo_sum=0.7,
            min_hc50_um=120.0,
            targeting_mode="MIXED_DUAL",
        )
    if "project_name" not in st.session_state:
        st.session_state["project_name"] = "Proyecto_Demo_CAD_Peptides"
    if not st.session_state.get("pool_initialized", False):
        st.session_state["peptide_pool"] = get_reference_control_records(
            monomer_dict=st.session_state["monomer_dict"]
        )
        st.session_state["pool_initialized"] = True
    elif "peptide_pool" not in st.session_state:
        st.session_state["peptide_pool"] = []
    if "vault_db" not in st.session_state:
        st.session_state["vault_db"] = get_cached_vault_db()
    if "vault_version" not in st.session_state:
        st.session_state["vault_version"] = 0
    if "infill_target_point" not in st.session_state:
        st.session_state["infill_target_point"] = None
    if "infill_target_version" not in st.session_state:
        st.session_state["infill_target_version"] = 0
    if "selected_peptide_ids" not in st.session_state:
        st.session_state["selected_peptide_ids"] = []
    if "active_generations" not in st.session_state:
        st.session_state["active_generations"] = {}
    if "p4_motor_a_results" not in st.session_state:
        st.session_state["p4_motor_a_results"] = None
    if "p4_motor_b_results" not in st.session_state:
        st.session_state["p4_motor_b_results"] = None
    if "p4_cross_cache" not in st.session_state:
        st.session_state["p4_cross_cache"] = {}
    if "mod3_topology_cache" not in st.session_state:
        st.session_state["mod3_topology_cache"] = {}
    if "mod3_last_knn_hits" not in st.session_state:
        st.session_state["mod3_last_knn_hits"] = []
    if "prepared_session_json_bytes" not in st.session_state:
        st.session_state["prepared_session_json_bytes"] = None
    if "prepared_global_report" not in st.session_state:
        st.session_state["prepared_global_report"] = None
    if "p5_structure_3d_reports" not in st.session_state:
        st.session_state["p5_structure_3d_reports"] = {}
    if "p5_al_candidates" not in st.session_state:
        st.session_state["p5_al_candidates"] = None
    if "p5_bo_result" not in st.session_state:
        st.session_state["p5_bo_result"] = None


def get_active_context() -> Tuple[Dict[str, dict], List[PeptideRecord], List[PeptideRecord], PeptideVaultDB, List[str]]:
    """Devuelve el contexto compartido para cualquier página (`monomer_dict`, `peptide_pool`, `filtered_pool`, `vault_db`, `selected_ids`)."""
    monomer_dict: Dict[str, dict] = st.session_state["monomer_dict"]
    peptide_pool: List[PeptideRecord] = st.session_state["peptide_pool"]
    filtered_pool: List[PeptideRecord] = st.session_state.get("_active_filtered_pool", peptide_pool)
    vault_db: PeptideVaultDB = st.session_state["vault_db"]
    selected_ids: List[str] = st.session_state.get("selected_peptide_ids", [])
    return monomer_dict, peptide_pool, filtered_pool, vault_db, selected_ids
