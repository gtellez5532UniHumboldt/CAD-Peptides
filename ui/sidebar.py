"""
Barra lateral global de CAD-Peptides: direccionamiento, generaciones, selección, sesiones y diagnóstico.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import streamlit as st

from src.descriptors_mod1 import records_to_dataframe
from src.functional_mod2 import TARGETING_PROFILES, apply_viability_filters_to_pool
from src.ingest_panel0 import HAS_RDKIT
from src.models import FilterConfig, PeptideRecord
from src.session_manager import fork_pool_from_selection, sanitize_session_name
from ui.sidebar_export import (
    render_report_bundle_expander,
    render_session_and_diagnostics_section,
)
from ui.state import (
    clear_selection_trackers,
    get_app_state,
    invalidate_derived_caches,
    reset_session_for_new_project,
    restore_undo_snapshot,
)

logger = logging.getLogger(__name__)


def _render_targeting_mode_section(peptide_pool: List[PeptideRecord]) -> FilterConfig:
    """Renderiza el selector de objetivo terapéutico y propaga cambios de direccionamiento."""
    st.subheader("🎯 Plan de Direccionamiento")
    cfg_sb: FilterConfig = st.session_state["filter_config"]
    mode_keys = list(TARGETING_PROFILES.keys())
    curr_mode_idx = mode_keys.index(cfg_sb.targeting_mode) if cfg_sb.targeting_mode in mode_keys else 0
    selected_targeting_mode = st.selectbox(
        "Objetivo terapéutico activo:",
        options=mode_keys,
        index=curr_mode_idx,
        format_func=lambda k: TARGETING_PROFILES[k]["label"],
        help="Adapta los pesos de deseabilidad (Derringer-Suich), los filtros del Módulo 2 y la optimización del Panel 4.",
    )
    st.caption(TARGETING_PROFILES[selected_targeting_mode]["description"])
    if selected_targeting_mode != cfg_sb.targeting_mode:
        cfg_sb.targeting_mode = selected_targeting_mode
        st.session_state["filter_config"] = cfg_sb
        apply_viability_filters_to_pool(peptide_pool, filter_cfg=cfg_sb)
        invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
        st.rerun()
    return cfg_sb


def _render_generation_filter_and_selection(
    peptide_pool: List[PeptideRecord],
    vault_db: Any,
) -> Tuple[List[PeptideRecord], List[str]]:
    """Renderiza métricas del pool, toggles por generación `Gen_#` y sincronización de selección."""
    st.subheader("📦 Pool Activo de Péptidos")
    df_pool_sidebar = records_to_dataframe(peptide_pool)
    n_viable_sb = sum(1 for r in peptide_pool if r.functional.passes_exclusion_filters)
    c_sb_m1, c_sb_m2, c_sb_m3 = st.columns(3)
    c_sb_m1.metric("Total Pool", len(peptide_pool))
    c_sb_m2.metric("Viables (M2)", f"{n_viable_sb}/{len(peptide_pool)}")
    c_sb_m3.metric("DB Vault", vault_db.count_entries())

    if df_pool_sidebar.empty:
        if st.session_state.get("selected_peptide_ids"):
            st.session_state["selected_peptide_ids"] = []
        return [], []

    generations = sorted(
        df_pool_sidebar["generation"].unique().tolist(),
        key=lambda g: int(g.split("_")[1]) if "_" in g else 0,
    )
    gen_counts = df_pool_sidebar["generation"].value_counts().to_dict()
    st.markdown("**Generaciones (`Gen_#`) y Selección para Resaltar en Gráficos:**")

    active_gens_map: Dict[str, bool] = st.session_state["active_generations"]
    selected_gens: List[str] = []
    current_sel_list = list(st.session_state.get("selected_peptide_ids", []))
    current_sel_set = set(current_sel_list)
    external_sel_changed = tuple(current_sel_list) != st.session_state.get("_sb_last_synced_sel")
    updated_sel_ids: List[str] = []
    pool_rec_by_id = {r.id: r for r in peptide_pool}
    selection_changed_in_sidebar = False

    for gen_lbl in generations:
        toggle_key = f"toggle_pool_{gen_lbl}"
        if toggle_key not in st.session_state:
            st.session_state[toggle_key] = active_gens_map.get(gen_lbl, True)
        is_on = st.toggle(f"{gen_lbl} ({gen_counts.get(gen_lbl, 0)} péptidos)", key=toggle_key)
        active_gens_map[gen_lbl] = is_on
        gen_recs = [r for r in peptide_pool if f"Gen_{r.generation}" == gen_lbl]
        gen_ids = [r.id for r in gen_recs]
        gen_id_set = set(gen_ids)
        if is_on:
            selected_gens.append(gen_lbl)
            pre_sel_gen = [rid for rid in gen_ids if rid in current_sel_set]
            wkey = f"sb_highlight_gen_{gen_lbl}"
            if external_sel_changed or wkey not in st.session_state:
                st.session_state[wkey] = pre_sel_gen
            else:
                st.session_state[wkey] = [rid for rid in st.session_state[wkey] if rid in gen_id_set]
            with st.expander(
                f"⭐ Resaltar de {gen_lbl} ({len(st.session_state[wkey])}/{len(gen_ids)})",
                expanded=False,
            ):
                chosen_gen_ids = st.multiselect(
                    f"Secuencias de {gen_lbl} a resaltar:",
                    options=gen_ids,
                    format_func=lambda rid: (
                        f"{pool_rec_by_id[rid].name} "
                        f"({pool_rec_by_id[rid].descriptors.length}aa, Q={pool_rec_by_id[rid].descriptors.net_charge_ph7_4:+.1f})"
                    ),
                    key=wkey,
                    label_visibility="collapsed",
                )
            if set(chosen_gen_ids) != set(pre_sel_gen):
                selection_changed_in_sidebar = True
            updated_sel_ids.extend(chosen_gen_ids)

    st.session_state["active_generations"] = active_gens_map
    filtered_pool = [r for r in peptide_pool if f"Gen_{r.generation}" in selected_gens]
    visible_ids_set = {r.id for r in filtered_pool}

    if selection_changed_in_sidebar:
        new_sel = [rid for rid in dict.fromkeys(updated_sel_ids) if rid in visible_ids_set]
        st.session_state["selected_peptide_ids"] = new_sel
        st.session_state["_sb_last_synced_sel"] = tuple(new_sel)
        st.rerun()
        return filtered_pool, new_sel

    pruned_sel = [rid for rid in st.session_state.get("selected_peptide_ids", []) if rid in visible_ids_set]
    if pruned_sel != st.session_state.get("selected_peptide_ids", []):
        st.session_state["selected_peptide_ids"] = pruned_sel
    selected_ids = st.session_state["selected_peptide_ids"]
    st.session_state["_sb_last_synced_sel"] = tuple(selected_ids)
    return filtered_pool, selected_ids


def _render_selected_actions_block(
    filtered_pool: List[PeptideRecord],
    selected_ids: List[str],
    cfg_sb: FilterConfig,
) -> None:
    if not selected_ids:
        return
    sel_names = [r.name for r in filtered_pool if r.id in set(selected_ids)]
    st.info(f"⭐ **{len(sel_names)} seleccionada(s):** {', '.join(sel_names[:5])}" + ("..." if len(sel_names) > 5 else ""))
    col_sel_act1, col_sel_act2 = st.columns(2)
    with col_sel_act1:
        if st.button("✖ Limpiar Selección", width="stretch", key="btn_sb_clear_sel"):
            st.session_state["selected_peptide_ids"] = []
            st.session_state["_sb_last_synced_sel"] = ()
            clear_selection_trackers()
            st.rerun()
    with col_sel_act2:
        if st.button("🗑️ Eliminar Sel.", width="stretch", key="btn_sb_delete_sel", help="Elimina del pool únicamente las secuencias marcadas"):
            st.session_state["_pending_destructive_action"] = {
                "action": "delete_selected",
                "ids": list(selected_ids),
            }
            st.rerun()

    with st.expander("🧪 Crear Nuevo Pool desde Selección", expanded=False):
        fork_proj_name = st.text_input(
            "Nombre del nuevo proyecto/pool:",
            value=f"{st.session_state['project_name']}_subset",
            key="sb_fork_proj_name",
        ).strip()
        fork_reset_gen0 = st.checkbox(
            "Reiniciar generaciones seleccionadas a Gen_0",
            value=True,
            key="sb_fork_reset_gen0",
        )
        if st.button("🚀 Crear Nuevo Pool con Seleccionadas", type="primary", width="stretch", key="btn_sb_fork_pool"):
            forked = fork_pool_from_selection(
                st.session_state["peptide_pool"],
                selected_ids,
                reset_to_gen0=fork_reset_gen0,
            )
            if forked:
                reset_session_for_new_project(
                    new_project_name=fork_proj_name or f"{st.session_state['project_name']}_subset",
                    custom_pool=forked,
                    custom_filter_cfg=cfg_sb,
                    clear_3d=False,
                )
                st.rerun()


def _render_rename_peptide_expander(
    peptide_pool: List[PeptideRecord],
    filtered_pool: List[PeptideRecord],
    selected_ids: List[str],
) -> None:
    if not filtered_pool:
        return
    with st.expander("✏️ Renombrar Secuencia de Interés", expanded=False):
        ren_by_id = {r.id: r for r in filtered_pool}
        ren_options = [r.id for r in filtered_pool]
        default_ren_idx = ren_options.index(selected_ids[0]) if (selected_ids and selected_ids[0] in ren_by_id) else 0
        ren_target_id = st.selectbox(
            "Secuencia a renombrar:",
            options=ren_options,
            index=default_ren_idx,
            format_func=lambda rid: f"{ren_by_id[rid].name} [Gen_{ren_by_id[rid].generation}]",
            key="sb_rename_target_id",
        )
        curr_ren_rec = ren_by_id[ren_target_id]
        new_pep_name = st.text_input(
            "Nuevo nombre:",
            value=curr_ren_rec.name,
            key=f"sb_rename_input_{ren_target_id}",
        ).strip()
        if st.button("💾 Guardar Nombre", width="stretch", key="btn_sb_save_rename"):
            if not new_pep_name:
                st.warning("El nombre no puede estar vacío.")
            elif any(r.name == new_pep_name and r.id != curr_ren_rec.id for r in peptide_pool):
                st.warning(f"Ya existe otro péptido llamado '{new_pep_name}'. Elige un nombre único.")
            elif new_pep_name != curr_ren_rec.name:
                curr_ren_rec.name = new_pep_name
                if curr_ren_rec.id in st.session_state.get("p5_structure_3d_reports", {}):
                    st.session_state["p5_structure_3d_reports"][curr_ren_rec.id].peptide_name = new_pep_name
                invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
                st.success(f"Renombrado a '{new_pep_name}'.")
                st.rerun()


def _render_pool_management_section(
    peptide_pool: List[PeptideRecord],
    filtered_pool: List[PeptideRecord],
    selected_ids: List[str],
    cfg_sb: FilterConfig,
) -> None:
    """Renderiza acciones sobre selección, renombrado, reinicio de proyecto, deshacer y CSV."""
    _render_selected_actions_block(filtered_pool, selected_ids, cfg_sb)
    _render_rename_peptide_expander(peptide_pool, filtered_pool, selected_ids)

    with st.expander("✨ Empezar de 0 / Nueva Sesión", expanded=False):
        new_proj_name_input = st.text_input(
            "Nombre del nuevo proyecto:",
            value="Nuevo_Proyecto_AMP",
            key="sb_new_project_name",
        ).strip()
        new_proj_mode = st.radio(
            "Estado inicial del pool:",
            options=["empty", "controls"],
            format_func=lambda m: "Vacío (0 péptidos — limpiar generaciones)" if m == "empty" else "Con controles de referencia (C0–C4)",
            index=0,
            key="sb_new_project_mode",
        )
        if st.button("✨ Crear Nueva Sesión Limpia", type="primary", width="stretch", key="btn_sb_start_fresh"):
            reset_session_for_new_project(
                new_project_name=new_proj_name_input or "Nuevo_Proyecto_AMP",
                load_controls=(new_proj_mode == "controls"),
                clear_3d=True,
            )
            st.rerun()

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("🔄 Restaurar Controles", width="stretch", key="btn_sb_restore_controls"):
            st.session_state["_pending_destructive_action"] = {"action": "restore_controls"}
            st.rerun()
    with col_sb2:
        if st.button("🗑️ Vaciar Pool", width="stretch", key="btn_sb_clear_pool"):
            st.session_state["_pending_destructive_action"] = {"action": "clear_pool"}
            st.rerun()

    undo_snap = st.session_state.get("_undo_pool_snapshot")
    if isinstance(undo_snap, dict) and st.button(
        f"↩️ Deshacer: {undo_snap.get('label', 'último cambio')}", width="stretch", key="btn_sb_undo_pool"
    ):
        if restore_undo_snapshot():
            st.rerun()

    if filtered_pool:
        df_export_sb = records_to_dataframe(filtered_pool)
        csv_bytes = df_export_sb.to_csv(index=False).encode("utf-8")
        safe_proj_csv = sanitize_session_name(st.session_state.get("project_name", "cad_peptides_pool"))
        st.download_button(
            label=f"⬇️ Exportar Pool Visible ({len(filtered_pool)} CSV)",
            data=csv_bytes,
            file_name=f"{safe_proj_csv}_pool_activo.csv",
            mime="text/csv",
            width="stretch",
        )


def render_sidebar() -> Tuple[List[PeptideRecord], List[str]]:
    """Renderiza la barra lateral y devuelve `(filtered_pool, selected_ids)`."""
    state = get_app_state()
    peptide_pool = state.peptide_pool
    vault_db = state.vault_db

    with st.sidebar:
        st.title("🧬 CAD-Peptides")
        st.caption(
            "Plataforma bioinformática modular para diseño racional de AMPs y ACPs en hélice α."
        )
        st.divider()
        cfg_sb = _render_targeting_mode_section(peptide_pool)
        st.divider()
        filtered_pool, selected_ids = _render_generation_filter_and_selection(peptide_pool, vault_db)
        _render_pool_management_section(peptide_pool, filtered_pool, selected_ids, cfg_sb)
        st.divider()
        render_report_bundle_expander(peptide_pool, filtered_pool, selected_ids, cfg_sb)
        st.divider()
        render_session_and_diagnostics_section(peptide_pool, selected_ids, cfg_sb, vault_db, HAS_RDKIT)

    state.filtered_pool = filtered_pool
    return filtered_pool, selected_ids
