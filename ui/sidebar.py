"""
Barra lateral global de CAD-Peptides: direccionamiento, generaciones, selección, sesiones y diagnóstico.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.active_learning import DEFAULT_WETLAB_DB_PATH, WetLabAssayLog, summarize_wetlab_by_peptide
from src.descriptors_mod1 import records_to_dataframe
from src.functional_mod2 import TARGETING_PROFILES, apply_viability_filters_to_pool
from src.ingest_panel0 import HAS_RDKIT
from src.models import FilterConfig, PeptideRecord
from src.report_exporter import HAS_REPORTLAB, build_global_report_bundle
from src.session_manager import (
    deserialize_session_state,
    fork_pool_from_selection,
    list_saved_sessions,
    load_session_from_file,
    sanitize_session_name,
    save_session_to_file,
    serialize_session_state,
)
from ui.components import style_numeric_dataframe
from ui.state import (
    clear_selection_trackers,
    get_cached_system_control_check,
    invalidate_derived_caches,
    reset_session_for_new_project,
    restore_undo_snapshot,
)


def render_sidebar() -> Tuple[List[PeptideRecord], List[str]]:
    """Renderiza la barra lateral y devuelve `(filtered_pool, selected_ids)`."""
    peptide_pool: List[PeptideRecord] = st.session_state["peptide_pool"]
    vault_db = st.session_state["vault_db"]
    selected_ids: List[str] = st.session_state["selected_peptide_ids"]

    with st.sidebar:
        st.title("🧬 CAD-Peptides")
        st.caption(
            "Plataforma bioinformática modular para diseño racional de AMPs y ACPs en hélice α."
        )
        st.divider()

        # 1. Plan de Direccionamiento por Actividad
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

        st.divider()

        # 2. Pool Activo y Toggles Individuales por Gen_#
        st.subheader("📦 Pool Activo de Péptidos")
        df_pool_sidebar = records_to_dataframe(peptide_pool)
        n_viable_sb = sum(1 for r in peptide_pool if r.functional.passes_exclusion_filters)
        c_sb_m1, c_sb_m2, c_sb_m3 = st.columns(3)
        c_sb_m1.metric("Total Pool", len(peptide_pool))
        c_sb_m2.metric("Viables (M2)", f"{n_viable_sb}/{len(peptide_pool)}")
        c_sb_m3.metric("DB Vault", vault_db.count_entries())

        if not df_pool_sidebar.empty:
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
                is_on = st.toggle(
                    f"{gen_lbl} ({gen_counts.get(gen_lbl, 0)} péptidos)",
                    key=toggle_key,
                )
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
            filtered_pool = [
                r for r in peptide_pool if f"Gen_{r.generation}" in selected_gens
            ]
            visible_ids_set = {r.id for r in filtered_pool}
            if selection_changed_in_sidebar:
                new_sel = [rid for rid in dict.fromkeys(updated_sel_ids) if rid in visible_ids_set]
                st.session_state["selected_peptide_ids"] = new_sel
                st.session_state["_sb_last_synced_sel"] = tuple(new_sel)
                selected_ids = new_sel
                st.rerun()
            else:
                pruned_sel = [rid for rid in st.session_state.get("selected_peptide_ids", []) if rid in visible_ids_set]
                if pruned_sel != st.session_state.get("selected_peptide_ids", []):
                    st.session_state["selected_peptide_ids"] = pruned_sel
                selected_ids = st.session_state["selected_peptide_ids"]
                st.session_state["_sb_last_synced_sel"] = tuple(selected_ids)
        else:
            filtered_pool = []
            if st.session_state.get("selected_peptide_ids"):
                st.session_state["selected_peptide_ids"] = []
                selected_ids = []

        # 3. Indicador de Selección, Gestión de Pool y Renombrado
        if selected_ids:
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

        if filtered_pool:
            with st.expander("✏️ Renombrar Secuencia de Interés", expanded=False):
                ren_by_id = {r.id: r for r in filtered_pool}
                ren_options = [r.id for r in filtered_pool]
                default_ren_idx = 0
                if selected_ids and selected_ids[0] in ren_by_id:
                    default_ren_idx = ren_options.index(selected_ids[0])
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

        # Empezar de 0 / Nueva Sesión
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
        if isinstance(undo_snap, dict):
            if st.button(f"↩️ Deshacer: {undo_snap.get('label', 'último cambio')}", width="stretch", key="btn_sb_undo_pool"):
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

        st.divider()

        # 4. Reporte Global (Informe PDF + Paquete Comprimido ZIP)
        with st.expander("📦 Reporte Global (PDF + ZIP)", expanded=False):
            if not peptide_pool:
                st.caption("Añade péptidos al pool para generar el reporte global.")
            else:
                rep_scope = st.radio(
                    "Alcance del reporte:",
                    options=["filtered", "selected", "all"],
                    format_func=lambda s: {
                        "filtered": f"Pool activo visible ({len(filtered_pool)})",
                        "selected": f"Solo seleccionadas ⭐ ({len(selected_ids)})",
                        "all": f"Pool completo ({len(peptide_pool)})",
                    }[s],
                    index=0,
                    key="sb_report_scope",
                )
                rep_include_html = st.checkbox(
                    "Incluir copias HTML interactivas por panel (`paneles_html/` offline con `plotly.min.js`) y gráficos",
                    value=True,
                    key="sb_report_inc_html",
                )
                if st.button("📄 Generar Reporte PDF y Paquete .ZIP", type="primary", width="stretch", key="btn_gen_global_report"):
                    if rep_scope == "selected":
                        target_recs = [r for r in filtered_pool if r.id in set(selected_ids)]
                    elif rep_scope == "all":
                        target_recs = list(peptide_pool)
                    else:
                        target_recs = list(filtered_pool)

                    if not target_recs:
                        st.warning("No hay péptidos en el alcance seleccionado para generar el reporte.")
                    elif not HAS_REPORTLAB:
                        st.error("`reportlab` no está instalado en este entorno Python.")
                    else:
                        wl_sum_df = None
                        if DEFAULT_WETLAB_DB_PATH.exists():
                            try:
                                wl_raw = WetLabAssayLog().load_dataframe()
                                if not wl_raw.empty:
                                    wl_sum_df = summarize_wetlab_by_peptide(wl_raw)
                            except Exception:
                                wl_sum_df = None
                        with st.spinner("Generando informe PDF, copias HTML offline por panel, tablas CSV y modelos 3D (.zip)..."):
                            pdf_b, zip_b, rep_manifest = build_global_report_bundle(
                                project_name=st.session_state["project_name"],
                                records=target_recs,
                                filter_cfg=cfg_sb,
                                active_generations=st.session_state.get("active_generations", {}),
                                selected_ids=selected_ids,
                                infill_target_point=st.session_state.get("infill_target_point"),
                                topology_cache=st.session_state.get("mod3_topology_cache"),
                                knn_hits=st.session_state.get("mod3_last_knn_hits"),
                                motor_a_state=st.session_state.get("p4_motor_a_results"),
                                motor_b_state=st.session_state.get("p4_motor_b_results"),
                                structure_reports=st.session_state.get("p5_structure_3d_reports"),
                                al_candidates=st.session_state.get("p5_al_candidates"),
                                wetlab_summary_df=wl_sum_df,
                                msa_result=st.session_state.get("mod3_msa_result"),
                                include_interactive_html=rep_include_html,
                                include_panel_html=rep_include_html,
                            )
                        st.session_state["prepared_global_report"] = {
                            "project_slug": sanitize_session_name(st.session_state["project_name"]),
                            "pdf_bytes": pdf_b,
                            "zip_bytes": zip_b,
                            "manifest": rep_manifest,
                        }
                        st.success(
                            f"Reporte listo: {rep_manifest['n_peptides']} péptidos, "
                            f"{rep_manifest['n_models_3d']} modelos 3D, {rep_manifest['files_count']} archivos en ZIP."
                        )

                prep_rep = st.session_state.get("prepared_global_report")
                if prep_rep:
                    slug = prep_rep["project_slug"]
                    col_dl1, col_dl2 = st.columns(2)
                    with col_dl1:
                        st.download_button(
                            label="⬇️ Informe .PDF",
                            data=prep_rep["pdf_bytes"],
                            file_name=f"informe_global_{slug}.pdf",
                            mime="application/pdf",
                            width="stretch",
                            key="dl_global_pdf",
                        )
                    with col_dl2:
                        st.download_button(
                            label="⬇️ Paquete .ZIP",
                            data=prep_rep["zip_bytes"],
                            file_name=f"paquete_global_{slug}.zip",
                            mime="application/zip",
                            width="stretch",
                            key="dl_global_zip",
                        )

        st.divider()

        # 5. Guardar y Cargar Sesiones (.json en data/sessions/)
        with st.expander("💾 Guardar / Cargar Sesión", expanded=False):
            st.caption(
                "Incluye: pool, NNAAs, bloqueos manuales, resúmenes 3D, filtros, selección y diana (X*,Y*). "
                "Los mapas UMAP/KDE, corridas Motor A/B, MSA y .pdb completos se recalculan bajo demanda."
            )
            if "session_name_input" not in st.session_state:
                st.session_state["session_name_input"] = st.session_state["project_name"]
            session_name_input = st.text_input(
                "Nombre del proyecto / sesión:",
                key="session_name_input",
            ).strip() or st.session_state["project_name"]
            if session_name_input != st.session_state["project_name"]:
                st.session_state["project_name"] = session_name_input

            col_ses1, col_ses2 = st.columns(2)
            with col_ses1:
                if st.button("💾 Guardar en Disco", width="stretch"):
                    session_payload = serialize_session_state(
                        session_name=session_name_input,
                        peptide_pool=peptide_pool,
                        filter_config=cfg_sb,
                        active_generations=st.session_state.get("active_generations", {}),
                        selected_peptide_ids=selected_ids,
                        infill_target_point=st.session_state.get("infill_target_point"),
                    )
                    saved_p = save_session_to_file(session_name_input, session_payload)
                    st.success(f"Guardada: {saved_p.name}")
            with col_ses2:
                if st.button("📦 Preparar .JSON", width="stretch"):
                    session_payload = serialize_session_state(
                        session_name=session_name_input,
                        peptide_pool=peptide_pool,
                        filter_config=cfg_sb,
                        active_generations=st.session_state.get("active_generations", {}),
                        selected_peptide_ids=selected_ids,
                        infill_target_point=st.session_state.get("infill_target_point"),
                    )
                    st.session_state["prepared_session_json_bytes"] = json.dumps(
                        session_payload, separators=(",", ":"), ensure_ascii=False
                    ).encode("utf-8")
            if st.session_state.get("prepared_session_json_bytes"):
                st.download_button(
                    label="⬇️ Descargar .JSON listo",
                    data=st.session_state["prepared_session_json_bytes"],
                    file_name=f"{sanitize_session_name(session_name_input)}.json",
                    mime="application/json",
                    width="stretch",
                )

            saved_files = list_saved_sessions()
            if saved_files:
                chosen_session_path = st.selectbox(
                    "Sesiones guardadas en `data/sessions/`:",
                    options=saved_files,
                    format_func=lambda p: p.name,
                    key="saved_sessions_select",
                )
                if st.button("📂 Cargar Sesión Seleccionada", width="stretch"):
                    try:
                        restored = load_session_from_file(chosen_session_path)
                        reset_session_for_new_project(
                            new_project_name=restored["session_name"],
                            custom_pool=restored["peptide_pool"],
                            custom_filter_cfg=restored["filter_config"],
                            custom_active_gens=restored["active_generations"],
                            custom_selected_ids=restored["selected_peptide_ids"],
                            custom_infill_target=restored["infill_target_point"],
                            clear_3d=True,
                        )
                        st.rerun()
                    except (ValueError, OSError) as exc:
                        st.error(f"Error al cargar sesión: {exc}")

            uploaded_session_json = st.file_uploader(
                "O importar archivo de sesión (.json):",
                type=["json"],
                key="session_json_uploader",
            )
            if uploaded_session_json is not None and st.button("📥 Restaurar desde .JSON", width="stretch"):
                try:
                    loaded_dict = json.loads(uploaded_session_json.read().decode("utf-8"))
                    restored = deserialize_session_state(loaded_dict)
                    reset_session_for_new_project(
                        new_project_name=restored["session_name"],
                        custom_pool=restored["peptide_pool"],
                        custom_filter_cfg=restored["filter_config"],
                        custom_active_gens=restored["active_generations"],
                        custom_selected_ids=restored["selected_peptide_ids"],
                        custom_infill_target=restored["infill_target_point"],
                        clear_3d=True,
                    )
                    st.rerun()
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    st.error(f"Archivo de sesión inválido o corrupto: {exc}")

        st.divider()
        sys_ctrl_status = get_cached_system_control_check()
        sys_ctrl_ok = bool(sys_ctrl_status["all_ok"])
        sys_btn_label = (
            f"✅ Controles del Sistema: OK ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
            if sys_ctrl_ok
            else f"⚠️ Controles del Sistema: Revisar ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
        )
        sys_btn_key = "btn_sys_ctrl_verify" if sys_ctrl_ok else "btn_sys_ctrl_verify_err"
        if st.button(
            sys_btn_label,
            width="stretch",
            key=sys_btn_key,
            help="Autoverificación interna en tiempo real sobre controles de calibración C0–C4. Clic para desplegar u ocultar el diagnóstico técnico.",
        ):
            st.session_state["show_hidden_sys_controls"] = not st.session_state.get(
                "show_hidden_sys_controls", False
            )
        if st.session_state.get("show_hidden_sys_controls", False):
            st.caption("Panel interno de diagnóstico (C0 negativo excluido; C1–C4 positivos viables):")
            df_sys_ctrl = pd.DataFrame(sys_ctrl_status["rows"])
            st.dataframe(df_sys_ctrl, width="stretch", hide_index=True)

        st.caption(
            f"Motores Químicos: RDKit={'✅ Activo' if HAS_RDKIT else '⚙️ Analítico'} | "
            f"Bóveda: {vault_db.backend_name}"
        )

    st.session_state["_active_filtered_pool"] = filtered_pool
    return filtered_pool, selected_ids
