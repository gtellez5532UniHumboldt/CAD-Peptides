"""Exportación de reporte global PDF/ZIP, sesiones JSON y diagnóstico técnico en sidebar."""

from __future__ import annotations

import json
import logging
from typing import Any, List

import pandas as pd
import streamlit as st

from src.acp_mtl_predictor import is_mtl_model_loaded, unload_mtl_model
from src.active_learning import DEFAULT_WETLAB_DB_PATH, WetLabAssayLog, summarize_wetlab_by_peptide
from src.models import FilterConfig, PeptideRecord
from src.report_exporter import HAS_REPORTLAB, build_global_report_bundle
from src.session_manager import (
    deserialize_session_state,
    list_saved_sessions,
    load_session_from_file,
    sanitize_session_name,
    save_session_to_file,
    serialize_session_state,
)
from ui.state import (
    get_app_state,
    get_cached_system_control_check,
    reset_session_for_new_project,
)

logger = logging.getLogger(__name__)


def _load_wetlab_summary_optional() -> Any:
    if not DEFAULT_WETLAB_DB_PATH.exists():
        return None
    try:
        wl_raw = WetLabAssayLog().load_dataframe()
        return summarize_wetlab_by_peptide(wl_raw) if not wl_raw.empty else None
    except Exception:
        logger.debug("Could not load Wet-Lab summary for global report", exc_info=True)
        return None


def render_report_bundle_expander(
    peptide_pool: List[PeptideRecord],
    filtered_pool: List[PeptideRecord],
    selected_ids: List[str],
    cfg_sb: FilterConfig,
) -> None:
    """Renderiza el generador de Reporte Global PDF + ZIP."""
    state = get_app_state()
    with st.expander("📦 Reporte Global (PDF + ZIP)", expanded=False):
        if not peptide_pool:
            st.caption("Añade péptidos al pool para generar el reporte global.")
            return

        rep_scope = st.radio(
            "Alcance del reporte:",
            options=["filtered", "selected", "all"],
            format_func=lambda s: {
                "filtered": f"Pool activo visible ({len(filtered_pool)})",
                "selected": f"Solo seleccionadas ⭐ ({len(selected_ids)})",
                "all": f"Pool completo ({len(peptide_pool)})",
            }[s],
            index=0, key="sb_report_scope",
        )
        rep_include_html = st.checkbox(
            "Incluir copias HTML interactivas por panel (`paneles_html/` offline con `plotly.min.js`) y gráficos",
            value=True, key="sb_report_inc_html",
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
                wl_sum_df = _load_wetlab_summary_optional()
                with st.spinner("Generando informe PDF, copias HTML offline por panel, tablas CSV y modelos 3D (.zip)..."):
                    pdf_b, zip_b, rep_manifest = build_global_report_bundle(
                        project_name=state.project_name,
                        records=target_recs,
                        filter_cfg=cfg_sb,
                        active_generations=state.active_generations,
                        selected_ids=selected_ids,
                        infill_target_point=state.infill_target_point,
                        topology_cache=state.mod3_topology_cache,
                        knn_hits=state.mod3_last_knn_hits,
                        motor_a_state=state.p4_motor_a_results,
                        motor_b_state=state.p4_motor_b_results,
                        structure_reports=state.p5_structure_3d_reports,
                        al_candidates=state.p5_al_candidates,
                        wetlab_summary_df=wl_sum_df,
                        msa_result=state.mod3_msa_result,
                        include_interactive_html=rep_include_html,
                        include_panel_html=rep_include_html,
                    )
                state.prepared_global_report = {
                    "project_slug": sanitize_session_name(state.project_name),
                    "pdf_bytes": pdf_b, "zip_bytes": zip_b, "manifest": rep_manifest,
                }
                st.success(
                    f"Reporte listo: {rep_manifest['n_peptides']} péptidos, "
                    f"{rep_manifest['n_models_3d']} modelos 3D, {rep_manifest['files_count']} archivos en ZIP."
                )

        prep_rep = state.prepared_global_report
        if prep_rep:
            slug = prep_rep["project_slug"]
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label="⬇️ Informe .PDF", data=prep_rep["pdf_bytes"],
                    file_name=f"informe_global_{slug}.pdf", mime="application/pdf",
                    width="stretch", key="dl_global_pdf",
                )
            with col_dl2:
                st.download_button(
                    label="⬇️ Paquete .ZIP", data=prep_rep["zip_bytes"],
                    file_name=f"paquete_global_{slug}.zip", mime="application/zip",
                    width="stretch", key="dl_global_zip",
                )


def _apply_restored_session(restored: dict[str, Any]) -> None:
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


def render_session_and_diagnostics_section(
    peptide_pool: List[PeptideRecord],
    selected_ids: List[str],
    cfg_sb: FilterConfig,
    vault_db: Any,
    has_rdkit: bool,
) -> None:
    """Renderiza persistencia JSON de sesiones, liberación opcional de VRAM y autoverificación del sistema."""
    state = get_app_state()
    with st.expander("💾 Guardar / Cargar Sesión", expanded=False):
        st.caption(
            "Incluye: pool, NNAAs, bloqueos manuales, resúmenes 3D, filtros, selección y diana (X*,Y*). "
            "Los mapas UMAP/KDE, corridas Motor A/B, MSA y .pdb completos se recalculan bajo demanda."
        )
        if "session_name_input" not in state.raw:
            state.raw["session_name_input"] = state.project_name
        session_name_input = st.text_input("Nombre del proyecto / sesión:", key="session_name_input").strip() or state.project_name
        if session_name_input != state.project_name:
            state.project_name = session_name_input

        col_ses1, col_ses2 = st.columns(2)
        with col_ses1:
            if st.button("💾 Guardar en Disco", width="stretch"):
                payload = serialize_session_state(
                    session_name=session_name_input, peptide_pool=peptide_pool, filter_config=cfg_sb,
                    active_generations=state.active_generations, selected_peptide_ids=selected_ids,
                    infill_target_point=state.infill_target_point,
                )
                st.success(f"Guardada: {save_session_to_file(session_name_input, payload).name}")
        with col_ses2:
            if st.button("📦 Preparar .JSON", width="stretch"):
                payload = serialize_session_state(
                    session_name=session_name_input, peptide_pool=peptide_pool, filter_config=cfg_sb,
                    active_generations=state.active_generations, selected_peptide_ids=selected_ids,
                    infill_target_point=state.infill_target_point,
                )
                state.prepared_session_json_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if state.prepared_session_json_bytes:
            st.download_button(
                label="⬇️ Descargar .JSON listo", data=state.prepared_session_json_bytes,
                file_name=f"{sanitize_session_name(session_name_input)}.json", mime="application/json", width="stretch",
            )

        saved_files = list_saved_sessions()
        if saved_files:
            chosen_session_path = st.selectbox(
                "Sesiones guardadas en `data/sessions/`:", options=saved_files, format_func=lambda p: p.name, key="saved_sessions_select"
            )
            if st.button("📂 Cargar Sesión Seleccionada", width="stretch"):
                try:
                    _apply_restored_session(load_session_from_file(chosen_session_path))
                except (ValueError, OSError) as exc:
                    st.error(f"Error al cargar sesión: {exc}")

        uploaded_session_json = st.file_uploader("O importar archivo de sesión (.json):", type=["json"], key="session_json_uploader")
        if uploaded_session_json is not None and st.button("📥 Restaurar desde .JSON", width="stretch"):
            try:
                _apply_restored_session(deserialize_session_state(json.loads(uploaded_session_json.read().decode("utf-8"))))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                st.error(f"Archivo de sesión inválido o corrupto: {exc}")

    st.divider()
    if is_mtl_model_loaded() and st.button("🧹 Liberar VRAM ESM-2 650M", width="stretch", key="btn_sb_unload_mtl"):
        unload_mtl_model()
        st.success("Memoria del modelo MTL-ESM2 liberada.")
        st.rerun()

    sys_ctrl_status = get_cached_system_control_check()
    sys_ctrl_ok = bool(sys_ctrl_status["all_ok"])
    sys_btn_label = (
        f"✅ Controles del Sistema: OK ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
        if sys_ctrl_ok
        else f"⚠️ Controles del Sistema: Revisar ({sys_ctrl_status['passed_count']}/{sys_ctrl_status['total_count']})"
    )
    if st.button(
        sys_btn_label, width="stretch", key="btn_sys_ctrl_verify" if sys_ctrl_ok else "btn_sys_ctrl_verify_err",
        help="Autoverificación interna en tiempo real sobre controles de calibración C0–C4. Clic para desplegar u ocultar el diagnóstico técnico.",
    ):
        state.show_hidden_sys_controls = not state.show_hidden_sys_controls
    if state.show_hidden_sys_controls:
        st.caption("Panel interno de diagnóstico (C0 negativo excluido; C1–C4 positivos viables):")
        st.dataframe(pd.DataFrame(sys_ctrl_status["rows"]), width="stretch", hide_index=True)

    st.caption(
        f"Motores Químicos: RDKit={'✅ Activo' if has_rdkit else '⚙️ Analítico'} | Bóveda: {vault_db.backend_name}"
    )
