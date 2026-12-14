"""Sección del Panel 5: Active Learning MaxMin, ingesta Wet-Lab y Optuna BO."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.active_learning import (
    AL_STRATEGIES,
    DEFAULT_WETLAB_DB_PATH,
    HAS_OPTUNA,
    WetLabAssayLog,
    apply_wetlab_evidence_to_pool,
    build_wetlab_example_workbook_bytes,
    excel_bytes_to_csv_text,
    generate_wetlab_assay_template_csv,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    plot_active_learning_pareto,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
    summarize_wetlab_by_peptide,
)
from src.functional_mod2 import evaluate_pool_with_plm_conformal
from src.ml_predictors_mod2 import get_or_train_conformal_suite
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import (
    get_cached_plm_engine,
    invalidate_derived_caches,
    load_vault_df_cached,
    set_infill_target_point,
)


def _render_p5_al_prioritization(ctx: ActivePageContext) -> None:
    st.markdown("#### 1. Priorización de Lote Diverso para Síntesis *Wet-Lab* (Active Learning)")
    if not ctx.filtered_pool:
        st.warning("El Peptide Pool activo está vacío.")
        return

    cal1, cal2, cal3 = st.columns([1.4, 0.8, 1.0])
    with cal1:
        al_strategy = st.selectbox(
            "Política de adquisición Active Learning:",
            options=list(AL_STRATEGIES.keys()),
            format_func=lambda k: AL_STRATEGIES[k]["label"],
            index=0, key="p5_al_strategy",
        )
    with cal2:
        al_batch_k = st.number_input(
            "Tamaño del lote (K péptidos):",
            min_value=1, max_value=max(1, min(20, len(ctx.filtered_pool))),
            value=min(5, len(ctx.filtered_pool)), step=1, key="p5_al_batch_k",
        )
    with cal3:
        al_batch_label = st.text_input("ID de ronda DBTL:", value="DBTL-R1", key="p5_al_batch_label")

    al_pool_sig = (
        tuple(
            (r.id, r.name, r.canonical_sequence, round(r.functional.desirability_score, 3), r.functional.plm_model_id, round(r.functional.conservative_desirability, 3))
            for r in ctx.filtered_pool
        ),
        al_strategy,
        int(al_batch_k),
        ctx.filter_config.targeting_mode,
    )
    if st.button("🧪 Priorizar Lote de Síntesis (MaxMin Diverso)", type="primary", key="btn_run_p5_al"):
        ctx.state.p5_al_candidates = rank_candidates_active_learning(
            records=ctx.filtered_pool,
            batch_size=int(al_batch_k),
            strategy=al_strategy,
            targeting_mode=ctx.filter_config.targeting_mode,
            engine=get_cached_plm_engine(),
        )
        ctx.state.p5_al_sig = al_pool_sig

    al_cands = ctx.state.p5_al_candidates if ctx.state.p5_al_sig == al_pool_sig else None
    if not al_cands and ctx.state.p5_al_candidates:
        st.caption("ℹ️ El pool activo o los parámetros cambiaron. Haz clic en **🧪 Priorizar Lote de Síntesis** para recalcular.")
    if not al_cands:
        return

    st.dataframe(style_numeric_dataframe(pd.DataFrame([c.to_dict() for c in al_cands])), width="stretch")
    st.plotly_chart(plot_active_learning_pareto(al_cands), width="stretch")

    sel_ids_al = {c.record_id for c in al_cands if c.selected_for_batch}
    batch_recs = [r for r in ctx.filtered_pool if r.id in sel_ids_al]
    col_tpl1, col_tpl2, col_tpl3 = st.columns(3)
    with col_tpl1:
        st.download_button(
            label=f"⬇️ Plantilla CSV Multi-Blanco — {al_batch_label}",
            data=generate_wetlab_assay_template_csv(batch_recs, batch_id=al_batch_label, template_format="long").encode("utf-8"),
            file_name=f"wetlab_multitarget_{al_batch_label}.csv", mime="text/csv", width="stretch", key="dl_wetlab_tpl_long",
        )
    with col_tpl2:
        st.download_button(
            label=f"⬇️ Plantilla CSV Resumen — {al_batch_label}",
            data=generate_wetlab_assay_template_csv(batch_recs, batch_id=al_batch_label, template_format="wide").encode("utf-8"),
            file_name=f"wetlab_summary_{al_batch_label}.csv", mime="text/csv", width="stretch", key="dl_wetlab_tpl_wide",
        )
    with col_tpl3:
        st.download_button(
            label=f"📊 Plantilla Excel (.xlsx) — {al_batch_label}",
            data=build_wetlab_example_workbook_bytes(batch_recs, batch_id=al_batch_label, targeting_mode=ctx.filter_config.targeting_mode),
            file_name=f"wetlab_plantilla_{al_batch_label}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="dl_wetlab_tpl_xlsx",
        )


def _render_p5_wetlab_ingest(ctx: ActivePageContext) -> None:
    st.markdown("#### 2. Ingesta de Resultados Experimentales *Wet-Lab* (Multi-Cepa MIC, Tumoral, PBMCs y Hemólisis)")
    st.caption(
        "Admite **Formato Largo Multi-Blanco** (`batch_id, name, raw_sequence, assay_type, target_name, value, unit, notes` "
        "con `assay_type` en `MIC`, `IC50_TUMOR`, `CC50_HEALTHY` para **PBMCs/células sanas** y `HC50` para **hRBC**) "
        "o **Formato Resumen** (`mic_um`, `ic50_um`, `cc50_healthy_um`, `hc50_um`). Acepta rangos (`4-8`), `>128` y `ug/mL`."
    )
    col_wl1, col_wl2 = st.columns([1.45, 1.0])
    wl_sample = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli ATCC 25922,4.0,uM,Microdilucion MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,S. aureus ATCC 29213,8.0,uM,Microdilucion MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,P. aeruginosa PAO1,16.0,uM,Microdilucion MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,IC50_TUMOR,MCF-7,9.5,uM,MTT 24h\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,CC50_HEALTHY,PBMCs,>128,uM,Donante sano MTT\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,148.0,uM,Eritrocitos 1%"
    )
    with col_wl1:
        wl_input_source = st.radio(
            "Origen de datos Wet-Lab:", options=["Pegar CSV", "Subir archivo (CSV / Excel .xlsx)"], horizontal=True, key="p5_wl_input_source"
        )
        up_wl_csv = (
            st.file_uploader("Subir CSV o Excel (.xlsx) de resultados experimentales *wet-lab*:", type=["csv", "tsv", "xlsx"], key="p5_wl_uploader")
            if wl_input_source != "Pegar CSV"
            else None
        )
        wl_text_input = (
            st.text_area("Pega aquí el CSV de ensayos experimentales (multi-blanco o resumen):", value=wl_sample, height=165, key="p5_wl_text")
            if wl_input_source == "Pegar CSV"
            else ""
        )
    with col_wl2:
        wl_default_batch = st.text_input("Etiqueta de lote por defecto:", value="DBTL-R1", key="p5_wl_batch")
        wl_retrain_flag = st.checkbox("Recalibrar Suite PLM + Conformal 90% inmediatamente tras ingestar", value=True, key="p5_wl_retrain")
        st.download_button(
            label="📥 Descargar Excel Ejemplo Wet-Lab (.xlsx)",
            data=build_wetlab_example_workbook_bytes(),
            file_name="plantilla_ejemplo_wetlab.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="dl_p5_wl_example_xlsx",
        )
        if st.button("📥 Ingestar Ensayos Wet-Lab en Bóveda", type="primary", width="stretch", key="btn_ingest_wl"):
            if wl_input_source != "Pegar CSV" and up_wl_csv is None:
                st.error("Sube primero un archivo `.csv`, `.tsv` o `.xlsx` de ensayos Wet-Lab.")
                raw_csv = ""
            else:
                if up_wl_csv is not None and up_wl_csv.name.lower().endswith(".xlsx"):
                    raw_csv = excel_bytes_to_csv_text(up_wl_csv.getvalue())
                elif up_wl_csv is not None:
                    raw_csv = up_wl_csv.read().decode("utf-8", errors="replace")
                else:
                    raw_csv = wl_text_input
            parsed_wl, wl_warns = parse_wetlab_assay_csv(raw_csv, default_batch_id=wl_default_batch) if raw_csv.strip() else ([], [])
            for wm in wl_warns[:5]:
                st.warning(wm)
            if not parsed_wl:
                st.error("No se pudieron parsear filas válidas del CSV.")
                return
            with st.spinner("Registrando mediciones multi-blanco en DuckDB y consolidando GM-MIC / PBMCs / HC50..."):
                res_wl = ingest_wetlab_results_to_vault(
                    assay_records=parsed_wl, vault=ctx.vault_db, retrain_suite=wl_retrain_flag,
                    engine=get_cached_plm_engine() if wl_retrain_flag else None,
                )
            ctx.state.vault_version += 1
            if res_wl["suite_retrained"]:
                suite_wl = get_or_train_conformal_suite(vault=ctx.vault_db, engine=get_cached_plm_engine(), force_retrain=False)
                ctx.state.conformal_plm_suite = suite_wl
                evaluate_pool_with_plm_conformal(
                    ctx.peptide_pool, conformal_suite=suite_wl, filter_cfg=ctx.filter_config, engine=get_cached_plm_engine()
                )
            n_pool_wl = apply_wetlab_evidence_to_pool(ctx.peptide_pool, parsed_wl)
            st.success(
                f"Registradas {res_wl['logged_count']} mediciones individuales → consolidadas en {res_wl['consolidated_peptides']} péptido(s) "
                f"(Bóveda: +{res_wl['vault_inserted']} nuevos, {res_wl['vault_updated']} actualizados; Pool activo actualizado: {n_pool_wl}"
                + (" | Suite PLM+Conformal recalibrada ✅)." if res_wl["suite_retrained"] else ").")
            )
            invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
            st.rerun()


def _render_p5_wetlab_history_expander() -> None:
    with st.expander("📋 Historial Auditable y Resumen Consolidado Wet-Lab (`data/wetlab_assays.duckdb`)", expanded=False):
        if not DEFAULT_WETLAB_DB_PATH.exists():
            st.caption("Aún no se han registrado lotes experimentales wet-lab (la bitácora se creará al ingestar el primer CSV).")
            return
        try:
            wl_log_df = WetLabAssayLog().load_dataframe()
            if wl_log_df.empty:
                st.caption("Aún no se han registrado lotes experimentales wet-lab.")
                return
            st.markdown("**Resumen Consolidado por Péptido (GM-MIC, Tumoral, CC50 PBMCs, HC50 y SI Experimental):**")
            st.dataframe(style_numeric_dataframe(summarize_wetlab_by_peptide(wl_log_df)), width="stretch")
            st.markdown("**Mediciones Individuales Registradas (1 fila = 1 ensayo péptido × blanco):**")
            st.dataframe(wl_log_df, width="stretch")
        except Exception as exc:
            st.caption(f"No se pudo leer el historial wet-lab: {exc}")


def _render_p5_optuna_bo(ctx: ActivePageContext) -> None:
    st.markdown(
        f"#### 3. Optimización Bayesiana Multiobjetivo de Blancos (`Optuna NSGA-II`: {'✅ Activo' if HAS_OPTUNA else '⚙️ Respaldo'})"
    )
    col_bo1, col_bo2 = st.columns([1.0, 1.4])
    with col_bo1:
        bo_trials = st.slider("Número de evaluaciones Optuna NSGA-II:", 30, 150, 60, 10, key="p5_bo_trials")
    bo_expected_sig = (ctx.state.vault_version, ctx.filter_config.targeting_mode)
    with col_bo2:
        if st.button("🎯 Sugerir Blancos Biofísicos Pareto (Siguiente Ronda DBTL)", key="btn_run_p5_bo"):
            df_v_bo = load_vault_df_cached(ctx.state.vault_version)
            with st.spinner("Ejecutando Optuna NSGAIISampler sobre evidencia experimental acumulada..."):
                bo_res = suggest_bayesian_descriptor_targets(
                    vault_df=df_v_bo, targeting_mode=ctx.filter_config.targeting_mode, n_trials=int(bo_trials), n_suggestions=5
                )
            ctx.state.p5_bo_result = {"sig": bo_expected_sig, "res": bo_res}

    bo_wrap = ctx.state.p5_bo_result
    bo_res_stored = bo_wrap["res"] if (isinstance(bo_wrap, dict) and bo_wrap.get("sig") == bo_expected_sig) else None
    if not (bo_res_stored and bo_res_stored.get("suggestions")):
        return

    st.caption(f"Motor: {bo_res_stored['optimizer_backend']}")
    bo_sugs = bo_res_stored["suggestions"]
    bo_rows = [
        {
            "ID": s.suggestion_id,
            "Potencia Esp.": s.predicted_potency,
            "HC50 Esp. (µM)": s.predicted_hc50_um,
            "Soporte AD": s.ad_support_score,
            "Carga Obj.": s.target_descriptors.get("net_charge_ph7_4", 0.0),
            "μH Obj.": s.target_descriptors.get("mu_h", 0.0),
            "HR Obj.": s.target_descriptors.get("hydrophobic_ratio", 0.0),
            "Alifático Obj.": s.target_descriptors.get("aliphatic_index", 0.0),
            "Boman Obj.": s.target_descriptors.get("boman_index", 0.0),
        }
        for s in bo_sugs
    ]
    st.dataframe(style_numeric_dataframe(pd.DataFrame(bo_rows)), width="stretch")
    bo_opts = [f"{s.suggestion_id} — {s.rationale}" for s in bo_sugs]
    bo_sel_lbl = st.selectbox(
        "Selecciona una propuesta Bayesiana para enviar al Motor B (Infill NSGA-II en Panel 4):", options=bo_opts, key="p5_bo_sel"
    )
    c_bo_b1, c_bo_b2 = st.columns([2.0, 1.0])
    with c_bo_b1:
        if st.button("🚀 Enviar Blanco Bayesiano al Motor B (Panel 4)", width="stretch", key="btn_send_bo_p4"):
            chosen_bo = bo_sugs[bo_opts.index(bo_sel_lbl)]
            set_infill_target_point(chosen_bo.target_descriptors)
            st.success(
                f"Blanco {chosen_bo.suggestion_id} fijado en `st.session_state['infill_target_point']`. "
                "Ve al Panel 4 → Motor B para generar mutantes dirigidos a estas coordenadas."
            )
            st.rerun()
    with c_bo_b2:
        if ctx.state.infill_target_point and st.button("🧬 Abrir Panel 4 (Motor B)", width="stretch", key="btn_p5_go_p4"):
            st.switch_page("ui/pages/p4_mutator.py")


def render_p5_active_learning_tab(ctx: ActivePageContext) -> None:
    _render_p5_al_prioritization(ctx)
    st.divider()
    _render_p5_wetlab_ingest(ctx)
    _render_p5_wetlab_history_expander()
    st.divider()
    _render_p5_optuna_bo(ctx)
