"""Página Panel 5: Validación Estructural 3D Top-K y Ciclo Wet-Lab Active Learning (DBTL)."""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.active_learning import (
    AL_STRATEGIES,
    DEFAULT_WETLAB_DB_PATH,
    HAS_OPTUNA,
    WetLabAssayLog,
    apply_wetlab_evidence_to_pool,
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
from src.structure_3d import (
    HAS_LOCAL_ESMFOLD,
    HAS_PY3DMOL,
    Structure3DReport,
    attach_structure_3d_to_record,
    build_3dmol_viewer_html,
    plot_structure_3d_plotly,
    predict_structure_3d,
)
from ui.components import style_numeric_dataframe
from ui.state import (
    get_active_context,
    get_cached_local_esmfold_engine,
    get_cached_plm_engine,
    invalidate_derived_caches,
    load_vault_df_cached,
    set_infill_target_point,
)

_monomer_dict, _peptide_pool, filtered_pool, vault_db, _selected_ids = get_active_context()

st.subheader(
    "Panel 5: Validación Estructural 3D Top-K (`ESMFold` / `PEP-FOLD4` PDB / `py3Dmol`) "
    "y Ciclo Wet-Lab *Active Learning* (DBTL)"
)

subtab_3d, subtab_al = st.tabs(
    [
        "🧊 1. Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (`3D-HM`)",
        "🧪 2. Active Learning Multiobjetivo, Ingesta Wet-Lab y Optuna NSGA-II",
    ]
)

with subtab_3d:
    if not filtered_pool:
        st.warning("El Peptide Pool activo está vacío. Carga candidatos en Panel 0.")
    else:
        ranked_pool_3d = sorted(
            filtered_pool,
            key=lambda r: (
                -(r.functional.conservative_desirability or r.functional.desirability_score),
                -r.functional.hc50_um,
            ),
        )
        rec_by_id_3d = {r.id: r for r in ranked_pool_3d}
        valid_3d_ids = [r.id for r in ranked_pool_3d]
        default_top_ids = valid_3d_ids[: min(3, len(valid_3d_ids))]
        if "p5_selected_3d_ids" not in st.session_state:
            st.session_state["p5_selected_3d_ids"] = default_top_ids
        else:
            pruned_3d = [
                rid for rid in st.session_state["p5_selected_3d_ids"] if rid in rec_by_id_3d
            ]
            st.session_state["p5_selected_3d_ids"] = pruned_3d if pruned_3d else default_top_ids

        c3d_1, c3d_2, c3d_3 = st.columns([1.6, 1.1, 1.0])
        with c3d_1:
            chosen_3d_ids = st.multiselect(
                "Candidatos Top-K para validación 3D:",
                options=valid_3d_ids,
                format_func=lambda rid: (
                    f"{rec_by_id_3d[rid].name} (Gen_{rec_by_id_3d[rid].generation}, "
                    f"{rec_by_id_3d[rid].descriptors.length} aa, D={rec_by_id_3d[rid].functional.desirability_score:.2f})"
                ),
                key="p5_selected_3d_ids",
            )
        with c3d_2:
            backend_opts = (
                ["esmfold_local", "auto", "idealized", "upload_pdb"]
                if HAS_LOCAL_ESMFOLD
                else ["auto", "idealized", "upload_pdb"]
            )
            backend_3d_choice = st.selectbox(
                "Motor de plegamiento 3D:",
                options=backend_opts,
                format_func=lambda b: {
                    "esmfold_local": "ESMFold Local GPU/CPU (facebook/esmfold_v1 — Sin API externa)",
                    "auto": "ESMFold API Remota (api.esmatlas.com + caché)",
                    "idealized": "Hélice Alfa Idealizada 3D (100% Offline)",
                    "upload_pdb": "Importar PDB Externo (PEP-FOLD4 / AlphaFold3)",
                }[b],
                index=0,
                key="p5_backend_3d",
            )
        with c3d_3:
            color_3d_scheme = st.radio(
                "Coloreado 3D:",
                options=["hydrophobicity", "plddt"],
                format_func=lambda c: "Hidrofobicidad (Caras)" if c == "hydrophobicity" else "Confianza pLDDT",
                horizontal=True,
                key="p5_color_3d",
            )

        p5_local_allow_api = False
        if backend_3d_choice == "esmfold_local":
            st.caption(
                "ℹ️ **ESMFold Local (`facebook/esmfold_v1`):** corre en tu GPU CUDA (fp16 en ESM + trunk fp32) "
                "con caché PDB en disco (`data/cache/structures_3d/`). La primera ejecución descarga ~2.7 GB una única vez."
            )
            p5_local_allow_api = st.checkbox(
                "Permitir respaldo a API remota ESMFold si falla el motor local",
                value=False,
                key="p5_local_allow_api",
            )

        uploaded_pdb_str: Optional[str] = None
        if backend_3d_choice == "upload_pdb":
            if len(chosen_3d_ids) > 1:
                st.warning(
                    "⚠️ En modo **Importar PDB Externo** se evaluará únicamente el **primer candidato seleccionado** "
                    "para evitar generar respaldos idealizados silenciosos en el resto."
                )
            up_pdb = st.file_uploader(
                "Sube un archivo `.pdb` generado en PEP-FOLD4, AlphaFold3 o ColabFold (se asignará al primer candidato seleccionado):",
                type=["pdb", "ent"],
                key="p5_pdb_uploader",
            )
            if up_pdb is not None:
                uploaded_pdb_str = up_pdb.read().decode("utf-8", errors="replace")

        if st.button("🧬 Ejecutar Validación Estructural 3D", type="primary", key="btn_run_p5_3d"):
            if not chosen_3d_ids:
                st.warning("Selecciona al menos un péptido candidato.")
            elif backend_3d_choice == "upload_pdb" and not uploaded_pdb_str:
                st.error("Sube primero un archivo `.pdb` válido para el modo Importar PDB.")
            else:
                target_3d_ids = chosen_3d_ids[:1] if backend_3d_choice == "upload_pdb" else chosen_3d_ids
                reports_map: Dict[str, Structure3DReport] = dict(st.session_state["p5_structure_3d_reports"])
                local_fold_eng = get_cached_local_esmfold_engine() if backend_3d_choice == "esmfold_local" else None
                eff_allow_net = (backend_3d_choice == "auto") or (
                    backend_3d_choice == "esmfold_local" and bool(p5_local_allow_api)
                )
                spinner_msg = (
                    "Plegando en GPU local con `facebook/esmfold_v1` (primera vez puede tardar por descarga de pesos ~2.7 GB)..."
                    if backend_3d_choice == "esmfold_local"
                    else "Ejecutando plegamiento y análisis geométrico 3D (`3D-HM`, `Rg`, hélice 3D)..."
                )
                with st.spinner(spinner_msg):
                    for idx_r, rid in enumerate(target_3d_ids):
                        rec_obj = rec_by_id_3d[rid]
                        pdb_override = uploaded_pdb_str if (backend_3d_choice == "upload_pdb" and idx_r == 0) else None
                        rep = predict_structure_3d(
                            record=rec_obj,
                            backend=(
                                "esmfold_local"
                                if backend_3d_choice == "esmfold_local"
                                else ("idealized" if backend_3d_choice == "idealized" else "auto")
                            ),
                            allow_network=eff_allow_net,
                            uploaded_pdb_text=pdb_override,
                            uploaded_source_label="Uploaded_PDB_PEPFOLD4_AF3",
                            local_engine=local_fold_eng,
                        )
                        reports_map[rid] = rep
                        attach_structure_3d_to_record(rec_obj, rep)
                st.session_state["p5_structure_3d_reports"] = reports_map
                st.success(f"Análisis 3D completado para {len(target_3d_ids)} candidato(s) y sincronizado al pool.")

        stored_3d: Dict[str, Structure3DReport] = st.session_state.get("p5_structure_3d_reports", {})
        active_reports = [stored_3d[rid] for rid in chosen_3d_ids if rid in stored_3d]
        if active_reports:
            st.markdown("#### Resumen Comparativo de Geometría 3D")
            df_3d_sum = pd.DataFrame([rep.to_summary_dict() for rep in active_reports])
            st.dataframe(style_numeric_dataframe(df_3d_sum), width="stretch")

            inspect_3d_id = st.selectbox(
                "Inspeccionar estructura 3D interactiva:",
                options=[rep.peptide_id for rep in active_reports],
                format_func=lambda rid: f"{stored_3d[rid].peptide_name} [{stored_3d[rid].source_backend}]",
                key="p5_inspect_3d_id",
            )
            sel_rep = stored_3d[inspect_3d_id]

            if sel_rep.is_fallback:
                st.warning(
                    f"⚠️ **Modelo Geométrico Idealizado (`{sel_rep.source_backend}`):** "
                    "respaldo determinista offline; no representa plegamiento predictivo ni pLDDT real."
                )
            else:
                st.success(f"✅ **Plegamiento 3D Real (`{sel_rep.source_backend}`)**")

            for w_msg in sel_rep.warnings:
                st.warning(f"⚠️ {w_msg}")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("3D-HM (Eisenberg 3D)", f"{sel_rep.hydrophobic_moment_3d:.3f}")
            m2.metric("Hélice α 3D (%)", f"{sel_rep.helix_content_3d_pct:.1f}%")
            m3.metric("Radio de Giro Rg", f"{sel_rep.radius_of_gyration_a:.2f} Å")
            m4.metric("Dist. Extremo-Extremo", f"{sel_rep.end_to_end_distance_a:.2f} Å")
            m5.metric("pLDDT Medio", f"{sel_rep.mean_plddt:.1f}" if sel_rep.mean_plddt is not None else "N/A (Idealizado)")

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                st.markdown("**Visor Molecular Interactivo (`py3Dmol`)**")
                if HAS_PY3DMOL:
                    html_3d = build_3dmol_viewer_html(sel_rep, color_scheme=color_3d_scheme, width=620, height=460)
                    components.html(html_3d, height=480, scrolling=False)
                else:
                    st.info("`py3Dmol` no está instalado; usa la vista Plotly 3D interactiva a la derecha.")
            with col_v2:
                st.markdown("**Traza Cα + Cadenas Laterales + Vector 3D-HM (Plotly Offline)**")
                fig_3d = plot_structure_3d_plotly(sel_rep, color_by=color_3d_scheme)
                st.plotly_chart(fig_3d, width="stretch")

            st.download_button(
                label=f"⬇️ Descargar PDB ({sel_rep.peptide_name}.pdb)",
                data=sel_rep.pdb_text.encode("utf-8"),
                file_name=f"{sel_rep.peptide_name}_3d.pdb",
                mime="chemical/x-pdb",
                key=f"dl_pdb_{sel_rep.peptide_id}",
            )
        else:
            st.info("Pulsa **🧬 Ejecutar Validación Estructural 3D** para plegar e inspeccionar los candidatos Top-K.")

with subtab_al:
    st.markdown("#### 1. Priorización de Lote Diverso para Síntesis *Wet-Lab* (Active Learning)")
    if not filtered_pool:
        st.warning("El Peptide Pool activo está vacío.")
    else:
        cal1, cal2, cal3 = st.columns([1.4, 0.8, 1.0])
        with cal1:
            al_strategy = st.selectbox(
                "Política de adquisición Active Learning:",
                options=list(AL_STRATEGIES.keys()),
                format_func=lambda k: AL_STRATEGIES[k]["label"],
                index=0,
                key="p5_al_strategy",
            )
        with cal2:
            al_batch_k = st.number_input(
                "Tamaño del lote (K péptidos):",
                min_value=1,
                max_value=max(1, min(20, len(filtered_pool))),
                value=min(5, len(filtered_pool)),
                step=1,
                key="p5_al_batch_k",
            )
        with cal3:
            al_batch_label = st.text_input(
                "ID de ronda DBTL:",
                value="DBTL-R1",
                key="p5_al_batch_label",
            )

        al_pool_sig = (
            tuple(
                (
                    r.id,
                    r.name,
                    r.canonical_sequence,
                    round(r.functional.desirability_score, 3),
                    r.functional.plm_model_id,
                    round(r.functional.conservative_desirability, 3),
                )
                for r in filtered_pool
            ),
            al_strategy,
            int(al_batch_k),
            st.session_state["filter_config"].targeting_mode,
        )
        if st.button("🧪 Priorizar Lote de Síntesis (MaxMin Diverso)", type="primary", key="btn_run_p5_al"):
            cands = rank_candidates_active_learning(
                records=filtered_pool,
                batch_size=int(al_batch_k),
                strategy=al_strategy,
                targeting_mode=st.session_state["filter_config"].targeting_mode,
            )
            st.session_state["p5_al_candidates"] = cands
            st.session_state["p5_al_sig"] = al_pool_sig

        al_cands = (
            st.session_state.get("p5_al_candidates")
            if st.session_state.get("p5_al_sig") == al_pool_sig
            else None
        )
        if not al_cands and st.session_state.get("p5_al_candidates"):
            st.caption("ℹ️ El pool activo o los parámetros cambiaron. Haz clic en **🧪 Priorizar Lote de Síntesis** para recalcular.")
        if al_cands:
            df_al = pd.DataFrame([c.to_dict() for c in al_cands])
            st.dataframe(style_numeric_dataframe(df_al), width="stretch")
            st.plotly_chart(plot_active_learning_pareto(al_cands), width="stretch")

            sel_ids_al = {c.record_id for c in al_cands if c.selected_for_batch}
            batch_recs = [r for r in filtered_pool if r.id in sel_ids_al]
            col_tpl1, col_tpl2 = st.columns(2)
            with col_tpl1:
                tpl_long_csv = generate_wetlab_assay_template_csv(
                    batch_recs, batch_id=al_batch_label, template_format="long"
                )
                st.download_button(
                    label=f"⬇️ Plantilla Multi-Blanco (MIC Cepas + PBMCs + hRBC) — {al_batch_label}",
                    data=tpl_long_csv.encode("utf-8"),
                    file_name=f"wetlab_multitarget_{al_batch_label}.csv",
                    mime="text/csv",
                    width="stretch",
                    key="dl_wetlab_tpl_long",
                )
            with col_tpl2:
                tpl_wide_csv = generate_wetlab_assay_template_csv(
                    batch_recs, batch_id=al_batch_label, template_format="wide"
                )
                st.download_button(
                    label=f"⬇️ Plantilla Resumen (1 Fila / Péptido) — {al_batch_label}",
                    data=tpl_wide_csv.encode("utf-8"),
                    file_name=f"wetlab_summary_{al_batch_label}.csv",
                    mime="text/csv",
                    width="stretch",
                    key="dl_wetlab_tpl_wide",
                )

    st.divider()
    st.markdown("#### 2. Ingesta de Resultados Experimentales *Wet-Lab* (Multi-Cepa MIC, Tumoral, PBMCs y Hemólisis)")
    st.caption(
        "Admite **Formato Largo Multi-Blanco** (`batch_id, name, raw_sequence, assay_type, target_name, value, unit, notes` "
        "con `assay_type` en `MIC`, `IC50_TUMOR`, `CC50_HEALTHY` para **PBMCs/células sanas** y `HC50` para **hRBC**) "
        "o **Formato Resumen** (`mic_um`, `ic50_um`, `cc50_healthy_um`, `hc50_um`). Acepta rangos (`4-8`), `>128` y `ug/mL`."
    )
    col_wl1, col_wl2 = st.columns([1.45, 1.0])
    with col_wl1:
        wl_input_source = st.radio(
            "Origen de datos Wet-Lab:",
            options=["Pegar CSV", "Subir archivo"],
            horizontal=True,
            key="p5_wl_input_source",
        )
        wl_sample = (
            "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli ATCC 25922,4.0,uM,Microdilucion MH\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,S. aureus ATCC 29213,8.0,uM,Microdilucion MH\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,P. aeruginosa PAO1,16.0,uM,Microdilucion MH\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,IC50_TUMOR,MCF-7,9.5,uM,MTT 24h\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,CC50_HEALTHY,PBMCs,>128,uM,Donante sano MTT\n"
            "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,148.0,uM,Eritrocitos 1%"
        )
        up_wl_csv = None
        wl_text_input = ""
        if wl_input_source == "Subir archivo":
            up_wl_csv = st.file_uploader("Subir CSV de resultados experimentales *wet-lab*:", type=["csv", "tsv"], key="p5_wl_uploader")
        else:
            wl_text_input = st.text_area(
                "Pega aquí el CSV de ensayos experimentales (multi-blanco o resumen):",
                value=wl_sample,
                height=165,
                key="p5_wl_text",
            )
    with col_wl2:
        wl_default_batch = st.text_input("Etiqueta de lote por defecto:", value="DBTL-R1", key="p5_wl_batch")
        wl_retrain_flag = st.checkbox(
            "Recalibrar Suite PLM + Conformal 90% inmediatamente tras ingestar",
            value=True,
            key="p5_wl_retrain",
        )
        if st.button("📥 Ingestar Ensayos Wet-Lab en Bóveda", type="primary", width="stretch", key="btn_ingest_wl"):
            if wl_input_source == "Subir archivo":
                if up_wl_csv is None:
                    st.error("Sube primero un archivo `.csv` o `.tsv` de ensayos Wet-Lab.")
                    raw_csv = ""
                else:
                    raw_csv = up_wl_csv.read().decode("utf-8", errors="replace")
            else:
                raw_csv = wl_text_input
            parsed_wl, wl_warns = parse_wetlab_assay_csv(raw_csv, default_batch_id=wl_default_batch) if raw_csv.strip() else ([], [])
            for wm in wl_warns[:5]:
                st.warning(wm)
            if parsed_wl:
                with st.spinner("Registrando mediciones multi-blanco en DuckDB y consolidando GM-MIC / PBMCs / HC50..."):
                    res_wl = ingest_wetlab_results_to_vault(
                        assay_records=parsed_wl,
                        vault=vault_db,
                        retrain_suite=wl_retrain_flag,
                        engine=get_cached_plm_engine() if wl_retrain_flag else None,
                    )
                st.session_state["vault_version"] += 1
                if res_wl["suite_retrained"]:
                    suite_wl = get_or_train_conformal_suite(
                        vault=vault_db,
                        engine=get_cached_plm_engine(),
                        force_retrain=False,
                    )
                    st.session_state["conformal_plm_suite"] = suite_wl
                    evaluate_pool_with_plm_conformal(
                        st.session_state["peptide_pool"],
                        conformal_suite=suite_wl,
                        filter_cfg=st.session_state["filter_config"],
                        engine=get_cached_plm_engine(),
                    )
                n_pool_wl = apply_wetlab_evidence_to_pool(st.session_state["peptide_pool"], parsed_wl)
                st.success(
                    f"Registradas {res_wl['logged_count']} mediciones individuales "
                    f"→ consolidadas en {res_wl['consolidated_peptides']} péptido(s) "
                    f"(Bóveda: +{res_wl['vault_inserted']} nuevos, {res_wl['vault_updated']} actualizados; "
                    f"Pool activo actualizado: {n_pool_wl}"
                    + (" | Suite PLM+Conformal recalibrada ✅)." if res_wl["suite_retrained"] else ").")
                )
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.rerun()
            else:
                st.error("No se pudieron parsear filas válidas del CSV.")

    with st.expander("📋 Historial Auditable y Resumen Consolidado Wet-Lab (`data/wetlab_assays.duckdb`)", expanded=False):
        if DEFAULT_WETLAB_DB_PATH.exists():
            try:
                wl_log_df = WetLabAssayLog().load_dataframe()
                if not wl_log_df.empty:
                    st.markdown("**Resumen Consolidado por Péptido (GM-MIC, Tumoral, CC50 PBMCs, HC50 y SI Experimental):**")
                    df_wl_sum = summarize_wetlab_by_peptide(wl_log_df)
                    st.dataframe(style_numeric_dataframe(df_wl_sum), width="stretch")
                    st.markdown("**Mediciones Individuales Registradas (1 fila = 1 ensayo péptido × blanco):**")
                    st.dataframe(wl_log_df, width="stretch")
                else:
                    st.caption("Aún no se han registrado lotes experimentales wet-lab.")
            except Exception as exc:
                st.caption(f"No se pudo leer el historial wet-lab: {exc}")
        else:
            st.caption("Aún no se han registrado lotes experimentales wet-lab (la bitácora se creará al ingestar el primer CSV).")

    st.divider()
    st.markdown(
        f"#### 3. Optimización Bayesiana Multiobjetivo de Blancos (`Optuna NSGA-II`: {'✅ Activo' if HAS_OPTUNA else '⚙️ Respaldo'})"
    )
    col_bo1, col_bo2 = st.columns([1.0, 1.4])
    with col_bo1:
        bo_trials = st.slider("Número de evaluaciones Optuna NSGA-II:", 30, 150, 60, 10, key="p5_bo_trials")
    bo_expected_sig = (
        st.session_state["vault_version"],
        st.session_state["filter_config"].targeting_mode,
    )
    with col_bo2:
        if st.button("🎯 Sugerir Blancos Biofísicos Pareto (Siguiente Ronda DBTL)", key="btn_run_p5_bo"):
            df_v_bo = load_vault_df_cached(st.session_state["vault_version"])
            with st.spinner("Ejecutando Optuna NSGAIISampler sobre evidencia experimental acumulada..."):
                bo_res = suggest_bayesian_descriptor_targets(
                    vault_df=df_v_bo,
                    targeting_mode=st.session_state["filter_config"].targeting_mode,
                    n_trials=int(bo_trials),
                    n_suggestions=5,
                )
            st.session_state["p5_bo_result"] = {"sig": bo_expected_sig, "res": bo_res}

    bo_wrap = st.session_state.get("p5_bo_result")
    bo_res_stored = (
        bo_wrap["res"]
        if (isinstance(bo_wrap, dict) and bo_wrap.get("sig") == bo_expected_sig)
        else None
    )
    if bo_res_stored and bo_res_stored.get("suggestions"):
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
        bo_sel_lbl = st.selectbox(
            "Selecciona una propuesta Bayesiana para enviar al Motor B (Infill NSGA-II en Panel 4):",
            options=[f"{s.suggestion_id} — {s.rationale}" for s in bo_sugs],
            key="p5_bo_sel",
        )
        c_bo_b1, c_bo_b2 = st.columns([2.0, 1.0])
        with c_bo_b1:
            if st.button("🚀 Enviar Blanco Bayesiano al Motor B (Panel 4)", width="stretch", key="btn_send_bo_p4"):
                idx_bo = [f"{s.suggestion_id} — {s.rationale}" for s in bo_sugs].index(bo_sel_lbl)
                chosen_bo = bo_sugs[idx_bo]
                set_infill_target_point(chosen_bo.target_descriptors)
                st.success(
                    f"Blanco {chosen_bo.suggestion_id} fijado en `st.session_state['infill_target_point']`. "
                    "Ve al Panel 4 → Motor B para generar mutantes dirigidos a estas coordenadas."
                )
                st.rerun()
        with c_bo_b2:
            if st.session_state.get("infill_target_point"):
                if st.button("🧬 Abrir Panel 4 (Motor B)", width="stretch", key="btn_p5_go_p4"):
                    st.switch_page("ui/pages/p4_mutator.py")
