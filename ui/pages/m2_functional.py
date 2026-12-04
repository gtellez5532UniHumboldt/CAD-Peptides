"""Página Módulo 2: Predicción Multimodelo (ESM-2/Conformal + QSAR), Vida Media y Selectividad."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.descriptors_mod1 import records_to_dataframe
from src.functional_mod2 import (
    TARGETING_PROFILES,
    apply_viability_filters_to_pool,
    compute_cavaco_half_life_detailed,
    evaluate_pool_with_external_predictors,
    evaluate_pool_with_plm_conformal,
    get_connectors_status,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
    suggest_next_best_action,
)
from src.ml_predictors_mod2 import ConformalPLMPredictorSuite, get_or_train_conformal_suite
from src.models import FilterConfig
from ui.components import render_selectable_dataframe, style_numeric_dataframe, sync_plotly_selection
from ui.state import get_active_context, get_cached_plm_engine, invalidate_derived_caches

_monomer_dict, peptide_pool, filtered_pool, vault_db, selected_ids = get_active_context()

if not filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader(
        "Módulo 2: Predicción Funcional Multimodelo (5 Predictores ACP + 5 Predictores AMP), "
        "Vida Media (Cavaco) y Selectividad"
    )

    # Semáforo epistémico del pool visible
    n_pub_local_m2 = sum(
        1
        for r in filtered_pool
        if r.functional.prediction_source in ("Published_Local_Models_Batch", "Hybrid_Published_Local_Plus_QSAR")
    )
    n_heur_m2 = sum(
        1 for r in filtered_pool if r.functional.is_heuristic_fallback and not r.functional.is_experimental_ref
    )
    n_plm_in_m2 = sum(
        1
        for r in filtered_pool
        if (not r.functional.is_heuristic_fallback)
        and str(r.functional.prediction_source).startswith("PLM_Conformal")
        and r.functional.ad_status in ("In-Domain", "Borderline")
    )
    n_plm_ood_m2 = sum(
        1
        for r in filtered_pool
        if (not r.functional.is_heuristic_fallback) and r.functional.ad_status == "Out-of-Domain"
    )
    n_exp_m2 = sum(
        1 for r in filtered_pool if r.functional.is_experimental_ref or r.functional.experimental_reference is not None
    )
    ev_c1, ev_c2, ev_c3, ev_c4, ev_c5 = st.columns(5)
    ev_c1.metric("⚠️ Con Canales QSAR", n_heur_m2)
    ev_c2.metric("🔌 Modelos Publicados", n_pub_local_m2)
    ev_c3.metric("🧠 Conformal 90% (In/Border)", n_plm_in_m2)
    ev_c4.metric("🚫 Out-of-Domain (AD)", n_plm_ood_m2)
    ev_c5.metric("🧪 Ref. Experimental", n_exp_m2)
    if n_heur_m2 > 0:
        st.warning(
            f"**Nivel de evidencia epistémica:** {n_heur_m2}/{len(filtered_pool)} péptido(s) visibles conservan "
            "al menos un canal **heurístico QSAR local** (especialmente ACP web-only cuando no está en modo `AMP_FOCUSED`). "
            "Ejecuta **🔌 Evaluar Pool con Modelos Publicados Locales** o **🧠 Evaluar Pool (ESM-2 + Conformal 90%)** antes de seleccionar candidatos."
        )

    # 1. Estado y Ejecución Batch de los 12 Conectores Predictivos
    conn_status = get_connectors_status()
    installed_ext_keys = [k for k, v in conn_status.items() if v["external_installed"]]
    with st.expander(
        f"🔌 Batería de {len(conn_status)} Conectores Predictivos ({len(installed_ext_keys)}/{len(conn_status)} Modelos Oficiales Locales Instalados)",
        expanded=False,
    ):
        conn_rows = [
            {
                "Conector": v.get("name", k),
                "Repositorio / Fuente": v.get("upstream_repo", "-"),
                "Entorno / Runtime": v.get("runtime_env", "-"),
                "Función y Arquitectura": v["description"],
                "Backend Activo": v["active_backend"],
                "Estado": (
                    "✅ Modelo Oficial Local"
                    if v["external_installed"]
                    else (
                        "⚠️ Adaptador CLI sin instalar"
                        if v.get("has_external_adapter")
                        else "🌐 Solo Web Server (QSAR Local)"
                    )
                ),
            }
            for k, v in conn_status.items()
        ]
        st.dataframe(pd.DataFrame(conn_rows), width="stretch", hide_index=True)

        if installed_ext_keys:
            c_ext1, c_ext2 = st.columns([2.1, 1.0])
            with c_ext1:
                sel_ext_connectors = st.multiselect(
                    "Modelos oficiales publicados locales a ejecutar en lote:",
                    options=installed_ext_keys,
                    default=installed_ext_keys,
                    format_func=lambda k: conn_status[k].get("name", k),
                    key="m2_ext_connectors_sel",
                )
            with c_ext2:
                st.markdown("&nbsp;", unsafe_allow_html=True)
                if st.button(
                    "🔌 Evaluar Pool con Modelos Publicados Locales (Batch Real)",
                    type="primary",
                    width="stretch",
                    key="btn_eval_external_predictors",
                ):
                    if not sel_ext_connectors:
                        st.warning("Selecciona al menos un predictor local instalado.")
                    else:
                        with st.spinner("Ejecutando entornos sidecar publicados en lote (FASTA batch)..."):
                            ext_summary = evaluate_pool_with_external_predictors(
                                st.session_state["peptide_pool"],
                                filter_cfg=st.session_state["filter_config"],
                                selected_connectors=sel_ext_connectors,
                            )
                            st.session_state["m2_last_ext_batch_summary"] = ext_summary
                            invalidate_derived_caches(
                                keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]]
                            )
                        st.rerun()
            last_ext_summary = st.session_state.get("m2_last_ext_batch_summary")
            if last_ext_summary and last_ext_summary.get("executed_connectors"):
                st.success(
                    f"Último lote real ejecutado: `{', '.join(last_ext_summary['executed_connectors'])}` | "
                    f"Registros actualizados: `{last_ext_summary.get('updated_records', 0)}` | "
                    f"Aciertos por conector: `{last_ext_summary.get('per_connector_hits', {})}`"
                )

    # 1B. Suite ML Calibrada (ESM-2 + Morgan RDKit + Conformal Prediction 90% + AD)
    with st.expander(
        "🧠 Suite ML Calibrada (ESM-2 8M + Morgan RDKit + Conformal Prediction 90% + Dominio de Aplicabilidad)",
        expanded=True,
    ):
        plm_eng = get_cached_plm_engine()
        plm_stat = plm_eng.get_status()
        loaded_suite = st.session_state.get("conformal_plm_suite") or ConformalPLMPredictorSuite.load()
        if loaded_suite is not None:
            st.session_state["conformal_plm_suite"] = loaded_suite

        col_plm1, col_plm2, col_plm3 = st.columns([1.4, 1.0, 1.0])
        with col_plm1:
            st.caption(
                f"Motor PLM: `{plm_stat['model_id']}` | Dispositivo: **{plm_stat['device'].upper()}** | "
                f"RDKit Morgan: {'✅' if plm_stat['has_rdkit_fp'] else '❌'}"
            )
            if loaded_suite is not None and loaded_suite.metadata:
                meta = loaded_suite.metadata
                cm = meta.get("cal_metrics", {})
                hm = meta.get("holdout_metrics", {})
                n_tr = int(meta.get("n_train", 0) or 0)
                n_tr_acp = int(meta.get("n_train_acp", n_tr) or 0)
                n_cal = int(meta.get("n_cal", 0) or 0)
                acp_auc = cm.get("cal_acp_auroc", "-")
                amp_auc = cm.get("cal_amp_auroc", "-")
                st.caption(
                    f"Modelo calibrado: `n={meta.get('n_total')}` (`train={n_tr}`, `ACP={n_tr_acp}`, `AMP={meta.get('n_train_amp', n_tr)}`, `HC50={meta.get('n_train_hc50', n_tr)}`, `cal={n_cal}`, "
                    f"`{meta.get('n_clusters')}` clústeres ≤40% id) | "
                    f"Cobertura: **{int(meta.get('coverage_target', 0.9)*100)}%** | "
                    f"AUROC cal ACP/AMP: `{acp_auc}` / `{amp_auc}` | "
                    f"HC50 MAE cal: `{cm.get('cal_hc50_mae_um', '-')} µM` (cov `{cm.get('cal_hc50_coverage', '-')}`)"
                )
                if hm:
                    st.caption(
                        f"🎯 **Holdout Externo Independiente (`{hm.get('holdout_source', 'Holdout')}`, n={hm.get('holdout_acp_n')}):** "
                        f"AUROC=`{hm.get('holdout_acp_auroc', '-')}` | F1=`{hm.get('holdout_acp_f1', '-')}` | "
                        f"MCC=`{hm.get('holdout_acp_mcc', '-')}` | Cov Conformal=`{hm.get('holdout_acp_coverage', '-')}`"
                    )
                if 0 < n_tr_acp < 160:
                    st.warning(
                        f"⚠️ **Tamaño muestral reducido (`n_train={n_tr_acp} < 160`):** la suite usa regresión lineal/logística "
                        "regularizada con intervalos conformales amplios; amplía la bóveda en Módulo 3 o ingesta datos *Wet-Lab*."
                    )
        with col_plm2:
            if st.button("🧠 Evaluar Pool (ESM-2 + Conformal 90%)", type="primary", width="stretch", key="btn_eval_plm_pool"):
                with st.spinner("Calculando embeddings ESM-2 + Morgan y predicciones conformales..."):
                    suite_now = get_or_train_conformal_suite(vault=vault_db, engine=plm_eng, force_retrain=False)
                    st.session_state["conformal_plm_suite"] = suite_now
                    evaluate_pool_with_plm_conformal(
                        st.session_state["peptide_pool"],
                        conformal_suite=suite_now,
                        filter_cfg=st.session_state["filter_config"],
                        engine=plm_eng,
                    )
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success("Pool evaluado con intervalos Conformal 90% y Dominio de Aplicabilidad (AD).")
                st.rerun()
        with col_plm3:
            if st.button("🔄 Reentrenar Suite desde Bóveda", width="stretch", key="btn_retrain_plm_suite"):
                with st.spinner("Entrenando y calibrando por clústeres ≤40% identidad..."):
                    suite_now = get_or_train_conformal_suite(vault=vault_db, engine=plm_eng, force_retrain=True)
                    st.session_state["conformal_plm_suite"] = suite_now
                st.success(f"Suite reentrenada sobre {suite_now.metadata.get('n_total', 0)} secuencias.")
                st.rerun()

    # 2. Reglas de Exclusión y Función de Deseabilidad (Derringer-Suich)
    cfg_current: FilterConfig = st.session_state["filter_config"]
    active_mode_lbl = TARGETING_PROFILES.get(cfg_current.targeting_mode, {}).get("label", cfg_current.targeting_mode)
    st.markdown(
        f"#### 🚦 Reglas de Exclusión y Deseabilidad (Derringer-Suich) — Plan Activo: **{active_mode_lbl}**"
    )
    col_f1, col_f2, col_f3, col_f4, col_f5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.1])

    acp_disabled_m2 = cfg_current.targeting_mode == "AMP_FOCUSED"
    amp_disabled_m2 = cfg_current.targeting_mode == "ACP_FOCUSED"
    with col_f1:
        min_acp_ui = st.slider(
            "1. Corte Score ACP mín. (0–3):",
            min_value=1.0,
            max_value=2.95,
            value=float(cfg_current.min_acp_score),
            step=0.05,
            disabled=acp_disabled_m2,
            help="No aplica en perfil AMP_FOCUSED." if acp_disabled_m2 else "Umbral mínimo de Score ACP.",
            key="m2_min_acp_slider",
        )
    with col_f2:
        min_amp_ui = st.slider(
            "2. Corte Consenso AMP mín. (0–1):",
            min_value=0.40,
            max_value=0.95,
            value=float(getattr(cfg_current, "min_amp_prob", 0.75)),
            step=0.05,
            disabled=amp_disabled_m2,
            help="No aplica en perfil ACP_FOCUSED." if amp_disabled_m2 else "Umbral mínimo de consenso AMP.",
            key="m2_min_amp_slider",
        )
    with col_f3:
        max_tox_hemo_ui = st.slider(
            "3. Corte Suma Tox + Hemo máx. (0–2):",
            min_value=0.20,
            max_value=1.50,
            value=float(cfg_current.max_tox_hemo_sum),
            step=0.05,
            key="m2_max_tox_slider",
        )
    with col_f4:
        min_hc50_ui = st.slider(
            "4. Corte HC50 mín. predicha (µM):",
            min_value=40.0,
            max_value=250.0,
            value=float(cfg_current.min_hc50_um),
            step=5.0,
            key="m2_min_hc50_slider",
        )

    exclude_ood_ui = st.checkbox(
        "🛡️ Excluir candidatos Out-of-Domain (AD) de Viables",
        value=bool(getattr(cfg_current, "exclude_out_of_domain", True)),
        key="m2_exclude_ood_chk",
        help="Bloquea la etiqueta ✅ VIABLE para secuencias clasificadas fuera del Dominio de Aplicabilidad (AD).",
    )

    active_filter_cfg = FilterConfig(
        min_acp_score=min_acp_ui,
        min_amp_prob=min_amp_ui,
        max_tox_hemo_sum=max_tox_hemo_ui,
        min_hc50_um=min_hc50_ui,
        targeting_mode=cfg_current.targeting_mode,
        exclude_out_of_domain=exclude_ood_ui,
    )
    filters_changed = (
        abs(active_filter_cfg.min_acp_score - cfg_current.min_acp_score) > 1e-6
        or abs(active_filter_cfg.min_amp_prob - getattr(cfg_current, "min_amp_prob", 0.75)) > 1e-6
        or abs(active_filter_cfg.max_tox_hemo_sum - cfg_current.max_tox_hemo_sum) > 1e-6
        or abs(active_filter_cfg.min_hc50_um - cfg_current.min_hc50_um) > 1e-6
        or bool(active_filter_cfg.exclude_out_of_domain) != bool(getattr(cfg_current, "exclude_out_of_domain", True))
    )
    st.session_state["filter_config"] = active_filter_cfg
    if filters_changed:
        invalidate_derived_caches(keep_3d_ids=[r.id for r in peptide_pool])
        st.rerun()

    apply_viability_filters_to_pool(peptide_pool, filter_cfg=active_filter_cfg)
    viable_list = [r for r in filtered_pool if r.functional.passes_exclusion_filters]
    excluded_list = [r for r in filtered_pool if not r.functional.passes_exclusion_filters]

    with col_f5:
        st.metric(
            "Candidatos Viables / Evaluados",
            f"{len(viable_list)} / {len(filtered_pool)}",
            delta=f"{len(excluded_list)} excluidos por filtros",
            delta_color="normal" if viable_list else "inverse",
        )
        only_show_viable = st.checkbox("Mostrar solo candidatos VIABLES en la tabla", value=False)
        if st.button("🧹 Depurar Pool (Conservar solo Viables)", width="stretch", key="btn_m2_prune_pool"):
            all_viable = [
                r for r in st.session_state["peptide_pool"] if r.functional.passes_exclusion_filters
            ]
            if all_viable:
                st.session_state["_pending_destructive_action"] = {"action": "prune_non_viable"}
                st.rerun()
            else:
                st.warning("Ningún péptido supera actualmente los filtros para depurar el pool.")

    # 3. Tabla Semáforo Multimodelo con Escala de Colores y Selección Sincronizada
    display_records_m2 = viable_list if only_show_viable else filtered_pool
    df_m2 = records_to_dataframe(display_records_m2)
    if not df_m2.empty:
        rec_by_id = {r.id: r for r in display_records_m2}
        df_m2["advisor_suggestion"] = [
            suggest_next_best_action(rec_by_id[pid], active_filter_cfg)
            if pid in rec_by_id
            else "-"
            for pid in df_m2["id"]
        ]
        df_m2 = df_m2.sort_values(
            by=["passes_filters", "desirability_score", "selectivity_index"],
            ascending=[False, False, False],
        )
        m2_cols = [
            "name",
            "viability_status",
            "prediction_source",
            "ad_status",
            "ad_distance",
            "desirability_score",
            "conservative_desirability",
            "selectivity_index",
            "acp_score",
            "acp_ci_low",
            "acp_ci_high",
            "acp_ensemble_prob",
            "anticp2_prob",
            "mlacp2_prob",
            "xdeep_acpep_prob",
            "acp_bc_prob",
            "ennaact_prob",
            "amp_ensemble_prob",
            "amp_probability",
            "macrel_amp_prob",
            "ampeppy_prob",
            "campr4_prob",
            "dbaasp_pga_prob",
            "cpp_probability",
            "hc50_um",
            "hc50_ci_low",
            "hc50_ci_high",
            "tox_hemo_sum",
            "toxicity_prob",
            "hemolysis_prob",
            "half_life_min",
            "merci_acp_motifs",
            "filter_reasons",
            "advisor_suggestion",
        ]
        m2_view_presets = {
            "Decisional": [
                "name",
                "viability_status",
                "prediction_source",
                "ad_status",
                "desirability_score",
                "conservative_desirability",
                "selectivity_index",
                "acp_score",
                "amp_ensemble_prob",
                "hc50_um",
                "tox_hemo_sum",
                "half_life_min",
                "advisor_suggestion",
            ],
            "Conformal + AD": [
                "name",
                "viability_status",
                "ad_status",
                "ad_distance",
                "desirability_score",
                "conservative_desirability",
                "acp_score",
                "acp_ci_low",
                "acp_ci_high",
                "hc50_um",
                "hc50_ci_low",
                "hc50_ci_high",
                "filter_reasons",
            ],
            "5x ACP + 5x AMP": [
                "name",
                "acp_ensemble_prob",
                "anticp2_prob",
                "mlacp2_prob",
                "xdeep_acpep_prob",
                "acp_bc_prob",
                "ennaact_prob",
                "amp_ensemble_prob",
                "amp_probability",
                "macrel_amp_prob",
                "ampeppy_prob",
                "campr4_prob",
                "dbaasp_pga_prob",
                "cpp_probability",
            ],
            f"Completa ({len(m2_cols)} cols)": m2_cols,
        }
        m2_table_view = st.radio(
            "Vista de tabla:",
            options=list(m2_view_presets.keys()),
            index=0,
            horizontal=True,
            key="m2_table_view",
        )
        m2_display_cols = [c for c in m2_view_presets[m2_table_view] if c in df_m2.columns]
        with st.container():
            render_selectable_dataframe(
                df_full=df_m2,
                display_cols=m2_display_cols,
                widget_key="tbl_m2_functional",
                id_col="id",
            )

    st.divider()

    # 4. Comparación de Predictores Redundantes (5x ACP y 5x AMP)
    st.markdown("#### 🔬 Consenso y Comparación de Herramientas Redundantes (5 Modelos Anticáncer + 5 Modelos Antimicrobianos)")
    has_real_pub_batch = any(
        r.functional.prediction_source in ("Published_Local_Models_Batch", "Hybrid_Published_Local_Plus_QSAR")
        for r in filtered_pool
    )
    if not has_real_pub_batch:
        st.info(
            "ℹ️ **Estado actual — Perfiles QSAR locales:** Todavía no ejecutaste **🔌 Evaluar Pool con Modelos Publicados Locales** "
            "para esta cohorte. Los canales `Macrel`, `amPEPpy`, `PyAMPA`, `ToxinPred3` y `HemoPI2` pueden evaluarse localmente con modelos publicados reales; "
            "los canales ACP (`MLACP2`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`), `CAMPr4` y `DBAASP-PGA` permanecen como aproximaciones QSAR."
        )
    else:
        st.caption(
            "🔌 **Canales AMP (`Macrel`, `amPEPpy`, `PyAMPA`)** actualizados con modelos publicados locales; "
            "los 5 canales ACP (`AntiCP2`, `MLACP2`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`), `CAMPr4` y `DBAASP-PGA` "
            "siguen siendo aproximaciones QSAR locales (sin paquete/CLI local oficial)."
        )
    col_red_acp, col_red_amp = st.columns(2)
    with col_red_acp:
        fig_red_acp = plot_redundant_predictors_comparison(filtered_pool, domain="ACP")
        st.plotly_chart(fig_red_acp, width="stretch")
    with col_red_amp:
        fig_red_amp = plot_redundant_predictors_comparison(filtered_pool, domain="AMP")
        st.plotly_chart(fig_red_amp, width="stretch")

    st.divider()

    # 5. Gráficos Interactivos de Cuadrantes de Viabilidad y Radar Multiobjetivo
    col_v1, col_v2 = st.columns([1.15, 1.0])
    with col_v1:
        fig_quad = plot_viability_quadrants(
            filtered_pool, filter_cfg=active_filter_cfg, selected_ids=selected_ids
        )
        ev_quad = st.plotly_chart(
            fig_quad,
            width="stretch",
            key="plt_m2_quad",
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
        )
        sync_plotly_selection(
            ev_quad,
            [r.id for r in filtered_pool],
            widget_key="plt_m2_quad",
        )
    with col_v2:
        fig_radar = plot_multiobjective_radar(filtered_pool, selected_ids=selected_ids)
        st.plotly_chart(fig_radar, width="stretch")

    st.divider()

    # 6. Mapas de Calor de 6 Tejidos Tumorales (xDeep-AcPEP) y 11 Cepas Patógenas (PyAMPA)
    st.markdown("#### 🧫 Mapas de Actividad Específica por Tejido Tumoral (`xDeep-AcPEP`) y Cepa Microbiana (`PyAMPA`)")
    has_real_pyampa_strains = any(
        "PyAMPA" in str(r.functional.connector_backends.get("pyampa", ""))
        for r in filtered_pool
    )
    if has_real_pyampa_strains:
        st.caption(
            "🧪 **Cepas `PyAMPA`**: predicción real desde `activities_model.pkl` (transformada de MIC a actividad [0–1]). "
            "**Tejidos `xDeep-AcPEP`**: estimación paramétrica local (herramienta solo disponible en servidor web)."
        )
    else:
        st.info(
            "ℹ️ **Simulación heurística por tejido/cepa:** Ejecuta **🔌 Evaluar Pool con Modelos Publicados Locales** "
            "para poblar el mapa de 11 cepas con el modelo `PyAMPA` real; el mapa `xDeep-AcPEP` permanece como guía exploratoria local."
        )
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        fig_tissues = plot_xdeep_acpep_tissues_heatmap(filtered_pool)
        st.plotly_chart(fig_tissues, width="stretch")
    with col_t2:
        fig_strains = plot_pyampa_strain_heatmap(filtered_pool)
        st.plotly_chart(fig_strains, width="stretch")

    st.divider()

    # 7. Estabilidad Proteolítica y Ecuación de Vida Media de Cavaco
    st.markdown("#### ⏱️ Estabilidad Proteolítica: Vida Media Analítica de Cavaco (`t1/2`)")
    fig_cavaco = plot_cavaco_halflife_breakdown(filtered_pool)
    st.plotly_chart(fig_cavaco, width="stretch")

    with st.expander("⏱️ Ver Desglose Matemático de la Ecuación de Vida Media de Cavaco (`ln(t1/2)`)"):
        st.latex(
            r"\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} "
            r"+ 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}"
        )
        cavaco_rows = []
        for r in filtered_pool:
            has_d = any(
                str(c).lower().startswith("d") and len(str(c)) == 2
                for c in (r.chem_info.non_natural_positions or {}).values()
            )
            c_det = compute_cavaco_half_life_detailed(
                r.canonical_sequence,
                pi_value=r.descriptors.pi,
                n_term_mod=r.chem_info.n_term_mod,
                c_term_mod=r.chem_info.c_term_mod,
                has_d_amino_acids=has_d,
                non_natural_positions=r.chem_info.non_natural_positions,
                proteolysis_protection_pct=r.developability.proteolysis_protection_pct,
            )
            cavaco_rows.append(
                {
                    "Péptido": r.name,
                    "% No Polares (NP_pct)": round(c_det["np_pct"], 2),
                    "W_flag (>=1 Trp)": c_det["w_flag"],
                    "Y_flag (>=2 Tyr)": c_det["y_flag"],
                    "IP_flag (pI > 10)": c_det["ip_flag"],
                    "ln(t1/2) Base": round(c_det["ln_t_half"], 3),
                    "t1/2 Base (min)": round(c_det["t_half_min"], 2),
                    "t1/2 con Modificaciones (min)": round(c_det["t_half_modified_min"], 2),
                }
            )
        st.dataframe(style_numeric_dataframe(pd.DataFrame(cavaco_rows)), width="stretch")
