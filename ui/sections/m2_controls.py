"""Secciones de control del Módulo 2: semáforo epistémico, conectores, Conformal PLM y filtros."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
import streamlit as st

from src.functional_mod2 import (
    TARGETING_PROFILES,
    apply_viability_filters_to_pool,
    evaluate_pool_with_external_predictors,
    evaluate_pool_with_plm_conformal,
    get_connectors_status,
)
from src.ml_predictors_mod2 import ConformalPLMPredictorSuite, get_or_train_conformal_suite
from src.models import FilterConfig, PeptideRecord
from ui.session_schema import ActivePageContext
from ui.state import get_cached_plm_engine, invalidate_derived_caches


def render_m2_epistemic_metrics(ctx: ActivePageContext) -> None:
    pool = ctx.filtered_pool
    n_pub_local_m2 = sum(
        1 for r in pool if r.functional.prediction_source in ("Published_Local_Models_Batch", "Hybrid_Published_Local_Plus_QSAR")
    )
    n_heur_m2 = sum(
        1 for r in pool if r.functional.is_heuristic_fallback and not r.functional.is_experimental_ref
    )
    n_plm_in_m2 = sum(
        1
        for r in pool
        if (not r.functional.is_heuristic_fallback)
        and str(r.functional.prediction_source).startswith("PLM_Conformal")
        and r.functional.ad_status in ("In-Domain", "Borderline")
    )
    n_plm_ood_m2 = sum(
        1 for r in pool if (not r.functional.is_heuristic_fallback) and r.functional.ad_status == "Out-of-Domain"
    )
    n_exp_m2 = sum(
        1 for r in pool if r.functional.is_experimental_ref or r.functional.experimental_reference is not None
    )
    ev_c1, ev_c2, ev_c3, ev_c4, ev_c5 = st.columns(5)
    ev_c1.metric("⚠️ Con Canales QSAR", n_heur_m2)
    ev_c2.metric("🔌 Modelos Publicados", n_pub_local_m2)
    ev_c3.metric("🧠 Conformal 90% (In/Border)", n_plm_in_m2)
    ev_c4.metric("🚫 Out-of-Domain (AD)", n_plm_ood_m2)
    ev_c5.metric("🧪 Ref. Experimental", n_exp_m2)
    if n_heur_m2 > 0:
        st.warning(
            f"**Nivel de evidencia epistémica:** {n_heur_m2}/{len(pool)} péptido(s) visibles conservan "
            "al menos un canal **heurístico QSAR local** (especialmente ACP web-only cuando no está en modo `AMP_FOCUSED`). "
            "Ejecuta **🔌 Evaluar Pool con Modelos Publicados Locales** o **🧠 Evaluar Pool (ESM-2 + Conformal 90%)** antes de seleccionar candidatos."
        )


def render_m2_external_connectors(ctx: ActivePageContext) -> None:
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
                    else ("⚠️ Adaptador CLI sin instalar" if v.get("has_external_adapter") else "🌐 Solo Web Server (QSAR Local)")
                ),
            }
            for k, v in conn_status.items()
        ]
        st.dataframe(pd.DataFrame(conn_rows), width="stretch", hide_index=True)

        if not installed_ext_keys:
            return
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
                        ctx.state.m2_last_ext_batch_summary = evaluate_pool_with_external_predictors(
                            ctx.peptide_pool,
                            filter_cfg=ctx.filter_config,
                            selected_connectors=sel_ext_connectors,
                        )
                        invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
                    st.rerun()
        last_ext_summary = ctx.state.m2_last_ext_batch_summary
        if last_ext_summary and last_ext_summary.get("executed_connectors"):
            st.success(
                f"Último lote real ejecutado: `{', '.join(last_ext_summary['executed_connectors'])}` | "
                f"Registros actualizados: `{last_ext_summary.get('updated_records', 0)}` | "
                f"Aciertos por conector: `{last_ext_summary.get('per_connector_hits', {})}`"
            )


def _render_suite_metadata_captions(loaded_suite: ConformalPLMPredictorSuite) -> None:
    if not loaded_suite.metadata:
        return
    meta = loaded_suite.metadata
    cm = meta.get("cal_metrics", {})
    hm = meta.get("holdout_metrics", {})
    n_tr = int(meta.get("n_train", 0) or 0)
    n_tr_acp = int(meta.get("n_train_acp", n_tr) or 0)
    n_cal = int(meta.get("n_cal", 0) or 0)
    st.caption(
        f"Modelo calibrado: `n={meta.get('n_total')}` (`train={n_tr}`, `ACP={n_tr_acp}`, `AMP={meta.get('n_train_amp', n_tr)}`, "
        f"`HC50={meta.get('n_train_hc50', n_tr)}`, `cal={n_cal}`, `{meta.get('n_clusters')}` clústeres ≤40% id) | "
        f"Cobertura: **{int(meta.get('coverage_target', 0.9)*100)}%** | "
        f"AUROC cal ACP/AMP: `{cm.get('cal_acp_auroc', '-')}` / `{cm.get('cal_amp_auroc', '-')}` | "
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


def render_m2_conformal_suite(ctx: ActivePageContext) -> None:
    with st.expander(
        "🧠 Suite ML Calibrada (ESM-2 8M + Morgan RDKit + Conformal Prediction 90% + Dominio de Aplicabilidad)",
        expanded=True,
    ):
        plm_eng = get_cached_plm_engine()
        plm_stat = plm_eng.get_status()
        loaded_suite = ctx.state.conformal_plm_suite or ConformalPLMPredictorSuite.load()
        if loaded_suite is not None:
            ctx.state.conformal_plm_suite = loaded_suite

        col_plm1, col_plm2, col_plm3 = st.columns([1.4, 1.0, 1.0])
        with col_plm1:
            st.caption(
                f"Motor PLM: `{plm_stat['model_id']}` | Dispositivo: **{plm_stat['device'].upper()}** | "
                f"RDKit Morgan: {'✅' if plm_stat['has_rdkit_fp'] else '❌'}"
            )
            if loaded_suite is not None:
                _render_suite_metadata_captions(loaded_suite)
        with col_plm2:
            if st.button("🧠 Evaluar Pool (ESM-2 + Conformal 90%)", type="primary", width="stretch", key="btn_eval_plm_pool"):
                with st.spinner("Calculando embeddings ESM-2 + Morgan y predicciones conformales..."):
                    suite_now = get_or_train_conformal_suite(vault=ctx.vault_db, engine=plm_eng, force_retrain=False)
                    ctx.state.conformal_plm_suite = suite_now
                    evaluate_pool_with_plm_conformal(
                        ctx.peptide_pool,
                        conformal_suite=suite_now,
                        filter_cfg=ctx.filter_config,
                        engine=plm_eng,
                    )
                    invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
                st.success("Pool evaluado con intervalos Conformal 90% y Dominio de Aplicabilidad (AD).")
                st.rerun()
        with col_plm3:
            if st.button("🔄 Reentrenar Suite desde Bóveda", width="stretch", key="btn_retrain_plm_suite"):
                with st.spinner("Entrenando y calibrando por clústeres ≤40% identidad..."):
                    suite_now = get_or_train_conformal_suite(vault=ctx.vault_db, engine=plm_eng, force_retrain=True)
                    ctx.state.conformal_plm_suite = suite_now
                st.success(f"Suite reentrenada sobre {suite_now.metadata.get('n_total', 0)} secuencias.")
                st.rerun()


def render_m2_exclusion_filters(ctx: ActivePageContext) -> Tuple[FilterConfig, List[PeptideRecord], bool]:
    cfg_current = ctx.filter_config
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
            min_value=1.0, max_value=2.95, value=float(cfg_current.min_acp_score), step=0.05,
            disabled=acp_disabled_m2,
            help="No aplica en perfil AMP_FOCUSED." if acp_disabled_m2 else "Umbral mínimo de Score ACP.",
            key="m2_min_acp_slider",
        )
    with col_f2:
        min_amp_ui = st.slider(
            "2. Corte Consenso AMP mín. (0–1):",
            min_value=0.40, max_value=0.95, value=float(getattr(cfg_current, "min_amp_prob", 0.75)), step=0.05,
            disabled=amp_disabled_m2,
            help="No aplica en perfil ACP_FOCUSED." if amp_disabled_m2 else "Umbral mínimo de consenso AMP.",
            key="m2_min_amp_slider",
        )
    with col_f3:
        max_tox_hemo_ui = st.slider(
            "3. Corte Suma Tox + Hemo máx. (0–2):",
            min_value=0.20, max_value=1.50, value=float(cfg_current.max_tox_hemo_sum), step=0.05,
            key="m2_max_tox_slider",
        )
    with col_f4:
        min_hc50_ui = st.slider(
            "4. Corte HC50 mín. predicha (µM):",
            min_value=40.0, max_value=250.0, value=float(cfg_current.min_hc50_um), step=5.0,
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
    ctx.state.filter_config = active_filter_cfg
    if filters_changed:
        invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
        st.rerun()

    apply_viability_filters_to_pool(ctx.peptide_pool, filter_cfg=active_filter_cfg)
    viable_list = [r for r in ctx.filtered_pool if r.functional.passes_exclusion_filters]
    excluded_list = [r for r in ctx.filtered_pool if not r.functional.passes_exclusion_filters]

    with col_f5:
        st.metric(
            "Candidatos Viables / Evaluados",
            f"{len(viable_list)} / {len(ctx.filtered_pool)}",
            delta=f"{len(excluded_list)} excluidos por filtros",
            delta_color="normal" if viable_list else "inverse",
        )
        only_show_viable = st.checkbox("Mostrar solo candidatos VIABLES en la tabla", value=False)
        if st.button("🧹 Depurar Pool (Conservar solo Viables)", width="stretch", key="btn_m2_prune_pool"):
            if any(r.functional.passes_exclusion_filters for r in ctx.peptide_pool):
                ctx.state.pending_destructive_action = {"action": "prune_non_viable"}
                st.rerun()
            else:
                st.warning("Ningún péptido supera actualmente los filtros para depurar el pool.")

    return active_filter_cfg, viable_list, only_show_viable
