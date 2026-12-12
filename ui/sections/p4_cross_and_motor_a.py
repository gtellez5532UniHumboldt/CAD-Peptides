"""Secciones del Panel 4: banner de reinyección, cruce M1+M2+M3, bloqueos manuales y Motor A."""

from __future__ import annotations

from typing import List, Tuple

import streamlit as st

from src.descriptors_mod1 import enrich_peptide_record, plot_helical_wheel
from src.functional_mod2 import TARGETING_PROFILES, suggest_next_best_action
from src.models import MutantCandidate, PeptideRecord
from src.mutator_panel4 import (
    INTENTION_MODES,
    build_cross_module_summary_df,
    candidates_to_dataframe,
    compute_positional_conservation_guide,
    plot_mutation_alignment_matrix,
    reinject_mutants_into_pool,
    run_physicochemical_intention_mutator,
)
from ui.components import render_selectable_dataframe, style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import (
    ensure_generation_active,
    get_cached_plm_engine,
    invalidate_derived_caches,
    load_vault_df_cached,
)


def render_p4_reinject_banner(ctx: ActivePageContext) -> None:
    last_reinj = ctx.state.p4_last_reinject_msg
    if not last_reinj:
        return
    c_rj1, c_rj2 = st.columns([3.2, 1.0])
    with c_rj1:
        st.success(last_reinj)
    with c_rj2:
        if st.button("📊 Ver Gen_N+1 en Módulo 1", type="primary", width="stretch", key="btn_p4_go_m1"):
            ctx.state.p4_last_reinject_msg = None
            st.switch_page("ui/pages/m1_descriptors.py")


def render_p4_cross_module_table(ctx: ActivePageContext) -> None:
    st.markdown("#### 1. Vista Unificada de Cruce Multidimensional (`Módulo 1` + `Módulo 2` + `Módulo 3`)")
    p4_cross_sig = (
        ctx.state.vault_version,
        tuple(
            (r.id, r.name, r.canonical_sequence, round(r.helical.mu_h, 4), round(r.functional.desirability_score, 4), r.functional.passes_exclusion_filters)
            for r in ctx.filtered_pool
        ),
    )
    cross_cache = ctx.state.p4_cross_cache
    if cross_cache.get("sig") == p4_cross_sig and cross_cache.get("df") is not None:
        df_cross_m123 = cross_cache["df"]
    else:
        df_cross_m123 = build_cross_module_summary_df(
            pool_records=ctx.filtered_pool, db_df=load_vault_df_cached(ctx.state.vault_version)
        )
        ctx.state.p4_cross_cache = {"sig": p4_cross_sig, "df": df_cross_m123}

    with st.container():
        render_selectable_dataframe(
            df_full=df_cross_m123,
            display_cols=[c for c in df_cross_m123.columns if c != "id"],
            widget_key="tbl_p4_cross",
            id_col="id",
        )


def render_p4_seed_and_locks(ctx: ActivePageContext) -> Tuple[PeptideRecord, int, int, List[int]]:
    st.markdown(
        "#### 2. Selección de Secuencia Semilla, Conservación Manual Posicional (Sin Bloqueos por Defecto) y Límite de Mutaciones (`<= 5`)"
    )
    col_p4_seed1, col_p4_seed2, col_p4_seed3 = st.columns([1.3, 1.0, 1.7])
    p4_pool_by_id = {r.id: r for r in ctx.filtered_pool}
    p4_pool_ids = list(p4_pool_by_id.keys())

    with col_p4_seed1:
        p4_seed_id = st.selectbox(
            "Secuencia semilla a optimizar:",
            options=p4_pool_ids,
            index=min(1, len(p4_pool_ids) - 1),
            format_func=lambda rid: (
                f"{p4_pool_by_id[rid].name} (Gen_{p4_pool_by_id[rid].generation} | "
                f"{p4_pool_by_id[rid].descriptors.length} aa | "
                f"Carga={p4_pool_by_id[rid].descriptors.net_charge_ph7_4:+.2f} | "
                f"μH={p4_pool_by_id[rid].helical.mu_h:.2f})"
            ),
            key="p4_seed_selector_id",
        )
        p4_seed_rec = p4_pool_by_id[p4_seed_id]
        st.info(
            f"🧭 **Decision Advisor ({TARGETING_PROFILES.get(ctx.filter_config.targeting_mode, {}).get('label', '')}):** "
            + suggest_next_best_action(p4_seed_rec, ctx.filter_config)
        )
        p4_max_mutations = st.slider(
            "Máximo de mutaciones simultáneas por ronda (Regla obligatoria <= 5):",
            min_value=1, max_value=5, value=5, step=1, key="p4_max_mut_slider",
        )

    with col_p4_seed2:
        p4_polar_half_angle = st.slider(
            "Ángulo máximo del hemisferio polar (Δφ_polar <= θ):",
            min_value=45, max_value=90, value=70, step=5, key="p4_polar_angle_slider",
        )
        st.metric(
            "Posiciones Bloqueadas Manualmente",
            f"{len(p4_seed_rec.locked_positions)} / {p4_seed_rec.descriptors.length}",
            help="Por regla de diseño, ninguna posición se bloquea por defecto.",
        )

    with col_p4_seed3:
        p4_pos_options = [
            f"{pt.index}:{pt.token} ({'Polar' if pt.delta_phi_polar_deg <= p4_polar_half_angle else ('Apolar' if pt.delta_phi_apolar_deg <= p4_polar_half_angle else 'Lateral')})"
            for pt in p4_seed_rec.helical.wheel_points
        ]
        p4_default_locked = [
            opt
            for opt, pt in zip(p4_pos_options, p4_seed_rec.helical.wheel_points, strict=False)
            if pt.index in p4_seed_rec.locked_positions
        ]
        p4_selected_locks = st.multiselect(
            "🔒 Selecciona manualmente las posiciones o motivos que deseas bloquear/conservar (Vacío por defecto):",
            options=p4_pos_options,
            default=p4_default_locked,
            key=f"p4_lock_multiselect_{p4_seed_rec.id}",
        )
        p4_locked_indices = sorted([int(lbl.split(":")[0]) for lbl in p4_selected_locks])
        if p4_locked_indices != sorted(p4_seed_rec.locked_positions):
            p4_seed_rec.locked_positions = p4_locked_indices
            enrich_peptide_record(p4_seed_rec, monomer_dict=ctx.monomer_dict, filter_cfg=ctx.filter_config)
            pending_locks = set(ctx.state.raw.get("_pending_lock_sync_ids", []))
            pending_locks.add(p4_seed_rec.id)
            ctx.state.raw["_pending_lock_sync_ids"] = pending_locks
            invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
            st.rerun()

    with st.expander(
        f"🧭 Ver Guía Posicional de Fase Helicoidal (δ_i, Δφ_polar), Motivos MERCI y Conservación Zero-Shot ESM-2 para {p4_seed_rec.name}",
        expanded=False,
    ):
        use_esm2_guide = st.checkbox(
            "🧠 Calcular conservación y top mutaciones Zero-Shot con ESM-2 (MLM)",
            value=False,
            key=f"chk_esm2_guide_{p4_seed_rec.id}",
        )
        df_pos_guide = compute_positional_conservation_guide(
            p4_seed_rec,
            polar_angle_limit_deg=float(p4_polar_half_angle),
            use_esm2=use_esm2_guide,
            plm_engine=get_cached_plm_engine() if use_esm2_guide else None,
        )
        st.dataframe(style_numeric_dataframe(df_pos_guide), width="stretch")

    return p4_seed_rec, p4_max_mutations, p4_polar_half_angle, p4_locked_indices


def render_p4_motor_a_tab(
    ctx: ActivePageContext,
    p4_seed_rec: PeptideRecord,
    p4_max_mutations: int,
    p4_polar_half_angle: int,
    p4_locked_indices: List[int],
) -> None:
    st.markdown("##### ⚡ Motor A — Mutación Dirigida por Ángulo de Fase Helicoidal Preservando la Anfipaticidad (`μH`)")
    col_ma1, col_ma2, col_ma3 = st.columns([1.8, 0.9, 0.8])
    with col_ma1:
        ma_intention_key = st.selectbox(
            "Intencionalidad fisicoquímica:", options=list(INTENTION_MODES.keys()), format_func=lambda k: INTENTION_MODES[k], index=0
        )
    with col_ma2:
        ma_cat_pref = st.selectbox(
            "Preferencia de residuo catiónico en cara polar:",
            options=["KR", "K", "R"],
            format_func=lambda c: {"KR": "Lisina y Arginina (K / R)", "K": "Solo Lisina (K)", "R": "Solo Arginina (R — Guanidinio)"}[c],
            index=0,
        )
    with col_ma3:
        ma_top_n = st.slider("Máx. candidatos a mostrar:", min_value=5, max_value=25, value=12)

    ma_sig = (
        p4_seed_rec.id, p4_seed_rec.name, ma_intention_key, int(p4_max_mutations),
        tuple(sorted(p4_locked_indices)), int(p4_polar_half_angle), ma_cat_pref, int(ma_top_n),
        ctx.filter_config.targeting_mode,
    )
    if st.button("⚡ Ejecutar Motor A (Mutador Fisicoquímico / Diastereomérico)", type="primary", key="btn_run_motor_a"):
        ctx.state.p4_motor_a_results = {
            "sig": ma_sig,
            "seed_id": p4_seed_rec.id,
            "seed_name": p4_seed_rec.name,
            "candidates": run_physicochemical_intention_mutator(
                seed_record=p4_seed_rec,
                intention_mode=ma_intention_key,
                max_mutations=p4_max_mutations,
                locked_positions=p4_locked_indices,
                polar_angle_limit_deg=float(p4_polar_half_angle),
                cationic_preference=ma_cat_pref,
                max_candidates=ma_top_n,
                monomer_dict=ctx.monomer_dict,
                filter_cfg=ctx.filter_config,
                plm_engine=get_cached_plm_engine() if ma_intention_key == "esm2_evolutionary_guided" else None,
            ),
        }

    ma_state = ctx.state.p4_motor_a_results
    ma_matches = bool(ma_state and ma_state.get("sig") == ma_sig)
    ma_candidates: List[MutantCandidate] = ma_state["candidates"] if ma_matches and ma_state else []

    if not ma_matches:
        st.info("Configura la intencionalidad y haz clic en **⚡ Ejecutar Motor A** para generar variantes.")
        return
    if not ma_candidates:
        st.info(
            "No se encontraron sustituciones válidas con las restricciones actuales. "
            "Prueba liberar posiciones bloqueadas o ampliar el ángulo del hemisferio polar."
        )
        return

    with st.container():
        st.dataframe(style_numeric_dataframe(candidates_to_dataframe(ma_candidates)), width="stretch")

    col_ma_vis1, col_ma_vis2 = st.columns([1.05, 1.05])
    with col_ma_vis1:
        inspect_opts = [
            f"{c.record.name} ({', '.join(c.mutations)} | ΔCarga={c.delta_charge:+.2f}, ΔμH={c.delta_mu_h:+.3f})"
            for c in ma_candidates
        ]
        ma_inspect_label = st.selectbox(
            "Inspeccionar mutante en Rueda Helicoidal (Cara Apolar/Hidrófobos en GRIS):",
            options=inspect_opts, key="ma_wheel_inspect",
        )
        ma_chosen_cand = ma_candidates[inspect_opts.index(ma_inspect_label)]
        st.plotly_chart(
            plot_helical_wheel(ma_chosen_cand.record, polar_arc_half_width_deg=float(p4_polar_half_angle)), width="stretch"
        )
    with col_ma_vis2:
        st.plotly_chart(plot_mutation_alignment_matrix(p4_seed_rec, ma_candidates, max_rows=10), width="stretch")

    st.markdown("##### 🔄 Cierre del Bucle Cíclico — Reinyectar Mutantes del Motor A al Módulo 1")
    ma_reinject_options = [
        f"{c.record.name} [{', '.join(c.mutations)}] — Gen_{c.record.generation} | "
        f"Carga={c.record.descriptors.net_charge_ph7_4:+.2f}, μH={c.record.helical.mu_h:.2f}, "
        f"HC50={c.record.functional.hc50_um:.1f} µM ({'VIABLE' if c.record.functional.passes_exclusion_filters else 'EXCLUIDO'})"
        for c in ma_candidates
    ]
    ma_selected_to_reinject = st.multiselect(
        "Selecciona los mutantes del Motor A que deseas enviar al Módulo 1 (Nueva Generación):",
        options=ma_reinject_options, default=ma_reinject_options[: min(3, len(ma_reinject_options))], key="ma_reinject_multiselect",
    )
    if st.button("🚀 Enviar Mutantes Seleccionados (Motor A) al Módulo 1 (Nueva Generación)", type="primary", width="stretch", key="btn_reinject_motor_a"):
        chosen_objs_a = [ma_candidates[ma_reinject_options.index(lbl)] for lbl in ma_selected_to_reinject]
        n_added_a = reinject_mutants_into_pool(ctx.peptide_pool, chosen_objs_a)
        ensure_generation_active(p4_seed_rec.generation + 1)
        invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
        ctx.state.p4_last_reinject_msg = (
            f"¡Bucle completado! Se reinyectaron {n_added_a} mutantes (Gen_{p4_seed_rec.generation + 1}) en el pool activo."
        )
        st.rerun()
