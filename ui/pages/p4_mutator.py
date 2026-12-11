"""Página Panel 4: Cruce Multidimensional, Mutador Anfipático, Infill NSGA-II y Reinyección Cíclica."""

from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st

from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS, enrich_peptide_record, plot_helical_wheel
from src.functional_mod2 import TARGETING_PROFILES, suggest_next_best_action
from src.ml_predictors_mod2 import get_or_train_conformal_suite
from src.models import MutantCandidate
from src.mutator_panel4 import (
    CHEMICAL_ALPHABET_MODES,
    HAS_PYMOO,
    INTENTION_MODES,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
    build_cross_module_summary_df,
    candidates_to_dataframe,
    compute_positional_conservation_guide,
    plot_infill_chemical_space_trajectory,
    plot_map_elites_grid,
    plot_mutation_alignment_matrix,
    plot_nsga_convergence_history,
    plot_pareto_front_tradeoff,
    reinject_mutants_into_pool,
    run_infill_mutator_nsga2,
    run_physicochemical_intention_mutator,
)
from ui.components import render_selectable_dataframe, style_numeric_dataframe
from ui.state import (
    ensure_generation_active,
    get_active_context,
    get_cached_plm_engine,
    invalidate_derived_caches,
    load_vault_df_cached,
    set_infill_target_point,
)

monomer_dict, _peptide_pool, filtered_pool, vault_db, selected_ids = get_active_context()

if not filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader(
        "Panel 4: Cruce Multidimensional (M1 + M2 + M3), Mutador Anfipático por Intencionalidad, "
        "Infill Mutator (NSGA-II) y Reinyección Cíclica (Gen_N+1)"
    )

    last_reinj = st.session_state.get("p4_last_reinject_msg")
    if last_reinj:
        c_rj1, c_rj2 = st.columns([3.2, 1.0])
        with c_rj1:
            st.success(last_reinj)
        with c_rj2:
            if st.button("📊 Ver Gen_N+1 en Módulo 1", type="primary", width="stretch", key="btn_p4_go_m1"):
                st.session_state.pop("p4_last_reinject_msg", None)
                st.switch_page("ui/pages/m1_descriptors.py")

    # 1. Vista Unificada de Cruce Multidimensional (M1 + M2 + M3) con caché por firma
    st.markdown(
        "#### 1. Vista Unificada de Cruce Multidimensional (`Módulo 1` + `Módulo 2` + `Módulo 3`)"
    )
    p4_cross_sig = (
        st.session_state["vault_version"],
        tuple(
            (
                r.id,
                r.name,
                r.canonical_sequence,
                round(r.helical.mu_h, 4),
                round(r.functional.desirability_score, 4),
                r.functional.passes_exclusion_filters,
            )
            for r in filtered_pool
        ),
    )
    cross_cache = st.session_state.get("p4_cross_cache") or {}
    if cross_cache.get("sig") == p4_cross_sig and cross_cache.get("df") is not None:
        df_cross_m123 = cross_cache["df"]
    else:
        df_cross_m123 = build_cross_module_summary_df(
            pool_records=filtered_pool,
            db_df=load_vault_df_cached(st.session_state["vault_version"]),
        )
        st.session_state["p4_cross_cache"] = {"sig": p4_cross_sig, "df": df_cross_m123}

    with st.container():
        render_selectable_dataframe(
            df_full=df_cross_m123,
            display_cols=[c for c in df_cross_m123.columns if c != "id"],
            widget_key="tbl_p4_cross",
            id_col="id",
        )

    st.divider()

    # 2. Selección de Semilla y Reglas Obligatorias de Restricción Mutacional
    st.markdown(
        "#### 2. Selección de Secuencia Semilla, Conservación Manual Posicional (Sin Bloqueos por Defecto) y Límite de Mutaciones (`<= 5`)"
    )
    col_p4_seed1, col_p4_seed2, col_p4_seed3 = st.columns([1.3, 1.0, 1.7])
    p4_pool_by_id = {r.id: r for r in filtered_pool}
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
            f"🧭 **Decision Advisor ({TARGETING_PROFILES.get(st.session_state['filter_config'].targeting_mode, {}).get('label', '')}):** "
            + suggest_next_best_action(p4_seed_rec, st.session_state["filter_config"])
        )

        p4_max_mutations = st.slider(
            "Máximo de mutaciones simultáneas por ronda (Regla obligatoria <= 5):",
            min_value=1,
            max_value=5,
            value=5,
            step=1,
            key="p4_max_mut_slider",
        )

    with col_p4_seed2:
        p4_polar_half_angle = st.slider(
            "Ángulo máximo del hemisferio polar (Δφ_polar <= θ):",
            min_value=45,
            max_value=90,
            value=70,
            step=5,
            key="p4_polar_angle_slider",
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
            enrich_peptide_record(
                p4_seed_rec,
                monomer_dict=monomer_dict,
                filter_cfg=st.session_state["filter_config"],
            )
            pending_locks = set(st.session_state.get("_pending_lock_sync_ids", []))
            pending_locks.add(p4_seed_rec.id)
            st.session_state["_pending_lock_sync_ids"] = pending_locks
            invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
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

    st.divider()

    # 3. Subpaneles de los Dos Motores de Rediseño (Motor A y Motor B)
    subtab_motor_a, subtab_motor_b = st.tabs(
        [
            "⚡ Motor A: Mutador Guiado por Intencionalidad Fisicoquímica (Cara Polar K/R y Anfipaticidad μH)",
            "🎯 Motor B: Explorador de Espacios Vacíos (Infill Mutator Evolutivo con pymoo NSGA-II)",
        ]
    )

    with subtab_motor_a:
        st.markdown(
            "##### ⚡ Motor A — Mutación Dirigida por Ángulo de Fase Helicoidal Preservando la Anfipaticidad (`μH`)"
        )
        col_ma1, col_ma2, col_ma3 = st.columns([1.8, 0.9, 0.8])
        with col_ma1:
            ma_intention_key = st.selectbox(
                "Intencionalidad fisicoquímica:",
                options=list(INTENTION_MODES.keys()),
                format_func=lambda k: INTENTION_MODES[k],
                index=0,
            )
        with col_ma2:
            ma_cat_pref = st.selectbox(
                "Preferencia de residuo catiónico en cara polar:",
                options=["KR", "K", "R"],
                format_func=lambda c: {
                    "KR": "Lisina y Arginina (K / R)",
                    "K": "Solo Lisina (K)",
                    "R": "Solo Arginina (R — Guanidinio)",
                }[c],
                index=0,
            )
        with col_ma3:
            ma_top_n = st.slider(
                "Máx. candidatos a mostrar:",
                min_value=5,
                max_value=25,
                value=12,
            )

        ma_sig = (
            p4_seed_rec.id,
            p4_seed_rec.name,
            ma_intention_key,
            int(p4_max_mutations),
            tuple(sorted(p4_locked_indices)),
            int(p4_polar_half_angle),
            ma_cat_pref,
            int(ma_top_n),
            st.session_state["filter_config"].targeting_mode,
        )
        if st.button("⚡ Ejecutar Motor A (Mutador Fisicoquímico / Diastereomérico)", type="primary", key="btn_run_motor_a"):
            st.session_state["p4_motor_a_results"] = {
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
                    monomer_dict=monomer_dict,
                    filter_cfg=st.session_state["filter_config"],
                    plm_engine=get_cached_plm_engine() if ma_intention_key == "esm2_evolutionary_guided" else None,
                ),
            }

        ma_state = st.session_state.get("p4_motor_a_results")
        ma_matches = bool(ma_state and ma_state.get("sig") == ma_sig)
        ma_candidates = ma_state["candidates"] if ma_matches else []

        if not ma_matches:
            st.info("Configura la intencionalidad y haz clic en **⚡ Ejecutar Motor A** para generar variantes.")
        elif not ma_candidates:
            st.info(
                "No se encontraron sustituciones válidas con las restricciones actuales. "
                "Prueba liberar posiciones bloqueadas o ampliar el ángulo del hemisferio polar."
            )
        else:
            df_ma = candidates_to_dataframe(ma_candidates)
            with st.container():
                st.dataframe(style_numeric_dataframe(df_ma), width="stretch")

            col_ma_vis1, col_ma_vis2 = st.columns([1.05, 1.05])
            with col_ma_vis1:
                ma_inspect_label = st.selectbox(
                    "Inspeccionar mutante en Rueda Helicoidal (Cara Apolar/Hidrófobos en GRIS):",
                    options=[
                        f"{c.record.name} ({', '.join(c.mutations)} | ΔCarga={c.delta_charge:+.2f}, ΔμH={c.delta_mu_h:+.3f})"
                        for c in ma_candidates
                    ],
                    key="ma_wheel_inspect",
                )
                ma_idx = [
                    f"{c.record.name} ({', '.join(c.mutations)} | ΔCarga={c.delta_charge:+.2f}, ΔμH={c.delta_mu_h:+.3f})"
                    for c in ma_candidates
                ].index(ma_inspect_label)
                ma_chosen_cand = ma_candidates[ma_idx]
                fig_ma_wheel = plot_helical_wheel(
                    ma_chosen_cand.record,
                    polar_arc_half_width_deg=float(p4_polar_half_angle),
                )
                st.plotly_chart(fig_ma_wheel, width="stretch")
            with col_ma_vis2:
                fig_ma_align = plot_mutation_alignment_matrix(
                    p4_seed_rec, ma_candidates, max_rows=10
                )
                st.plotly_chart(fig_ma_align, width="stretch")

            st.markdown("##### 🔄 Cierre del Bucle Cíclico — Reinyectar Mutantes del Motor A al Módulo 1")
            ma_reinject_options = [
                f"{c.record.name} [{', '.join(c.mutations)}] — Gen_{c.record.generation} | "
                f"Carga={c.record.descriptors.net_charge_ph7_4:+.2f}, μH={c.record.helical.mu_h:.2f}, "
                f"HC50={c.record.functional.hc50_um:.1f} µM ({'VIABLE' if c.record.functional.passes_exclusion_filters else 'EXCLUIDO'})"
                for c in ma_candidates
            ]
            ma_selected_to_reinject = st.multiselect(
                "Selecciona los mutantes del Motor A que deseas enviar al Módulo 1 (Nueva Generación):",
                options=ma_reinject_options,
                default=ma_reinject_options[: min(3, len(ma_reinject_options))],
                key="ma_reinject_multiselect",
            )
            if st.button(
                "🚀 Enviar Mutantes Seleccionados (Motor A) al Módulo 1 (Nueva Generación)",
                type="primary",
                width="stretch",
                key="btn_reinject_motor_a",
            ):
                chosen_objs_a = [
                    ma_candidates[ma_reinject_options.index(lbl)]
                    for lbl in ma_selected_to_reinject
                ]
                n_added_a = reinject_mutants_into_pool(
                    st.session_state["peptide_pool"], chosen_objs_a
                )
                ensure_generation_active(p4_seed_rec.generation + 1)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.session_state["p4_last_reinject_msg"] = (
                    f"¡Bucle completado! Se reinyectaron {n_added_a} mutantes (Gen_{p4_seed_rec.generation + 1}) "
                    "en el pool activo."
                )
                st.rerun()

    with subtab_motor_b:
        st.markdown(
            "##### 🎯 Motor B — Explorador Evolutivo Multiobjetivo Discreto (`SMS-EMOA` / `NSGA-II` / `NSGA-III` + `ESM-2 LLR` + `MAP-Elites`)"
        )
        st.caption(
            f"Estado del Optimizador: {'✅ pymoo 0.6 Vectorizado por Lotes Activo (SMS-EMOA / NSGA-II / NSGA-III + Hipervolumen)' if HAS_PYMOO else '⚙️ Motor NSGA-II Nativo Vectorizado Integrado (Fast Non-Dominated Sorting + Crowding)'}"
        )

        saved_hotspot: Optional[Dict[str, float]] = st.session_state.get("infill_target_point")
        if saved_hotspot:
            c_hs_info, c_hs_clr = st.columns([4.0, 1.0])
            with c_hs_info:
                st.info(
                    f"📌 **Punto Objetivo importado (Módulo 3 / Optuna BO):** `{saved_hotspot}`. "
                    "Las coordenadas `(X*, Y*)` se sincronizan al seleccionar cualquiera de sus descriptores."
                )
            with c_hs_clr:
                if st.button("✖ Limpiar Diana", width="stretch", key="btn_mb_clear_target"):
                    set_infill_target_point(None)
                    st.rerun()

        col_mb_m1, col_mb_m2, col_mb_m3 = st.columns([1.15, 1.35, 1.15])
        with col_mb_m1:
            mb_algorithm = st.selectbox(
                "Algoritmo Evolutivo:",
                options=list(MOTOR_B_ALGORITHMS.keys()),
                index=0,
                format_func=lambda k: MOTOR_B_ALGORITHMS[k],
                key="mb_algo_sel",
                help="SMS-EMOA maximiza contribución exacta al Hipervolumen; NSGA-III usa direcciones Das-Dennis (ideal en 4 objetivos); NSGA-II usa Crowding Distance.",
            )
        with col_mb_m2:
            mb_obj_mode = st.selectbox(
                "Formulación Multiobjetivo:",
                options=list(OBJECTIVE_MODES.keys()),
                index=0,
                format_func=lambda k: OBJECTIVE_MODES[k],
                key="mb_obj_mode_sel",
                help="Infill 3-Obj optimiza cercanía a (X*, Y*) + Hamming + Deseabilidad; Infill 4-Obj desacopla Potencia vs. Seguridad; Frente Libre explora Potencia vs. Seguridad sin diana XY.",
            )
        with col_mb_m3:
            mb_chem_alpha = st.selectbox(
                "Alfabeto Químico (SPPS):",
                options=list(CHEMICAL_ALPHABET_MODES.keys()),
                index=0,
                format_func=lambda k: CHEMICAL_ALPHABET_MODES[k],
                key="mb_chem_alpha_sel",
                help="Por defecto usa 20 L-aa canónicos. Activa D-aa o Peptidomiméticos SPPS para co-evolucionar [dK, dL, Orn, Aib, Nle] dentro del límite de 5 mutaciones.",
            )

        plottable_p4 = list(PLOTTABLE_DESCRIPTOR_LABELS.keys())
        idx_p4_x = plottable_p4.index("net_charge_ph7_4") if "net_charge_ph7_4" in plottable_p4 else 0
        idx_p4_y = plottable_p4.index("mu_h") if "mu_h" in plottable_p4 else 1

        col_mb_ax1, col_mb_ax2, col_mb_cfg1, col_mb_cfg2 = st.columns(4)
        with col_mb_ax1:
            mb_x_col = st.selectbox(
                "Descriptor Eje X:",
                options=plottable_p4,
                index=idx_p4_x,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                key="mb_x_col_sel",
            )
        with col_mb_ax2:
            mb_y_col = st.selectbox(
                "Descriptor Eje Y:",
                options=plottable_p4,
                index=idx_p4_y,
                format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                key="mb_y_col_sel",
            )
        with col_mb_cfg1:
            mb_pop_size = st.slider(
                "Tamaño población:",
                min_value=16,
                max_value=64,
                value=32,
                step=8,
            )
        with col_mb_cfg2:
            mb_n_gens = st.slider(
                "Generaciones máx.:",
                min_value=4,
                max_value=25,
                value=12,
                step=2,
            )

        seed_flat_mb = p4_seed_rec.to_flat_dict()
        curr_seed_x = float(seed_flat_mb.get(mb_x_col, 0.0))
        curr_seed_y = float(seed_flat_mb.get(mb_y_col, 0.0))

        if saved_hotspot and mb_x_col in saved_hotspot:
            default_target_x = float(saved_hotspot[mb_x_col])
        elif mb_x_col == "net_charge_ph7_4":
            default_target_x = round(curr_seed_x + 2.0, 2)
        else:
            default_target_x = round(curr_seed_x * 1.08 + 0.05, 2)

        if saved_hotspot and mb_y_col in saved_hotspot:
            default_target_y = float(saved_hotspot[mb_y_col])
        elif mb_y_col == "mu_h":
            default_target_y = round(min(0.92, curr_seed_y + 0.06), 2)
        else:
            default_target_y = round(curr_seed_y * 1.05 + 0.05, 2)

        is_free_mode = mb_obj_mode == "pareto_free_3obj"
        t_ver = int(st.session_state.get("infill_target_version", 0))
        if not is_free_mode:
            col_mb_t1, col_mb_t2, col_mb_t3, col_mb_t4 = st.columns(4)
            with col_mb_t1:
                mb_target_x = st.number_input(
                    f"Coordenada Objetivo X* ({mb_x_col}) [Semilla={curr_seed_x:.2f}]:",
                    value=float(default_target_x),
                    step=0.1,
                    format="%.2f",
                    key=f"mb_tx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
                )
            with col_mb_t2:
                mb_target_y = st.number_input(
                    f"Coordenada Objetivo Y* ({mb_y_col}) [Semilla={curr_seed_y:.2f}]:",
                    value=float(default_target_y),
                    step=0.05,
                    format="%.2f",
                    key=f"mb_ty_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
                )
            with col_mb_t3:
                mb_tol_x = st.number_input(
                    f"Tolerancia ±ε_x ({mb_x_col}):",
                    min_value=0.01,
                    value=float(max(0.10, round(abs(mb_target_x - curr_seed_x) * 0.35, 2))),
                    step=0.05,
                    format="%.2f",
                    key=f"mb_tolx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
                )
            with col_mb_t4:
                mb_tol_y = st.number_input(
                    f"Tolerancia ±ε_y ({mb_y_col}):",
                    min_value=0.01,
                    value=float(max(0.03, round(abs(mb_target_y - curr_seed_y) * 0.35, 2))),
                    step=0.02,
                    format="%.2f",
                    key=f"mb_toly_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
                )
        else:
            mb_target_x = float(default_target_x)
            mb_target_y = float(default_target_y)
            mb_tol_x = 0.5
            mb_tol_y = 0.1
            st.caption(
                "🧭 **Modo Frente Libre 3-Obj activo:** maximiza simultáneamente Potencia Terapéutica y Seguridad/Estabilidad con mínima Distancia de Hamming (`1..5`), sin restringir a una diana `(X*, Y*)`."
            )

        col_mb_opt1, col_mb_opt2, col_mb_opt3 = st.columns([1.25, 1.35, 1.0])
        with col_mb_opt1:
            mb_use_esm2_llr = st.checkbox(
                "🧠 Mutación ESM-2 LLR + Cruce por Caras Helicoidales",
                value=True,
                key="mb_use_esm2_llr",
                help="Guía las sustituciones con la matriz completa LLR de ESM-2 (cacheada en GPU/DuckDB) y recombina bloques de cara polar y apolar.",
            )
        with col_mb_opt2:
            mb_ad_guarded = st.checkbox(
                "🛡️ Modo Conservador AD-Guarded (Conformal 90% en lote GPU)",
                value=False,
                key="chk_mb_ad_guarded",
                help="Evalúa cada generación completa en un solo lote GPU con ESM-2 + ECFP6 + Conformal 90%, optimizando cotas LCB/UCB y penalizando Out-of-Domain.",
            )
        with col_mb_opt3:
            mb_early_stop = st.checkbox(
                "⚡ Parada temprana por meseta HV",
                value=True,
                key="mb_early_stop_chk",
                help="Detiene la evolución automáticamente si el Hipervolumen no mejora en 4 generaciones consecutivas.",
            )

        mb_max_nc_edits = 2
        if mb_chem_alpha != "canonical":
            mb_max_nc_edits = st.slider(
                "Máximo de ediciones no canónicas (D-aa / NNAAs) dentro del límite total de mutaciones:",
                min_value=1,
                max_value=min(3, int(p4_max_mutations)),
                value=min(2, int(p4_max_mutations)),
                key="mb_max_nc_edits",
            )

        mb_expected_sig = (
            p4_seed_rec.id,
            p4_seed_rec.name,
            mb_algorithm,
            mb_obj_mode,
            mb_chem_alpha,
            int(mb_max_nc_edits),
            bool(mb_use_esm2_llr),
            mb_x_col,
            mb_y_col,
            round(float(mb_target_x), 3),
            round(float(mb_target_y), 3),
            int(p4_max_mutations),
            tuple(sorted(p4_locked_indices)),
            bool(mb_ad_guarded),
            st.session_state["filter_config"].targeting_mode,
        )

        if st.button(
            f"🎯 Ejecutar Optimizador Evolutivo ({mb_algorithm.upper()} Discreto)",
            type="primary",
            key="btn_run_motor_b",
        ):
            mb_suite = None
            mb_eng = None
            if mb_use_esm2_llr or mb_ad_guarded:
                mb_eng = get_cached_plm_engine()
            if mb_ad_guarded:
                mb_suite = st.session_state.get("conformal_plm_suite") or get_or_train_conformal_suite(
                    vault=vault_db, engine=mb_eng
                )
                st.session_state["conformal_plm_suite"] = mb_suite
            with st.spinner(f"Ejecutando {mb_algorithm.upper()} vectorizado por lotes..."):
                mb_out = run_infill_mutator_nsga2(
                    seed_record=p4_seed_rec,
                    x_col=mb_x_col,
                    y_col=mb_y_col,
                    target_x=float(mb_target_x),
                    target_y=float(mb_target_y),
                    tol_x=float(mb_tol_x),
                    tol_y=float(mb_tol_y),
                    max_mutations=p4_max_mutations,
                    locked_positions=p4_locked_indices,
                    pop_size=mb_pop_size,
                    n_generations=mb_n_gens,
                    monomer_dict=monomer_dict,
                    filter_cfg=st.session_state["filter_config"],
                    conformal_suite=mb_suite,
                    ad_guarded=mb_ad_guarded,
                    plm_engine=mb_eng,
                    algorithm=mb_algorithm,
                    objective_mode=mb_obj_mode,
                    use_esm2_llr=mb_use_esm2_llr,
                    helical_crossover=mb_use_esm2_llr,
                    chemical_alphabet_mode=mb_chem_alpha,
                    max_non_canonical_edits=mb_max_nc_edits,
                    early_stop_patience=4 if mb_early_stop else 0,
                )
            st.session_state["p4_motor_b_results"] = {
                "sig": mb_expected_sig,
                "seed_id": p4_seed_rec.id,
                "x_col": mb_x_col,
                "y_col": mb_y_col,
                "res": mb_out,
            }

        mb_state = st.session_state.get("p4_motor_b_results")
        infill_res = mb_state["res"] if (mb_state and mb_state.get("sig") == mb_expected_sig) else None
        mb_pareto_cands: List[MutantCandidate] = infill_res.get("pareto_candidates", []) if infill_res else []
        mb_all_cands: List[MutantCandidate] = infill_res.get("all_candidates", []) if infill_res else []
        mb_knee_cands: List[MutantCandidate] = infill_res.get("knee_candidates", []) if infill_res else []

        if infill_res is None:
            st.info(
                "Configura el algoritmo (`SMS-EMOA` / `NSGA-II` / `NSGA-III`), formulación y coordenadas, "
                "y haz clic en **🎯 Ejecutar Optimizador Evolutivo**."
            )
        elif not mb_pareto_cands:
            st.warning("No fue posible generar mutantes en el Motor B porque todas las posiciones están bloqueadas.")
        else:
            mb_conv = infill_res.get("convergence_history") or []
            mb_me = infill_res.get("map_elites") or {}
            c_k1, c_k2, c_k3, c_k4, c_k5 = st.columns(5)
            c_k1.metric("Hipervolumen (HV)", f"{infill_res.get('final_hypervolume', 0.0):.4f}")
            c_k2.metric("Evaluaciones Únicas", str(infill_res.get("n_unique_evaluated", len(mb_all_cands))))
            c_k3.metric("🏆 Knee Points", str(len(mb_knee_cands)))
            c_k4.metric("Cobertura MAP-Elites", f"{mb_me.get('coverage_pct', 0.0):.1f}%")
            c_k5.metric("Tiempo Total", f"{infill_res.get('runtime_sec', 0.0):.2f} s")
            st.caption(
                f"Motor ejecutado: `{infill_res.get('backend_used', '')}` | Guía LLR: `{infill_res.get('llr_source', 'Biophysical_Only')}`"
            )

            col_mb_p1, col_mb_p2 = st.columns(2)
            with col_mb_p1:
                fig_traj = plot_infill_chemical_space_trajectory(
                    seed_record=p4_seed_rec,
                    pool_records=filtered_pool,
                    infill_result=infill_res,
                    selected_ids=selected_ids,
                )
                st.plotly_chart(fig_traj, width="stretch")
            with col_mb_p2:
                fig_pareto = plot_pareto_front_tradeoff(
                    mb_all_cands[:40],
                    objective_mode=str(infill_res.get("objective_mode", "infill_3obj")),
                )
                st.plotly_chart(fig_pareto, width="stretch")

            with st.expander("📈 Convergencia de Hipervolumen (HV) y Archivo Calidad-Diversidad MAP-Elites", expanded=True):
                col_hv, col_me = st.columns(2)
                with col_hv:
                    if mb_conv:
                        fig_hv = plot_nsga_convergence_history(
                            mb_conv, algorithm_label=str(infill_res.get("algorithm", "sms_emoa")).upper()
                        )
                        st.plotly_chart(fig_hv, width="stretch")
                    else:
                        st.info("Sin historial por generación registrado.")
                with col_me:
                    if mb_me.get("score_grid"):
                        fig_me = plot_map_elites_grid(mb_me)
                        st.plotly_chart(fig_me, width="stretch")
                    else:
                        st.info("Sin archivo MAP-Elites disponible.")

            st.markdown("##### 🏆 Tabla Clasificada del Frente de Pareto (`Rank 1` y `🏆 Knee Points`)")
            df_mb = candidates_to_dataframe(mb_pareto_cands, x_col=mb_x_col, y_col=mb_y_col)
            with st.container():
                st.dataframe(style_numeric_dataframe(df_mb), width="stretch")

            st.markdown("##### 🔄 Cierre del Bucle Cíclico — Reinyectar Mutantes del Frente de Pareto / MAP-Elites al Módulo 1")
            mb_reinject_pool = list(mb_pareto_cands)
            seen_inj_raw = {c.record.raw_sequence for c in mb_reinject_pool}
            for elite_c in (mb_me.get("elites") or [])[:6]:
                if elite_c.record.raw_sequence not in seen_inj_raw:
                    mb_reinject_pool.append(elite_c)
                    seen_inj_raw.add(elite_c.record.raw_sequence)

            mb_reinject_options = [
                f"{'🏆 ' if c.is_knee_point else ''}{c.record.name} [{', '.join(c.mutations)}] — "
                f"Pot={c.potency_score:.2f}, Seg={c.safety_score:.2f}, DistXY={c.target_distance_xy:.3f} | "
                f"HC50={c.record.functional.hc50_um:.1f} µM ({'VIABLE' if c.record.functional.passes_exclusion_filters else 'EXCLUIDO'})"
                for c in mb_reinject_pool
            ]
            mb_selected_to_reinject = st.multiselect(
                "Selecciona los mutantes (Knee Points / Pareto / MAP-Elites) para enviar al Módulo 1 (Nueva Generación):",
                options=mb_reinject_options,
                default=mb_reinject_options[: min(3, len(mb_reinject_options))],
                key="mb_reinject_multiselect",
            )
            if st.button(
                "🚀 Enviar Mutantes Seleccionados (Motor B) al Módulo 1 (Nueva Generación)",
                type="primary",
                width="stretch",
                key="btn_reinject_motor_b",
            ):
                chosen_objs_b = [
                    mb_reinject_pool[mb_reinject_options.index(lbl)]
                    for lbl in mb_selected_to_reinject
                ]
                n_added_b = reinject_mutants_into_pool(
                    st.session_state["peptide_pool"], chosen_objs_b
                )
                ensure_generation_active(p4_seed_rec.generation + 1)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.session_state["p4_last_reinject_msg"] = (
                    f"¡Bucle completado! Se reinyectaron {n_added_b} mutantes extrapolados "
                    f"(Gen_{p4_seed_rec.generation + 1}) en el pool activo."
                )
                st.rerun()
