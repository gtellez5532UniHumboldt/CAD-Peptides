"""Sección del Panel 4: Motor B (Infill & Pareto Multiobjetivo SMS-EMOA/NSGA-II/III)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS
from src.ml_predictors_mod2 import get_or_train_conformal_suite
from src.models import MutantCandidate, PeptideRecord
from src.mutator_panel4 import (
    CHEMICAL_ALPHABET_MODES,
    HAS_PYMOO,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
    candidates_to_dataframe,
    plot_infill_chemical_space_trajectory,
    plot_map_elites_grid,
    plot_nsga_convergence_history,
    plot_pareto_front_tradeoff,
    reinject_mutants_into_pool,
    run_infill_mutator_nsga2,
)
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import (
    ensure_generation_active,
    get_cached_plm_engine,
    invalidate_derived_caches,
    set_infill_target_point,
)


def _render_mb_target_inputs(
    ctx: ActivePageContext,
    p4_seed_rec: PeptideRecord,
    saved_hotspot: Optional[Dict[str, float]],
    mb_x_col: str,
    mb_y_col: str,
    mb_obj_mode: str,
) -> Tuple[float, float, float, float]:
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

    if mb_obj_mode == "pareto_free_3obj":
        st.caption(
            "🧭 **Modo Frente Libre 3-Obj activo:** maximiza simultáneamente Potencia Terapéutica y Seguridad/Estabilidad "
            "con mínima Distancia de Hamming (`1..5`), sin restringir a una diana `(X*, Y*)`."
        )
        return float(default_target_x), float(default_target_y), 0.5, 0.1

    t_ver = ctx.state.infill_target_version
    col_mb_t1, col_mb_t2, col_mb_t3, col_mb_t4 = st.columns(4)
    with col_mb_t1:
        mb_target_x = st.number_input(
            f"Coordenada Objetivo X* ({mb_x_col}) [Semilla={curr_seed_x:.2f}]:",
            value=float(default_target_x), step=0.1, format="%.2f",
            key=f"mb_tx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
        )
    with col_mb_t2:
        mb_target_y = st.number_input(
            f"Coordenada Objetivo Y* ({mb_y_col}) [Semilla={curr_seed_y:.2f}]:",
            value=float(default_target_y), step=0.05, format="%.2f",
            key=f"mb_ty_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
        )
    with col_mb_t3:
        mb_tol_x = st.number_input(
            f"Tolerancia ±ε_x ({mb_x_col}):",
            min_value=0.01, value=float(max(0.10, round(abs(mb_target_x - curr_seed_x) * 0.35, 2))),
            step=0.05, format="%.2f", key=f"mb_tolx_{p4_seed_rec.id}_{mb_x_col}_{t_ver}",
        )
    with col_mb_t4:
        mb_tol_y = st.number_input(
            f"Tolerancia ±ε_y ({mb_y_col}):",
            min_value=0.01, value=float(max(0.03, round(abs(mb_target_y - curr_seed_y) * 0.35, 2))),
            step=0.02, format="%.2f", key=f"mb_toly_{p4_seed_rec.id}_{mb_y_col}_{t_ver}",
        )
    return float(mb_target_x), float(mb_target_y), float(mb_tol_x), float(mb_tol_y)


def _render_mb_results_and_reinject(
    ctx: ActivePageContext,
    p4_seed_rec: PeptideRecord,
    infill_res: Optional[Dict[str, Any]],
    mb_x_col: str,
    mb_y_col: str,
) -> None:
    mb_pareto_cands: List[MutantCandidate] = infill_res.get("pareto_candidates", []) if infill_res else []
    mb_all_cands: List[MutantCandidate] = infill_res.get("all_candidates", []) if infill_res else []
    mb_knee_cands: List[MutantCandidate] = infill_res.get("knee_candidates", []) if infill_res else []

    if infill_res is None:
        st.info(
            "Configura el algoritmo (`SMS-EMOA` / `NSGA-II` / `NSGA-III`), formulación y coordenadas, "
            "y haz clic en **🎯 Ejecutar Optimizador Evolutivo**."
        )
        return
    if not mb_pareto_cands:
        st.warning("No fue posible generar mutantes en el Motor B porque todas las posiciones están bloqueadas.")
        return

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
        st.plotly_chart(
            plot_infill_chemical_space_trajectory(
                seed_record=p4_seed_rec, pool_records=ctx.filtered_pool, infill_result=infill_res, selected_ids=ctx.selected_ids
            ),
            width="stretch",
        )
    with col_mb_p2:
        st.plotly_chart(
            plot_pareto_front_tradeoff(mb_all_cands[:40], objective_mode=str(infill_res.get("objective_mode", "infill_3obj"))),
            width="stretch",
        )

    with st.expander("📈 Convergencia de Hipervolumen (HV) y Archivo Calidad-Diversidad MAP-Elites", expanded=True):
        col_hv, col_me = st.columns(2)
        with col_hv:
            if mb_conv:
                st.plotly_chart(
                    plot_nsga_convergence_history(mb_conv, algorithm_label=str(infill_res.get("algorithm", "sms_emoa")).upper()),
                    width="stretch",
                )
            else:
                st.info("Sin historial por generación registrado.")
        with col_me:
            if mb_me.get("score_grid"):
                st.plotly_chart(plot_map_elites_grid(mb_me), width="stretch")
            else:
                st.info("Sin archivo MAP-Elites disponible.")

    st.markdown("##### 🏆 Tabla Clasificada del Frente de Pareto (`Rank 1` y `🏆 Knee Points`)")
    with st.container():
        st.dataframe(style_numeric_dataframe(candidates_to_dataframe(mb_pareto_cands, x_col=mb_x_col, y_col=mb_y_col)), width="stretch")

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
        options=mb_reinject_options, default=mb_reinject_options[: min(3, len(mb_reinject_options))], key="mb_reinject_multiselect",
    )
    if st.button("🚀 Enviar Mutantes Seleccionados (Motor B) al Módulo 1 (Nueva Generación)", type="primary", width="stretch", key="btn_reinject_motor_b"):
        chosen_objs_b = [mb_reinject_pool[mb_reinject_options.index(lbl)] for lbl in mb_selected_to_reinject]
        n_added_b = reinject_mutants_into_pool(ctx.peptide_pool, chosen_objs_b)
        ensure_generation_active(p4_seed_rec.generation + 1)
        invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
        ctx.state.p4_last_reinject_msg = (
            f"¡Bucle completado! Se reinyectaron {n_added_b} mutantes extrapolados (Gen_{p4_seed_rec.generation + 1}) en el pool activo."
        )
        st.rerun()


def render_p4_motor_b_tab(
    ctx: ActivePageContext,
    p4_seed_rec: PeptideRecord,
    p4_max_mutations: int,
    p4_locked_indices: List[int],
) -> None:
    st.markdown(
        "##### 🎯 Motor B — Explorador Evolutivo Multiobjetivo Discreto (`SMS-EMOA` / `NSGA-II` / `NSGA-III` + `ESM-2 LLR` + `MAP-Elites`)"
    )
    st.caption(
        f"Estado del Optimizador: {'✅ pymoo 0.6 Vectorizado por Lotes Activo (SMS-EMOA / NSGA-II / NSGA-III + Hipervolumen)' if HAS_PYMOO else '⚙️ Motor NSGA-II Nativo Vectorizado Integrado (Fast Non-Dominated Sorting + Crowding)'}"
    )

    saved_hotspot = ctx.state.infill_target_point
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
            "Algoritmo Evolutivo:", options=list(MOTOR_B_ALGORITHMS.keys()), index=0,
            format_func=lambda k: MOTOR_B_ALGORITHMS[k], key="mb_algo_sel",
            help="SMS-EMOA maximiza contribución exacta al Hipervolumen; NSGA-III usa direcciones Das-Dennis (ideal en 4 objetivos); NSGA-II usa Crowding Distance.",
        )
    with col_mb_m2:
        mb_obj_mode = st.selectbox(
            "Formulación Multiobjetivo:", options=list(OBJECTIVE_MODES.keys()), index=0,
            format_func=lambda k: OBJECTIVE_MODES[k], key="mb_obj_mode_sel",
            help="Infill 3-Obj optimiza cercanía a (X*, Y*) + Hamming + Deseabilidad; Infill 4-Obj desacopla Potencia vs. Seguridad; Frente Libre explora Potencia vs. Seguridad sin diana XY.",
        )
    with col_mb_m3:
        mb_chem_alpha = st.selectbox(
            "Alfabeto Químico (SPPS):", options=list(CHEMICAL_ALPHABET_MODES.keys()), index=0,
            format_func=lambda k: CHEMICAL_ALPHABET_MODES[k], key="mb_chem_alpha_sel",
            help="Por defecto usa 20 L-aa canónicos. Activa D-aa o Peptidomiméticos SPPS para co-evolucionar [dK, dL, Orn, Aib, Nle] dentro del límite de 5 mutaciones.",
        )

    plottable_p4 = list(PLOTTABLE_DESCRIPTOR_LABELS.keys())
    idx_p4_x = plottable_p4.index("net_charge_ph7_4") if "net_charge_ph7_4" in plottable_p4 else 0
    idx_p4_y = plottable_p4.index("mu_h") if "mu_h" in plottable_p4 else 1

    col_mb_ax1, col_mb_ax2, col_mb_cfg1, col_mb_cfg2 = st.columns(4)
    with col_mb_ax1:
        mb_x_col = st.selectbox("Descriptor Eje X:", options=plottable_p4, index=idx_p4_x, format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k), key="mb_x_col_sel")
    with col_mb_ax2:
        mb_y_col = st.selectbox("Descriptor Eje Y:", options=plottable_p4, index=idx_p4_y, format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k), key="mb_y_col_sel")
    with col_mb_cfg1:
        mb_pop_size = st.slider("Tamaño población:", min_value=16, max_value=64, value=32, step=8)
    with col_mb_cfg2:
        mb_n_gens = st.slider("Generaciones máx.:", min_value=4, max_value=25, value=12, step=2)

    mb_target_x, mb_target_y, mb_tol_x, mb_tol_y = _render_mb_target_inputs(
        ctx, p4_seed_rec, saved_hotspot, mb_x_col, mb_y_col, mb_obj_mode
    )

    col_mb_opt1, col_mb_opt2, col_mb_opt3 = st.columns([1.25, 1.35, 1.0])
    with col_mb_opt1:
        mb_use_esm2_llr = st.checkbox(
            "🧠 Mutación ESM-2 LLR + Cruce por Caras Helicoidales", value=True, key="mb_use_esm2_llr",
            help="Guía las sustituciones con la matriz completa LLR de ESM-2 (cacheada en GPU/DuckDB) y recombina bloques de cara polar y apolar.",
        )
    with col_mb_opt2:
        mb_ad_guarded = st.checkbox(
            "🛡️ Modo Conservador AD-Guarded (Conformal 90% en lote GPU)", value=False, key="chk_mb_ad_guarded",
            help="Evalúa cada generación completa en un solo lote GPU con ESM-2 + ECFP6 + Conformal 90%, optimizando cotas LCB/UCB y penalizando Out-of-Domain.",
        )
    with col_mb_opt3:
        mb_early_stop = st.checkbox(
            "⚡ Parada temprana por meseta HV", value=True, key="mb_early_stop_chk",
            help="Detiene la evolución automáticamente si el Hipervolumen no mejora en 4 generaciones consecutivas.",
        )

    mb_max_nc_edits = 2
    if mb_chem_alpha != "canonical":
        mb_max_nc_edits = st.slider(
            "Máximo de ediciones no canónicas (D-aa / NNAAs) dentro del límite total de mutaciones:",
            min_value=1, max_value=min(3, int(p4_max_mutations)), value=min(2, int(p4_max_mutations)), key="mb_max_nc_edits",
        )

    mb_expected_sig = (
        p4_seed_rec.id, p4_seed_rec.name, mb_algorithm, mb_obj_mode, mb_chem_alpha,
        int(mb_max_nc_edits), bool(mb_use_esm2_llr), mb_x_col, mb_y_col,
        round(float(mb_target_x), 3), round(float(mb_target_y), 3), int(p4_max_mutations),
        tuple(sorted(p4_locked_indices)), bool(mb_ad_guarded), ctx.filter_config.targeting_mode,
    )

    if st.button(f"🎯 Ejecutar Optimizador Evolutivo ({mb_algorithm.upper()} Discreto)", type="primary", key="btn_run_motor_b"):
        mb_eng = get_cached_plm_engine() if (mb_use_esm2_llr or mb_ad_guarded) else None
        mb_suite = None
        if mb_ad_guarded:
            mb_suite = ctx.state.conformal_plm_suite or get_or_train_conformal_suite(vault=ctx.vault_db, engine=mb_eng)
            ctx.state.conformal_plm_suite = mb_suite
        with st.spinner(f"Ejecutando {mb_algorithm.upper()} vectorizado por lotes..."):
            mb_out = run_infill_mutator_nsga2(
                seed_record=p4_seed_rec, x_col=mb_x_col, y_col=mb_y_col,
                target_x=float(mb_target_x), target_y=float(mb_target_y),
                tol_x=float(mb_tol_x), tol_y=float(mb_tol_y),
                max_mutations=p4_max_mutations, locked_positions=p4_locked_indices,
                pop_size=mb_pop_size, n_generations=mb_n_gens,
                monomer_dict=ctx.monomer_dict, filter_cfg=ctx.filter_config,
                conformal_suite=mb_suite, ad_guarded=mb_ad_guarded, plm_engine=mb_eng,
                algorithm=mb_algorithm, objective_mode=mb_obj_mode,
                use_esm2_llr=mb_use_esm2_llr, helical_crossover=mb_use_esm2_llr,
                chemical_alphabet_mode=mb_chem_alpha, max_non_canonical_edits=mb_max_nc_edits,
                early_stop_patience=4 if mb_early_stop else 0,
            )
        ctx.state.p4_motor_b_results = {
            "sig": mb_expected_sig, "seed_id": p4_seed_rec.id, "x_col": mb_x_col, "y_col": mb_y_col, "res": mb_out,
        }

    mb_state = ctx.state.p4_motor_b_results
    infill_res = mb_state["res"] if (mb_state and mb_state.get("sig") == mb_expected_sig) else None
    _render_mb_results_and_reinject(ctx, p4_seed_rec, infill_res, mb_x_col, mb_y_col)
