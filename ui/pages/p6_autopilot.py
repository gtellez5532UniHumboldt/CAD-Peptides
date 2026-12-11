"""Página Panel 6: Agente Automático DBTL desde Semilla y Validación/Calibración Wet-Lab por Familia."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.active_learning import DEFAULT_WETLAB_DB_PATH
from src.autopilot_agent import (
    DEFAULT_CAMPAIGNS_ROOT,
    AutopilotConfig,
    AutopilotRoundResult,
    ChemicalSpaceOptions,
    list_campaigns,
    load_campaign_round,
    run_autopilot_round,
)
from src.ingest_panel0 import deduplicate_records_by_chemistry, parse_modified_sequence_string
from src.ml_predictors_mod2 import DEFAULT_MODEL_PATH, ConformalPLMPredictorSuite
from src.structure_3d import HAS_LOCAL_ESMFOLD
from src.wetlab_calibration import FamilyCalibrator, ingest_campaign_wetlab_results, resolve_campaign_calibrator_path
from ui.components import style_numeric_dataframe
from ui.state import (
    ensure_generation_active,
    get_active_context,
    get_cached_plm_engine,
    invalidate_derived_caches,
)

monomer_dict, peptide_pool, _filtered_pool, vault_db, _selected_ids = get_active_context()

st.subheader("Panel 6: Autopilot DBTL desde Semilla y Calibración Wet-Lab por Familia")
st.caption(
    "Flujo automático en bucle cerrado (**AMP-first con canal paralelo ACP**): audita una secuencia semilla, "
    "genera candidatos respetando tus casillas químicas y bloqueos manuales, ejecuta el embudo multi-fidelidad, "
    "congela el snapshot de predicciones y calibra los errores reales por familia sin dilución en la bóveda."
)

tab_run, tab_cal = st.tabs(
    [
        "🚀 1. Lanzar Ronda Automática (Semilla → Lote Experimental)",
        "🧪 2. Validación y Calibración Wet-Lab por Familia (R1 → R2 → R3)",
    ]
)

campaigns_list = list_campaigns(DEFAULT_CAMPAIGNS_ROOT)

with tab_run:
    c_camp_1, c_camp_2 = st.columns([1.25, 1.0])
    with c_camp_1:
        camp_mode_opt = st.radio(
            "Campaña DBTL:",
            options=["Nueva campaña (Ronda 1)", "Continuar campaña existente (Ronda N+1 con calibrador)"],
            horizontal=True,
            key="p6_camp_mode",
        )
    selected_existing_camp: Optional[Dict[str, Any]] = None
    default_round_num = 1
    default_campaign_id = ""
    if camp_mode_opt.startswith("Continuar") and campaigns_list:
        with c_camp_2:
            chosen_cid = st.selectbox(
                "Campaña registrada:",
                options=[c["campaign_id"] for c in campaigns_list],
                format_func=lambda cid: next(
                    f"{c['campaign_id']} ({c['seed_name']} | Rondas: {c['rounds']})"
                    for c in campaigns_list
                    if c["campaign_id"] == cid
                ),
                key="p6_existing_cid",
            )
            selected_existing_camp = next(
                (c for c in campaigns_list if c["campaign_id"] == chosen_cid), None
            )
            if selected_existing_camp:
                default_campaign_id = str(selected_existing_camp["campaign_id"])
                default_round_num = int(selected_existing_camp["latest_round"]) + 1
    else:
        with c_camp_2:
            default_campaign_id = st.text_input(
                "ID de nueva campaña (vacío = autogenerar):",
                value="",
                key="p6_new_cid",
            )

    if selected_existing_camp and selected_existing_camp.get("has_calibrator"):
        cal_file = resolve_campaign_calibrator_path(Path(selected_existing_camp["campaign_dir"]))
        if cal_file is not None:
            try:
                cal_preview = FamilyCalibrator.load(cal_file)
                c_sum = cal_preview.get_summary_dict()
                ep_msgs = [
                    f"**{ep}**: {st_d.get('status_message', '')}"
                    for ep, st_d in c_sum.get("endpoints", {}).items()
                ]
                st.success(
                    f"Calibrador de familia activo para `{default_campaign_id}` (Rondas ajustadas: "
                    f"{c_sum.get('fitted_rounds', [])}).\n\n" + " | ".join(ep_msgs)
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                st.warning(f"No se pudo previsualizar calibrador previo: {exc}")

    # Selección de secuencia semilla
    seed_src_col1, seed_src_col2 = st.columns([1.0, 1.5])
    with seed_src_col1:
        seed_input_src = st.radio(
            "Origen de la secuencia semilla:",
            options=["Desde Peptide Pool activo", "Ingresar FASTA / Modificada"],
            index=0 if peptide_pool else 1,
            key="p6_seed_src",
        )

    seed_raw_val = ""
    seed_name_val = "Seed_Peptide"
    seed_locks_default: List[int] = []
    if seed_input_src == "Desde Peptide Pool activo" and peptide_pool:
        with seed_src_col2:
            pool_by_id = {r.id: r for r in peptide_pool if r.canonical_sequence}
            chosen_pool_id = st.selectbox(
                "Péptido semilla del pool:",
                options=list(pool_by_id.keys()),
                format_func=lambda rid: (
                    f"{pool_by_id[rid].name} (Gen_{pool_by_id[rid].generation} | "
                    f"{pool_by_id[rid].descriptors.length} aa | {pool_by_id[rid].raw_sequence})"
                ),
                key="p6_pool_seed_id",
            )
            chosen_rec = pool_by_id[chosen_pool_id]
            seed_raw_val = chosen_rec.raw_sequence or chosen_rec.canonical_sequence
            seed_name_val = chosen_rec.name
            seed_locks_default = list(chosen_rec.locked_positions or [])
    else:
        with seed_src_col2:
            default_seq = (
                selected_existing_camp["seed_raw_sequence"]
                if selected_existing_camp and selected_existing_camp.get("seed_raw_sequence")
                else "GFLDIVKGVGKVALGAVSKLFGGKAAK"
            )
            seed_name_val = st.text_input(
                "Nombre de la semilla:",
                value=(
                    selected_existing_camp["seed_name"]
                    if selected_existing_camp
                    else "Seed_Peptide"
                ),
                key="p6_seed_name_txt",
            )
            seed_raw_val = st.text_input(
                "Secuencia semilla (FASTA o anotada ej. Ac-...-NH2, [dK], [Orn]):",
                value=default_seq,
                key="p6_seed_raw_txt",
            )

    # Posiciones bloqueadas manuales (ninguna bloqueada por defecto salvo las ya marcadas en el pool)
    can_preview, _ = parse_modified_sequence_string(seed_raw_val, monomer_dict=monomer_dict) if seed_raw_val.strip() else ("", None)
    if can_preview:
        all_pos = list(range(1, len(can_preview) + 1))
        locked_pos_sel = st.multiselect(
            "Posiciones bloqueadas manualmente (conservación obligatoria — vacío por defecto):",
            options=all_pos,
            default=[p for p in seed_locks_default if p in all_pos],
            format_func=lambda p: f"Pos {p} ({can_preview[p - 1]})",
            key="p6_locked_pos",
        )
    else:
        locked_pos_sel = []

    st.markdown("#### Parámetros de Ronda y Espacio Químico Permitido")
    p_col1, p_col2, p_col3, p_col4 = st.columns([1.2, 0.8, 0.8, 0.8])
    with p_col1:
        t_mode_choice = st.selectbox(
            "Perfil de priorización:",
            options=["AMP_FOCUSED", "MIXED_DUAL", "ACP_FOCUSED"],
            format_func=lambda m: {
                "AMP_FOCUSED": "AMP-first (AMP + Seguridad | Canal ACP en paralelo)",
                "MIXED_DUAL": "Dual Balanceado (AMP + ACP + Seguridad)",
                "ACP_FOCUSED": "ACP-first (Antitumoral + Seguridad | AMP en paralelo)",
            }[m],
            index=0,
            key="p6_target_mode",
        )
    with p_col2:
        round_num_inp = st.number_input("Ronda Nº:", min_value=1, max_value=20, value=default_round_num, step=1, key="p6_round_num")
    with p_col3:
        batch_size_inp = st.slider("Tamaño lote (síntesis):", min_value=6, max_value=10, value=8, step=1, key="p6_batch_size")
    with p_col4:
        max_mut_inp = st.slider("Máx. mutaciones:", min_value=1, max_value=5, value=5, step=1, key="p6_max_mut")

    st.markdown("**Casillas de Espacio Químico permitido al mutar:**")
    q_c1, q_c2, q_c3, q_c4, q_c5 = st.columns(5)
    with q_c1:
        st.checkbox("L-aa canónicos (base)", value=True, disabled=True, key="p6_chk_l_aa")
    with q_c2:
        chk_amidation = st.checkbox("Amidación C-term (-NH2)", value=True, key="p6_chk_nh2")
    with q_c3:
        chk_d_aa = st.checkbox("D-aa puntuales", value=True, key="p6_chk_daa")
    with q_c4:
        chk_acetylation = st.checkbox("Acetilación N-term (Ac-)", value=False, key="p6_chk_ac")
    with q_c5:
        chk_nnaa = st.checkbox("NNAAs (Orn/Aib/Dab/Nle)", value=False, key="p6_chk_nnaa")

    d_trigger_mode = "conditional_bottleneck"
    if chk_d_aa:
        d_trigger_mode = st.radio(
            "Política de activación de D-aminoácidos:",
            options=["conditional_bottleneck", "always"],
            format_func=lambda x: (
                "Condicional: solo si HC50 o vulnerabilidad proteolítica lo exigen (Recomendado)"
                if x == "conditional_bottleneck"
                else "Permitir siempre en Motor A y Motor B"
            ),
            horizontal=True,
            key="p6_daa_trigger",
        )

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        use_conformal_chk = st.checkbox(
            "Usar Suite Conformal PLM 90% + AD",
            value=DEFAULT_MODEL_PATH.exists(),
            disabled=not DEFAULT_MODEL_PATH.exists(),
            key="p6_use_conformal",
        )
    with f_col2:
        use_pub_chk = st.checkbox(
            "Ejecutar modelos publicados locales en Top-20",
            value=True,
            key="p6_use_pub_models",
        )
    with f_col3:
        backend_3d_opts = (
            ["esmfold_local", "auto", "idealized"] if HAS_LOCAL_ESMFOLD else ["auto", "idealized"]
        )
        backend_3d_sel = st.selectbox(
            "Validación 3D Top-12:",
            options=backend_3d_opts + ["disabled"],
            format_func=lambda b: {
                "esmfold_local": "ESMFold Local (GPU/CPU + caché)",
                "auto": "ESMFold API Remota + caché",
                "idealized": "Hélice 3D Idealizada (Rápido offline)",
                "disabled": "Omitir validación 3D",
            }[b],
            index=0,
            key="p6_3d_backend",
        )

    if st.button("🤖 Ejecutar Ronda Automática DBTL", type="primary", width="stretch", key="btn_run_autopilot"):
        if not can_preview or len(can_preview) < 5:
            st.error("Ingresa una secuencia semilla válida de al menos 5 aminoácidos.")
        else:
            chem_opts = ChemicalSpaceOptions(
                allow_canonical_l=True,
                allow_c_term_amidation=bool(chk_amidation),
                allow_conditional_d_aa=bool(chk_d_aa),
                d_aa_trigger_mode=d_trigger_mode,
                allow_n_term_acetylation=bool(chk_acetylation),
                allow_nnaas=bool(chk_nnaa),
            )
            conformal_suite_obj = st.session_state.get("conformal_plm_suite")
            if use_conformal_chk and conformal_suite_obj is None and DEFAULT_MODEL_PATH.exists():
                try:
                    loaded_s = ConformalPLMPredictorSuite.load(DEFAULT_MODEL_PATH)
                    if getattr(loaded_s, "is_fitted", False):
                        conformal_suite_obj = loaded_s
                        st.session_state["conformal_plm_suite"] = loaded_s
                except Exception as exc:
                    st.warning(f"No se pudo cargar suite Conformal PLM: {exc}")

            ap_cfg = AutopilotConfig(
                seed_raw_sequence=seed_raw_val.strip(),
                seed_name=seed_name_val.strip() or "Seed_Peptide",
                campaign_id=default_campaign_id.strip(),
                round_num=int(round_num_inp),
                locked_positions=list(locked_pos_sel),
                targeting_mode=t_mode_choice,
                batch_size=int(batch_size_inp),
                max_mutations=int(max_mut_inp),
                chemical_space=chem_opts,
                enable_published_models=bool(use_pub_chk),
                enable_3d_validation=(backend_3d_sel != "disabled"),
                structure_3d_backend=(backend_3d_sel if backend_3d_sel != "disabled" else "idealized"),
                filter_cfg=st.session_state.get("filter_config"),
            )

            with st.status("Ejecutando agente Autopilot DBTL...", expanded=True) as status_box:
                def _cb(msg: str, frac: float) -> None:
                    status_box.write(f"`[{int(frac * 100):3d}%]` {msg}")

                res_ap = run_autopilot_round(
                    config=ap_cfg,
                    vault_db=vault_db,
                    conformal_suite=conformal_suite_obj if use_conformal_chk else None,
                    plm_engine=get_cached_plm_engine() if use_conformal_chk else None,
                    progress_callback=_cb,
                )
                status_box.update(
                    label=f"Campaña `{res_ap.campaign_id}` — Ronda {res_ap.round_num} completada ✅",
                    state="complete",
                )
            st.session_state["p6_last_autopilot_result"] = res_ap

    last_res: Optional[AutopilotRoundResult] = st.session_state.get("p6_last_autopilot_result")
    if last_res is not None:
        st.divider()
        st.markdown(
            f"#### Resultados de Campaña `{last_res.campaign_id}` — Ronda {last_res.round_num}"
        )
        if last_res.warnings:
            for wm in last_res.warnings:
                st.warning(wm)

        d_rep = last_res.diagnosis
        st.markdown("**Diagnóstico de la Semilla y Cuellos de Botella**")
        st.caption("Severidad de cuello de botella: `0.00` = Óptimo (sin problema) → `1.00` = Crítico.")
        b_items = list(d_rep.bottlenecks.items())
        b_cols = st.columns(len(b_items))
        for col_b, (bk, bval) in zip(b_cols, b_items, strict=False):
            if bval < 0.20:
                d_txt, d_col = "OK", "off"
            elif bval < 0.50:
                d_txt, d_col = "Atención", "normal"
            else:
                d_txt, d_col = "Crítico", "inverse"
            col_b.metric(bk.replace("_", " ").title(), f"{bval:.2f}", delta=d_txt, delta_color=d_col)
        st.info("Acciones activadas: " + " | ".join(d_rep.planned_actions))

        snap_json_p = last_res.exported_files.get("prediction_snapshot_json")
        snap_rows = json.loads(snap_json_p.read_text(encoding="utf-8")) if snap_json_p and snap_json_p.exists() else []
        if snap_rows:
            st.markdown("**Lote Estructurado Seleccionado para Síntesis Experimental**")
            df_batch = pd.DataFrame(
                [
                    {
                        "Rank": r["batch_rank"],
                        "Rol DBTL": r["role"],
                        "Nombre": r["name"],
                        "Secuencia": r["raw_sequence"],
                        "Mutaciones": r["mutations_from_seed"] or "-",
                        "Est. MIC (µM)": r["estimated_mic_um"],
                        "HC50 (µM)": r["hc50_um"],
                        "Tox+Hemo": r["tox_hemo_sum"],
                        "Est. IC50 ACP (µM)": r["estimated_ic50_um"],
                        "SI": r["selectivity_index"],
                        "Deseabilidad": r["desirability_score"],
                        "Des. Cons.": r["conservative_desirability"],
                        "AD": r["ad_status"],
                        "pLDDT 3D": (
                            f"{r['mean_plddt_3d']:.1f}"
                            if r.get("mean_plddt_3d") is not None
                            else ("Idealizado 3D" if r.get("structure_3d_is_fallback") else "Sin 3D")
                        ),
                        "Brechas Químicas": "; ".join(r["chemistry_gap_flags"]) or "Ninguna",
                    }
                    for r in snap_rows
                ]
            )
            st.dataframe(style_numeric_dataframe(df_batch), width="stretch")

        dl_c1, dl_c2, dl_c3, dl_c4 = st.columns(4)
        with dl_c1:
            p_syn = last_res.exported_files.get("synthesis_order_sheet")
            if p_syn and p_syn.exists():
                st.download_button(
                    "⬇️ Orden de Síntesis (CSV)",
                    data=p_syn.read_bytes(),
                    file_name=p_syn.name,
                    mime="text/csv",
                    width="stretch",
                    key="p6_dl_synth",
                )
        with dl_c2:
            p_tpl = last_res.exported_files.get("wetlab_template")
            if p_tpl and p_tpl.exists():
                st.download_button(
                    "⬇️ Plantilla Wet-Lab (CSV)",
                    data=p_tpl.read_bytes(),
                    file_name=p_tpl.name,
                    mime="text/csv",
                    width="stretch",
                    key="p6_dl_tpl",
                )
        with dl_c3:
            p_md = last_res.exported_files.get("round_report")
            if p_md and p_md.exists():
                st.download_button(
                    "⬇️ Reporte de Ronda (MD)",
                    data=p_md.read_bytes(),
                    file_name=p_md.name,
                    mime="text/markdown",
                    width="stretch",
                    key="p6_dl_md",
                )
        with dl_c4:
            if st.button("📥 Cargar lote al Peptide Pool activo", width="stretch", key="p6_push_to_pool"):
                new_recs = [m.record for m in last_res.batch_members]
                unique_new, skipped = deduplicate_records_by_chemistry(
                    st.session_state["peptide_pool"], new_recs
                )
                for rec_n in unique_new:
                    st.session_state["peptide_pool"].append(rec_n)
                    ensure_generation_active(rec_n.generation)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success(f"Añadidos {len(unique_new)} péptido(s) al pool activo ({skipped} ya existían).")
                st.rerun()

with tab_cal:
    campaigns_now = list_campaigns(DEFAULT_CAMPAIGNS_ROOT)
    if not campaigns_now:
        st.info("Aún no existen campañas registradas. Ejecuta primero una ronda en la Pestaña 1.")
    else:
        vc1, vc2 = st.columns([1.4, 0.8])
        with vc1:
            val_cid = st.selectbox(
                "Campaña a validar:",
                options=[c["campaign_id"] for c in campaigns_now],
                format_func=lambda cid: next(
                    f"{c['campaign_id']} ({c['seed_name']} | Rondas: {c['rounds']})"
                    for c in campaigns_now
                    if c["campaign_id"] == cid
                ),
                key="p6_val_cid",
            )
        camp_info = next(c for c in campaigns_now if c["campaign_id"] == val_cid)
        camp_dir = Path(camp_info["campaign_dir"])
        with vc2:
            val_round = st.selectbox(
                "Ronda:",
                options=camp_info["rounds"],
                index=len(camp_info["rounds"]) - 1,
                key="p6_val_round",
            )

        round_bundle = load_campaign_round(camp_dir, int(val_round))
        snap_r = round_bundle.get("snapshot", [])

        st.markdown("#### Ingestar Resultados Experimentales de la Ronda")
        wl_src_opt = st.radio(
            "Fuente del CSV experimental:",
            options=["Subir archivo CSV", "Pegar CSV"],
            horizontal=True,
            key="p6_val_csv_src",
        )
        csv_payload = ""
        if wl_src_opt == "Subir archivo CSV":
            up_csv = st.file_uploader(
                "Sube el CSV completado con mediciones reales (acepta `>128`, `<2`, `uM`, `ug/mL`):",
                type=["csv", "tsv"],
                key="p6_val_csv_up",
            )
            if up_csv is not None:
                csv_payload = up_csv.read().decode("utf-8", errors="replace")
        else:
            sample_rows = []
            if snap_r:
                for sr in snap_r[:3]:
                    sample_rows.append(f"{val_cid},{val_round},{val_cid}-R{val_round},{sr['name']},{sr['raw_sequence']},MIC,E. coli ATCC 25922,8.0,uM,Ejemplo")
                    sample_rows.append(f"{val_cid},{val_round},{val_cid}-R{val_round},{sr['name']},{sr['raw_sequence']},HC50,hRBC,>128,uM,Ejemplo")
            csv_payload = st.text_area(
                "CSV experimental (largo o resumen):",
                value="campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
                + "\n".join(sample_rows),
                height=160,
                key="p6_val_csv_txt",
            )

        retrain_global_chk = st.checkbox(
            "Recalibrar también Suite Conformal PLM global tras ingestar en Bóveda",
            value=False,
            key="p6_val_retrain_global",
        )
        if st.button("📊 Validar contra Snapshot y Calibrar Familia (LOOCV)", type="primary", key="btn_p6_validate"):
            if not csv_payload.strip():
                st.error("Proporciona un CSV con mediciones experimentales válidas.")
            else:
                try:
                    with st.spinner("Evaluando Scorecard por familia y ejecutando calibración LOOCV..."):
                        val_res = ingest_campaign_wetlab_results(
                            campaign_dir=camp_dir,
                            round_num=int(val_round),
                            csv_text=csv_payload,
                            vault=vault_db,
                            assay_log_path=DEFAULT_WETLAB_DB_PATH,
                            retrain_global_suite=bool(retrain_global_chk),
                            engine=get_cached_plm_engine() if retrain_global_chk else None,
                        )
                    st.session_state["vault_version"] += 1
                    st.success(
                        f"Validación de Ronda {val_round} completada ({val_res['scorecard'].n_matched_peptides} péptidos emparejados) "
                        "y `FamilyCalibrator` actualizado ✅."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error al validar o calibrar la ronda: {exc}")

        # Mostrar Scorecard y Auditoría LOOCV si ya fue validada
        round_bundle = load_campaign_round(camp_dir, int(val_round))
        val_saved = round_bundle.get("validation")
        if val_saved:
            st.divider()
            st.markdown(f"#### Scorecard Experimental — Ronda {val_round}")
            m_amp = val_saved.get("amp_metrics", {})
            m_saf = val_saved.get("safety_metrics", {})
            m_acp = val_saved.get("acp_metrics", {})

            sc_1, sc_2, sc_3 = st.columns(3)
            with sc_1:
                st.markdown("**🦠 Canal AMP (GM-MIC)**")
                if m_amp.get("status") == "evaluated":
                    st.metric("MAE log10(MIC)", f"{m_amp.get('mae_log10', 0.0):.3f}")
                    st.metric("Spearman ρ", f"{m_amp.get('spearman_rho') if m_amp.get('spearman_rho') is not None else 'N/A'}")
                    st.metric("Mejor GM-MIC / Ganancia vs Semilla", f"{m_amp.get('best_gm_mic_um', '-')} µM ({m_amp.get('fold_improvement_vs_seed', '-')}×)")
                else:
                    st.info("Sin mediciones MIC en esta ronda.")
            with sc_2:
                st.markdown("**🛡️ Canal Seguridad (HC50 / PBMCs)**")
                if m_saf.get("status") == "evaluated":
                    st.metric("MAE log10(HC50)", f"{m_saf.get('hc50_mae_log10', 0.0):.3f}")
                    cov = m_saf.get("conformal_hc50_coverage")
                    st.metric("Cobertura Conformal HC50", f"{cov * 100:.1f}%" if cov is not None else "N/A")
                    st.metric("Mejor SI Experimental", f"{m_saf.get('best_experimental_si', '-')}")
                else:
                    st.info("Sin mediciones HC50 en esta ronda.")
            with sc_3:
                st.markdown("**🎯 Canal Paralelo ACP (Tumor IC50)**")
                if m_acp.get("status") == "evaluated":
                    st.metric("MAE log10(IC50)", f"{m_acp.get('mae_log10', 0.0):.3f}")
                    st.metric("Spearman ρ ACP", f"{m_acp.get('spearman_rho') if m_acp.get('spearman_rho') is not None else 'N/A'}")
                    st.metric("Mejor GM-IC50", f"{m_acp.get('best_gm_ic50_um', '-')} µM")
                else:
                    st.info("Canal ACP en espera: añade filas `IC50_TUMOR` para activarlo automáticamente.")

            matched_rows = val_saved.get("matched_rows", [])
            if matched_rows:
                st.markdown("**Comparativa Predicho (Snapshot) vs Medido (Wet-Lab)**")
                st.dataframe(style_numeric_dataframe(pd.DataFrame(matched_rows)), width="stretch")

            bench_rows = val_saved.get("per_predictor_benchmark", [])
            if bench_rows:
                st.markdown("**Benchmark por Predictor Individual en esta Familia**")
                st.dataframe(style_numeric_dataframe(pd.DataFrame(bench_rows)), width="stretch")

        audit_hist = round_bundle.get("calibration_audit", [])
        if audit_hist:
            st.divider()
            st.markdown("#### Calibración Específica de Familia (Compuerta LOOCV Pre vs Post)")
            latest_aud = audit_hist[-1]
            eps = latest_aud.get("endpoints", {})
            ep_rows = []
            for ep_k, ep_d in eps.items():
                ep_rows.append(
                    {
                        "Endpoint": ep_k,
                        "N": ep_d.get("n_samples"),
                        "Nivel 1 Activo": "✅" if ep_d.get("level1_active") else "No",
                        "Nivel 2 Activo": "✅" if ep_d.get("level2_active") else "No",
                        "MAE LOOCV Base": ep_d.get("base_loocv_mae_log10"),
                        "MAE LOOCV Post": ep_d.get("final_loocv_mae_log10"),
                        "q90 Local (log10)": ep_d.get("local_conformal_q_log10"),
                        "Diagnóstico LOOCV": ep_d.get("status_message"),
                    }
                )
            if ep_rows:
                st.dataframe(style_numeric_dataframe(pd.DataFrame(ep_rows)), width="stretch")

            # Curva evolutiva entre rondas si hay datos
            chart_x: List[str] = []
            chart_base: List[float] = []
            chart_post: List[float] = []
            for aud in audit_hist:
                r_lbl = f"R{aud.get('round_num', '?')}"
                for ep_name in ("amp_mic", "hc50"):
                    ep_info = aud.get("endpoints", {}).get(ep_name)
                    if ep_info and ep_info.get("base_loocv_mae_log10") is not None:
                        chart_x.append(f"{r_lbl} ({ep_name})")
                        chart_base.append(float(ep_info["base_loocv_mae_log10"]))
                        chart_post.append(float(ep_info["final_loocv_mae_log10"]))
            if chart_x:
                fig_cal = go.Figure()
                fig_cal.add_bar(name="Base sin calibrar (MAE log10)", x=chart_x, y=chart_base, marker_color="#94A3B8")
                fig_cal.add_bar(name="Calibrado LOOCV Familia (MAE log10)", x=chart_x, y=chart_post, marker_color="#10B981")
                fig_cal.update_layout(
                    barmode="group",
                    template="plotly_dark",
                    height=340,
                    title="Reducción de Error LOOCV Pre vs Post Calibración de Familia",
                    yaxis_title="MAE en log10(µM) (menor es mejor)",
                )
                st.plotly_chart(fig_cal, width="stretch")
