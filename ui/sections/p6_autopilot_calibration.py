"""Sección del Panel 6: Validación y Calibración Wet-Lab por Familia (R1 → R2 → R3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.active_learning import (
    DEFAULT_WETLAB_DB_PATH,
    build_wetlab_example_workbook_bytes,
    excel_bytes_to_csv_text,
)
from src.autopilot_agent import DEFAULT_CAMPAIGNS_ROOT, list_campaigns, load_campaign_round
from src.models import PeptideRecord
from src.wetlab_calibration import ingest_campaign_wetlab_results
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import get_cached_plm_engine


def _render_p6_saved_scorecard(val_saved: Dict[str, Any], val_round: int) -> None:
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

    if val_saved.get("matched_rows"):
        st.markdown("**Comparativa Predicho (Snapshot) vs Medido (Wet-Lab)**")
        st.dataframe(style_numeric_dataframe(pd.DataFrame(val_saved["matched_rows"])), width="stretch")
    if val_saved.get("per_predictor_benchmark"):
        st.markdown("**Benchmark por Predictor Individual en esta Familia**")
        st.dataframe(style_numeric_dataframe(pd.DataFrame(val_saved["per_predictor_benchmark"])), width="stretch")


def _render_p6_loocv_audit(audit_hist: List[Dict[str, Any]]) -> None:
    st.divider()
    st.markdown("#### Calibración Específica de Familia (Compuerta LOOCV Pre vs Post)")
    latest_aud = audit_hist[-1]
    ep_rows = [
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
        for ep_k, ep_d in latest_aud.get("endpoints", {}).items()
    ]
    if ep_rows:
        st.dataframe(style_numeric_dataframe(pd.DataFrame(ep_rows)), width="stretch")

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
            barmode="group", template="plotly_dark", height=340,
            title="Reducción de Error LOOCV Pre vs Post Calibración de Familia",
            yaxis_title="MAE en log10(µM) (menor es mejor)",
        )
        st.plotly_chart(fig_cal, width="stretch")


def render_p6_calibration_tab(ctx: ActivePageContext) -> None:
    campaigns_now = list_campaigns(DEFAULT_CAMPAIGNS_ROOT)
    if not campaigns_now:
        st.info("Aún no existen campañas registradas. Ejecuta primero una ronda en la Pestaña 1.")
        return

    vc1, vc2 = st.columns([1.4, 0.8])
    with vc1:
        val_cid = st.selectbox(
            "Campaña a validar:",
            options=[c["campaign_id"] for c in campaigns_now],
            format_func=lambda cid: next(
                f"{c['campaign_id']} ({c['seed_name']} | Rondas: {c['rounds']})"
                for c in campaigns_now if c["campaign_id"] == cid
            ),
            key="p6_val_cid",
        )
    camp_info = next(c for c in campaigns_now if c["campaign_id"] == val_cid)
    camp_dir = Path(camp_info["campaign_dir"])
    with vc2:
        val_round = st.selectbox("Ronda:", options=camp_info["rounds"], index=len(camp_info["rounds"]) - 1, key="p6_val_round")

    round_bundle = load_campaign_round(camp_dir, int(val_round))
    snap_r = round_bundle.get("snapshot", [])

    st.markdown("#### Ingestar Resultados Experimentales de la Ronda")
    snap_recs = [
        PeptideRecord(
            id=str(sr.get("name") or ""),
            name=str(sr.get("name") or ""),
            raw_sequence=str(sr.get("raw_sequence") or sr.get("canonical_sequence") or ""),
            canonical_sequence=str(sr.get("canonical_sequence") or sr.get("raw_sequence") or ""),
        )
        for sr in (snap_r or [])
    ]
    st.download_button(
        label=f"📊 Descargar Plantilla Excel (.xlsx) — {val_cid} R{val_round}",
        data=build_wetlab_example_workbook_bytes(
            records=snap_recs or None,
            batch_id=f"{val_cid}-R{val_round}",
            campaign_id=str(val_cid),
            round_num=int(val_round),
            targeting_mode=str(camp_info.get("targeting_mode") or "MIXED_DUAL"),
        ),
        file_name=f"wetlab_plantilla_{val_cid}_R{val_round}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="content",
        key="dl_p6_wl_xlsx",
    )
    wl_src_opt = st.radio(
        "Fuente del archivo experimental:",
        options=["Subir archivo (CSV / Excel .xlsx)", "Pegar CSV"],
        horizontal=True,
        key="p6_val_csv_src",
    )
    csv_payload = ""
    if wl_src_opt != "Pegar CSV":
        up_csv = st.file_uploader(
            "Sube el archivo CSV o Excel (.xlsx) completado con mediciones reales (acepta `>128`, `<2`, `uM`, `ug/mL`):",
            type=["csv", "tsv", "xlsx"],
            key="p6_val_csv_up",
        )
        if up_csv is not None:
            if up_csv.name.lower().endswith(".xlsx"):
                csv_payload = excel_bytes_to_csv_text(up_csv.getvalue())
            else:
                csv_payload = up_csv.read().decode("utf-8", errors="replace")
    else:
        sample_rows = []
        for sr in (snap_r or [])[:3]:
            sample_rows.append(f"{val_cid},{val_round},{val_cid}-R{val_round},{sr['name']},{sr['raw_sequence']},MIC,E. coli ATCC 25922,8.0,uM,Ejemplo")
            sample_rows.append(f"{val_cid},{val_round},{val_cid}-R{val_round},{sr['name']},{sr['raw_sequence']},HC50,hRBC,>128,uM,Ejemplo")
        csv_payload = st.text_area(
            "CSV experimental (largo o resumen):",
            value="campaign_id,round_num,batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n" + "\n".join(sample_rows),
            height=160, key="p6_val_csv_txt",
        )

    retrain_global_chk = st.checkbox(
        "Recalibrar también Suite Conformal PLM global tras ingestar en Bóveda", value=False, key="p6_val_retrain_global"
    )
    if st.button("📊 Validar contra Snapshot y Calibrar Familia (LOOCV)", type="primary", key="btn_p6_validate"):
        if not csv_payload.strip():
            st.error("Proporciona un CSV con mediciones experimentales válidas.")
        else:
            try:
                with st.spinner("Evaluando Scorecard por familia y ejecutando calibración LOOCV..."):
                    val_res = ingest_campaign_wetlab_results(
                        campaign_dir=camp_dir, round_num=int(val_round), csv_text=csv_payload,
                        vault=ctx.vault_db, assay_log_path=DEFAULT_WETLAB_DB_PATH,
                        retrain_global_suite=bool(retrain_global_chk),
                        engine=get_cached_plm_engine() if retrain_global_chk else None,
                    )
                ctx.state.vault_version += 1
                st.success(
                    f"Validación de Ronda {val_round} completada ({val_res['scorecard'].n_matched_peptides} péptidos emparejados) "
                    "y `FamilyCalibrator` actualizado ✅."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Error al validar o calibrar la ronda: {exc}")

    round_bundle = load_campaign_round(camp_dir, int(val_round))
    if round_bundle.get("validation"):
        _render_p6_saved_scorecard(round_bundle["validation"], int(val_round))
    if round_bundle.get("calibration_audit"):
        _render_p6_loocv_audit(round_bundle["calibration_audit"])
