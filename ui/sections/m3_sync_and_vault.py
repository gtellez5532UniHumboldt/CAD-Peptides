"""Secciones del Módulo 3: sincronización con APIs, bóveda DuckDB y búsqueda k-NN."""

from __future__ import annotations

import uuid
from typing import List

import pandas as pd
import streamlit as st

from src.database_mod3 import (
    DB_DESCRIPTOR_COLUMNS,
    DEFAULT_KNN_FEATURES,
    AsyncDatabaseSyncClient,
    find_nearest_neighbors,
    plot_knn_distance_comparison,
)
from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS, enrich_peptide_record
from src.ingest_panel0 import parse_modified_sequence_string
from src.models import PeptideRecord
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import ensure_generation_active, invalidate_derived_caches


def render_m3_vault_metrics_and_sync(ctx: ActivePageContext, df_vault_all: pd.DataFrame) -> None:
    st.markdown(
        f"#### 1. Bóveda Analítica Local (`{ctx.vault_db.db_path.name}` — Motor: {ctx.vault_db.backend_name}) y Sincronización Asíncrona"
    )
    cat_counts = df_vault_all["activity_category"].value_counts().to_dict() if not df_vault_all.empty else {}
    m_db1, m_db2, m_db3, m_db4, m_db5 = st.columns(5)
    m_db1.metric("Total Bóveda", len(df_vault_all))
    m_db2.metric("Dual AMP+ACP", cat_counts.get("Dual AMP+ACP", 0))
    m_db3.metric("ACP", cat_counts.get("ACP", 0))
    m_db4.metric("AMP", cat_counts.get("AMP", 0))
    m_db5.metric("Hemolytic/Toxic", cat_counts.get("Hemolytic/Toxic", 0))

    if not df_vault_all.empty:
        n_mic_db = int(df_vault_all["reported_mic_um"].notna().sum()) if "reported_mic_um" in df_vault_all.columns else 0
        n_ic50_db = int(df_vault_all["reported_ic50_um"].notna().sum()) if "reported_ic50_um" in df_vault_all.columns else 0
        n_hc50_db = int(df_vault_all["reported_hc50_um"].notna().sum()) if "reported_hc50_um" in df_vault_all.columns else 0
        st.caption(
            f"Evidencia cuantitativa experimental en bóveda: **MIC**=`{n_mic_db}` | "
            f"**IC50**=`{n_ic50_db}` | **HC50**=`{n_hc50_db}` registros (µM)."
        )

    c_sync_opt1, c_sync_opt2, c_sync_opt3, c_sync_opt4 = st.columns([0.9, 0.9, 0.9, 1.1])
    with c_sync_opt1:
        chk_sync_dbaasp = st.checkbox("DBAASP v3", value=True, key="m3_chk_sync_dbaasp")
        chk_sync_apd3 = st.checkbox("APD3 FASTA", value=False, key="m3_chk_sync_apd3")
    with c_sync_opt2:
        chk_sync_dramp = st.checkbox("DRAMP FASTA", value=False, key="m3_chk_sync_dramp")
        chk_sync_cancerppd = st.checkbox("CancerPPD 2.0", value=False, key="m3_chk_sync_cancerppd")
    with c_sync_opt3:
        num_sync_limit = st.number_input("Lote remoto:", min_value=10, max_value=200, value=30, step=10, key="m3_num_sync_limit")
    with c_sync_opt4:
        num_sync_offset = st.number_input("Offset DBAASP:", min_value=0, max_value=10000, value=0, step=30, key="m3_num_sync_offset")
    dbaasp_tg_choice = st.selectbox(
        "Filtro target DBAASP v3 (descarga fichas `/peptides/{id}` con HC50/MIC/IC50):",
        options=["All", "Mammalian Cell", "Cancer"],
        index=0,
        key="m3_dbaasp_tg_sel",
    )

    col_btn_sync, col_btn_recalc = st.columns(2)
    with col_btn_sync:
        if st.button("🔄 Sincronizar APIs (DBAASP v3 / APD3 / CancerPPD / DRAMP) + data/dbs_raw/", type="primary", width="stretch"):
            sync_client = AsyncDatabaseSyncClient(ctx.vault_db, timeout_sec=12.0)
            ctx.state.last_sync_report = sync_client.sync_all_blocking(
                max_remote_records=int(num_sync_limit),
                enable_dramp=bool(chk_sync_dramp),
                dbaasp_offset=int(num_sync_offset),
                enable_dbaasp=bool(chk_sync_dbaasp),
                enable_apd3=bool(chk_sync_apd3),
                enable_cancerppd=bool(chk_sync_cancerppd),
                dbaasp_target_group=None if dbaasp_tg_choice == "All" else dbaasp_tg_choice,
            )
            ctx.state.vault_version += 1
            st.rerun()
    with col_btn_recalc:
        if st.button("🧮 Recalcular Descriptores M1 en Lote (Forzar)", width="stretch"):
            scan_res = ctx.vault_db.ingest_raw_directory(force_recalculate=True)
            ctx.state.vault_version += 1
            st.success(f"Descriptores M1 recalculados para {scan_res['total_in_vault']} secuencias en la bóveda.")
            st.rerun()

    rep = ctx.state.last_sync_report
    if rep:
        fb_badge = " ⚠️ (Fallback local usado)" if rep.get("used_fallback") else " ✅ (Live API)"
        st.info(
            f"**Reporte de Sincronización Asíncrona{fb_badge}:** "
            + " | ".join(rep.get("messages", []))
            + f" (+{rep.get('new_remote_entries', 0)} nuevas remotas | Total en bóveda: **{rep.get('total_in_vault', len(df_vault_all))}**)."
        )


def render_m3_file_import(ctx: ActivePageContext) -> None:
    st.markdown("#### 📥 Importar Archivo Local a la Bóveda (`.fasta`, `.csv`, `.tsv`)")
    col_up_src, col_up_cat = st.columns(2)
    with col_up_src:
        up_source_name = st.selectbox("Fuente de Base de Datos:", options=["APD3", "CancerPPD", "DBAASP", "DRAMP", "CAMPr4", "CustomDB"], index=0)
    with col_up_cat:
        up_default_cat = st.selectbox("Categoría por defecto (si no viene en columna):", options=["Dual AMP+ACP", "ACP", "AMP", "Hemolytic/Toxic"], index=0)
    db_uploaded_file = st.file_uploader(
        "Subir archivo de secuencias para precalcular descriptores M1 en lote:",
        type=["csv", "tsv", "fasta", "fa", "txt"],
        key="db_mod3_uploader",
    )
    if st.button("📥 Ingestar Archivo en PeptideVaultDB", width="stretch") and db_uploaded_file is not None:
        raw_text = db_uploaded_file.read().decode("utf-8", errors="ignore")
        parsed_rows = ctx.vault_db.parse_file_content(
            content=raw_text, filename=db_uploaded_file.name, default_source=up_source_name, default_category=up_default_cat
        )
        n_added = ctx.vault_db.ingest_raw_records(parsed_rows, force_recalculate=True)
        ctx.state.vault_version += 1
        st.success(f"Se procesaron e indexaron {n_added} secuencias con sus descriptores M1 en la bóveda local.")
        st.rerun()


def render_m3_vault_explorer(ctx: ActivePageContext, df_vault_all: pd.DataFrame) -> None:
    with st.expander("🗄️ Explorar Tabla Completa de la Bóveda Local con Descriptores M1 Precalculados", expanded=False):
        all_sources = sorted(df_vault_all["source_db"].unique().tolist()) if not df_vault_all.empty else []
        all_cats = sorted(df_vault_all["activity_category"].unique().tolist()) if not df_vault_all.empty else []
        c_f_cat, c_f_src = st.columns(2)
        with c_f_cat:
            sel_db_cats = st.multiselect("Filtrar por Categoría de Actividad:", options=all_cats, default=all_cats)
        with c_f_src:
            sel_db_srcs = st.multiselect("Filtrar por Base de Datos de Origen:", options=all_sources, default=all_sources)
        df_vault_filtered = ctx.vault_db.load_dataframe(categories=sel_db_cats or None, sources=sel_db_srcs or None)
        st.dataframe(style_numeric_dataframe(df_vault_filtered), width="stretch")


def render_m3_knn_search(ctx: ActivePageContext, df_vault_all: pd.DataFrame) -> List[str]:
    st.markdown(
        "#### 2. Rastreo de Vecinos Más Cercanos (`k-NN` Fisicoquímico M1 + Homología Global `Biopython` / `Levenshtein`)"
    )
    if not ctx.filtered_pool:
        st.warning("Añade al menos un péptido al Peptide Pool activo para ejecutar la búsqueda k-NN.")
        return list(DEFAULT_KNN_FEATURES)

    col_knn1, col_knn2, col_knn3, col_knn4 = st.columns([1.2, 0.8, 0.8, 1.5])
    pool_knn_by_id = {r.id: r for r in ctx.filtered_pool}
    pool_knn_ids = list(pool_knn_by_id.keys())
    sel_in_knn = [rid for rid in ctx.selected_ids if rid in pool_knn_by_id]
    if sel_in_knn and tuple(sel_in_knn) != ctx.state.raw.get("_m3_knn_last_sel"):
        ctx.state.raw["knn_query_id_sel"] = sel_in_knn[0]
        ctx.state.raw["_m3_knn_last_sel"] = tuple(sel_in_knn)
    elif ctx.state.raw.get("knn_query_id_sel") not in pool_knn_by_id:
        ctx.state.raw["knn_query_id_sel"] = pool_knn_ids[min(1, len(pool_knn_ids) - 1)]

    with col_knn1:
        knn_query_id = st.selectbox(
            "Péptido consulta (Query del Pool Activo):",
            options=pool_knn_ids,
            format_func=lambda rid: f"{pool_knn_by_id[rid].name} (Gen_{pool_knn_by_id[rid].generation} | {rid[:8]})",
            key="knn_query_id_sel",
        )
        knn_query_rec = pool_knn_by_id[knn_query_id]
    with col_knn2:
        k_neighbors_val = st.slider("Número de vecinos (k):", min_value=3, max_value=25, value=10)
    with col_knn3:
        knn_metric_val = st.selectbox("Métrica k-NN:", options=["euclidean", "cosine", "manhattan"], index=0)
    with col_knn4:
        knn_feature_cols = st.multiselect(
            "Descriptores M1 para distancia k-NN (Z-score):",
            options=DB_DESCRIPTOR_COLUMNS,
            default=DEFAULT_KNN_FEATURES,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )

    knn_hits = find_nearest_neighbors(
        query_record=knn_query_rec, db_df=df_vault_all, k=k_neighbors_val, feature_cols=knn_feature_cols, metric=knn_metric_val
    )
    ctx.state.mod3_last_knn_hits = knn_hits

    if knn_hits:
        col_knn_plot, col_knn_table = st.columns([1.05, 1.35])
        with col_knn_plot:
            st.plotly_chart(plot_knn_distance_comparison(knn_query_rec.name, knn_hits), width="stretch")
        with col_knn_table:
            knn_cols = [
                "neighbor_name", "source_db", "activity_category", "descriptor_distance",
                "sequence_identity_pct", "levenshtein_distance", "net_charge_ph7_4",
                "mu_h", "hydrophobic_ratio", "aliphatic_index", "boman_index",
                "reported_mic_um", "reported_ic50_um", "reported_hc50_um", "sequence",
            ]
            with st.container():
                st.dataframe(style_numeric_dataframe(pd.DataFrame([h.__dict__ for h in knn_hits])[knn_cols]), width="stretch")

            opt_labels = [f"{h.neighbor_name} ({h.source_db} | {h.activity_category}) — {h.sequence}" for h in knn_hits]
            neighbor_to_add = st.selectbox(
                "Incorporar un vecino de la base de datos al Pool Activo como semilla:", options=opt_labels
            )
            if st.button("➕ Añadir Vecino Seleccionado al Peptide Pool", width="stretch"):
                hit_obj = knn_hits[opt_labels.index(neighbor_to_add)]
                can_s, c_info = parse_modified_sequence_string(hit_obj.sequence, input_format="FASTA", monomer_dict=ctx.monomer_dict)
                new_db_rec = PeptideRecord(
                    id=f"db_{hit_obj.db_id}_{uuid.uuid4().hex[:4]}",
                    name=hit_obj.neighbor_name,
                    raw_sequence=hit_obj.sequence,
                    canonical_sequence=can_s,
                    parent_id=knn_query_rec.id,
                    generation=0,
                    origin_module=f"Mod3_{hit_obj.source_db}",
                    locked_positions=[],
                    chem_info=c_info,
                    notes=f"Referencia {hit_obj.source_db} ({hit_obj.activity_category}): {hit_obj.target_organisms}",
                )
                enrich_peptide_record(new_db_rec, monomer_dict=ctx.monomer_dict, filter_cfg=ctx.filter_config)
                ctx.peptide_pool.append(new_db_rec)
                ensure_generation_active(0)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in ctx.peptide_pool])
                st.success(f"Se incorporó '{hit_obj.neighbor_name}' al Peptide Pool activo.")
                st.rerun()

    return knn_feature_cols
