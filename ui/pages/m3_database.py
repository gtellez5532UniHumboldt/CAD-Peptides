"""Página Módulo 3: Bases de Datos Públicas, Bóveda DuckDB, k-NN, Topología KDE/UMAP/SOM y MSA RasMol."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.database_mod3 import (
    DB_DESCRIPTOR_COLUMNS,
    DEFAULT_KNN_FEATURES,
    AsyncDatabaseSyncClient,
    compute_2d_manifold_projection,
    compute_kde_embedding_hotspots,
    compute_som_grid_analysis,
    find_nearest_neighbors,
    plot_chemical_space_manifold_2d,
    plot_kde_chemical_space_hotspots,
    plot_knn_distance_comparison,
    plot_som_kohonen_map,
)
from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS, enrich_peptide_record
from src.ingest_panel0 import parse_modified_sequence_string
from src.models import PeptideRecord
from src.msa_alignment import (
    MSA_BACKENDS,
    MSASequenceInput,
    detect_clustalo_binary,
    plot_msa_conservation_profile,
    plot_msa_identity_matrix,
    render_rasmol_alignment_html,
    run_global_msa,
)
from ui.components import style_numeric_dataframe, sync_pool_plotly_customdata_selection
from ui.state import (
    ensure_generation_active,
    get_active_context,
    get_cached_plm_engine,
    invalidate_derived_caches,
    load_vault_df_cached,
    set_infill_target_point,
)

monomer_dict, peptide_pool, filtered_pool, vault_db, selected_ids = get_active_context()

st.subheader(
    "Módulo 3: Bases de Datos Públicas (DBAASP / DRAMP / APD3 / CancerPPD), "
    "Caché Analítico Local, Vecindad k-NN y Topología UMAP / Kohonen SOM"
)

df_vault_all = load_vault_df_cached(st.session_state["vault_version"])

# 1. Panel de Sincronización Híbrida
col_db_sync1, col_db_sync2 = st.columns([1.35, 1.0])
with col_db_sync1:
    st.markdown(
        f"#### 1. Bóveda Analítica Local (`{vault_db.db_path.name}` — Motor: {vault_db.backend_name}) y Sincronización Asíncrona"
    )
    cat_counts = (
        df_vault_all["activity_category"].value_counts().to_dict()
        if not df_vault_all.empty
        else {}
    )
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
        num_sync_limit = st.number_input(
            "Lote remoto:", min_value=10, max_value=200, value=30, step=10, key="m3_num_sync_limit"
        )
    with c_sync_opt4:
        num_sync_offset = st.number_input(
            "Offset DBAASP:", min_value=0, max_value=10000, value=0, step=30, key="m3_num_sync_offset"
        )
    dbaasp_tg_choice = st.selectbox(
        "Filtro target DBAASP v3 (descarga fichas `/peptides/{id}` con HC50/MIC/IC50):",
        options=["All", "Mammalian Cell", "Cancer"],
        index=0,
        key="m3_dbaasp_tg_sel",
    )

    col_btn_sync, col_btn_recalc = st.columns(2)
    with col_btn_sync:
        if st.button(
            "🔄 Sincronizar APIs (DBAASP v3 / APD3 / CancerPPD / DRAMP) + data/dbs_raw/",
            type="primary",
            width="stretch",
        ):
            sync_client = AsyncDatabaseSyncClient(vault_db, timeout_sec=12.0)
            sync_res = sync_client.sync_all_blocking(
                max_remote_records=int(num_sync_limit),
                enable_dramp=bool(chk_sync_dramp),
                dbaasp_offset=int(num_sync_offset),
                enable_dbaasp=bool(chk_sync_dbaasp),
                enable_apd3=bool(chk_sync_apd3),
                enable_cancerppd=bool(chk_sync_cancerppd),
                dbaasp_target_group=None if dbaasp_tg_choice == "All" else dbaasp_tg_choice,
            )
            st.session_state["last_sync_report"] = sync_res
            st.session_state["vault_version"] += 1
            st.rerun()
    with col_btn_recalc:
        if st.button(
            "🧮 Recalcular Descriptores M1 en Lote (Forzar)",
            width="stretch",
        ):
            scan_res = vault_db.ingest_raw_directory(force_recalculate=True)
            st.session_state["vault_version"] += 1
            st.success(
                f"Descriptores M1 recalculados para {scan_res['total_in_vault']} secuencias en la bóveda."
            )
            st.rerun()

    if "last_sync_report" in st.session_state and st.session_state["last_sync_report"]:
        rep = st.session_state["last_sync_report"]
        fb_badge = " ⚠️ (Fallback local usado)" if rep.get("used_fallback") else " ✅ (Live API)"
        st.info(
            f"**Reporte de Sincronización Asíncrona{fb_badge}:** "
            + " | ".join(rep.get("messages", []))
            + f" (+{rep.get('new_remote_entries', 0)} nuevas remotas | Total en bóveda: **{rep.get('total_in_vault', len(df_vault_all))}**)."
        )

with col_db_sync2:
    st.markdown("#### 📥 Importar Archivo Local a la Bóveda (`.fasta`, `.csv`, `.tsv`)")
    col_up_src, col_up_cat = st.columns(2)
    with col_up_src:
        up_source_name = st.selectbox(
            "Fuente de Base de Datos:",
            options=["APD3", "CancerPPD", "DBAASP", "DRAMP", "CAMPr4", "CustomDB"],
            index=0,
        )
    with col_up_cat:
        up_default_cat = st.selectbox(
            "Categoría por defecto (si no viene en columna):",
            options=["Dual AMP+ACP", "ACP", "AMP", "Hemolytic/Toxic"],
            index=0,
        )
    db_uploaded_file = st.file_uploader(
        "Subir archivo de secuencias para precalcular descriptores M1 en lote:",
        type=["csv", "tsv", "fasta", "fa", "txt"],
        key="db_mod3_uploader",
    )
    if st.button("📥 Ingestar Archivo en PeptideVaultDB", width="stretch") and db_uploaded_file is not None:
        raw_text = db_uploaded_file.read().decode("utf-8", errors="ignore")
        parsed_rows = vault_db.parse_file_content(
            content=raw_text,
            filename=db_uploaded_file.name,
            default_source=up_source_name,
            default_category=up_default_cat,
        )
        n_added = vault_db.ingest_raw_records(parsed_rows, force_recalculate=True)
        st.session_state["vault_version"] += 1
        st.success(
            f"Se procesaron e indexaron {n_added} secuencias con sus descriptores M1 en la bóveda local."
        )
        st.rerun()

with st.expander("🗄️ Explorar Tabla Completa de la Bóveda Local con Descriptores M1 Precalculados", expanded=False):
    all_sources = (
        sorted(df_vault_all["source_db"].unique().tolist())
        if not df_vault_all.empty
        else []
    )
    all_cats = (
        sorted(df_vault_all["activity_category"].unique().tolist())
        if not df_vault_all.empty
        else []
    )
    c_f_cat, c_f_src = st.columns(2)
    with c_f_cat:
        sel_db_cats = st.multiselect(
            "Filtrar por Categoría de Actividad:",
            options=all_cats,
            default=all_cats,
        )
    with c_f_src:
        sel_db_srcs = st.multiselect(
            "Filtrar por Base de Datos de Origen:",
            options=all_sources,
            default=all_sources,
        )
    df_vault_filtered = vault_db.load_dataframe(
        categories=sel_db_cats or None,
        sources=sel_db_srcs or None,
    )
    st.dataframe(style_numeric_dataframe(df_vault_filtered), width="stretch")

st.divider()

# 2. Rastreo de Similitud y Vecindad (k-NN)
st.markdown(
    "#### 2. Rastreo de Vecinos Más Cercanos (`k-NN` Fisicoquímico M1 + Homología Global `Biopython` / `Levenshtein`)"
)
if not filtered_pool:
    st.warning("Añade al menos un péptido al Peptide Pool activo para ejecutar la búsqueda k-NN.")
else:
    col_knn1, col_knn2, col_knn3, col_knn4 = st.columns([1.2, 0.8, 0.8, 1.5])
    pool_knn_by_id = {r.id: r for r in filtered_pool}
    pool_knn_ids = list(pool_knn_by_id.keys())
    sel_in_knn = [rid for rid in selected_ids if rid in pool_knn_by_id]
    if sel_in_knn and tuple(sel_in_knn) != st.session_state.get("_m3_knn_last_sel"):
        st.session_state["knn_query_id_sel"] = sel_in_knn[0]
        st.session_state["_m3_knn_last_sel"] = tuple(sel_in_knn)
    elif st.session_state.get("knn_query_id_sel") not in pool_knn_by_id:
        st.session_state["knn_query_id_sel"] = pool_knn_ids[min(1, len(pool_knn_ids) - 1)]

    with col_knn1:
        knn_query_id = st.selectbox(
            "Péptido consulta (Query del Pool Activo):",
            options=pool_knn_ids,
            format_func=lambda rid: f"{pool_knn_by_id[rid].name} (Gen_{pool_knn_by_id[rid].generation} | {rid[:8]})",
            key="knn_query_id_sel",
        )
        knn_query_rec = pool_knn_by_id[knn_query_id]
    with col_knn2:
        k_neighbors_val = st.slider(
            "Número de vecinos (k):",
            min_value=3,
            max_value=25,
            value=10,
        )
    with col_knn3:
        knn_metric_val = st.selectbox(
            "Métrica k-NN:",
            options=["euclidean", "cosine", "manhattan"],
            index=0,
        )
    with col_knn4:
        knn_feature_cols = st.multiselect(
            "Descriptores M1 para distancia k-NN (Z-score):",
            options=DB_DESCRIPTOR_COLUMNS,
            default=DEFAULT_KNN_FEATURES,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )

    knn_hits = find_nearest_neighbors(
        query_record=knn_query_rec,
        db_df=df_vault_all,
        k=k_neighbors_val,
        feature_cols=knn_feature_cols,
        metric=knn_metric_val,
    )
    st.session_state["mod3_last_knn_hits"] = knn_hits

    if knn_hits:
        col_knn_plot, col_knn_table = st.columns([1.05, 1.35])
        with col_knn_plot:
            fig_knn = plot_knn_distance_comparison(knn_query_rec.name, knn_hits)
            st.plotly_chart(fig_knn, width="stretch")
        with col_knn_table:
            df_knn_hits = pd.DataFrame([h.__dict__ for h in knn_hits])[
                [
                    "neighbor_name",
                    "source_db",
                    "activity_category",
                    "descriptor_distance",
                    "sequence_identity_pct",
                    "levenshtein_distance",
                    "net_charge_ph7_4",
                    "mu_h",
                    "hydrophobic_ratio",
                    "aliphatic_index",
                    "boman_index",
                    "reported_mic_um",
                    "reported_ic50_um",
                    "reported_hc50_um",
                    "sequence",
                ]
            ]
            with st.container():
                st.dataframe(style_numeric_dataframe(df_knn_hits), width="stretch")

            neighbor_to_add = st.selectbox(
                "Incorporar un vecino de la base de datos al Pool Activo como semilla:",
                options=[
                    f"{h.neighbor_name} ({h.source_db} | {h.activity_category}) — {h.sequence}"
                    for h in knn_hits
                ],
            )
            if st.button("➕ Añadir Vecino Seleccionado al Peptide Pool", width="stretch"):
                sel_idx = [
                    f"{h.neighbor_name} ({h.source_db} | {h.activity_category}) — {h.sequence}"
                    for h in knn_hits
                ].index(neighbor_to_add)
                hit_obj = knn_hits[sel_idx]
                can_s, c_info = parse_modified_sequence_string(
                    hit_obj.sequence, input_format="FASTA", monomer_dict=monomer_dict
                )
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
                enrich_peptide_record(
                    new_db_rec,
                    monomer_dict=monomer_dict,
                    filter_cfg=st.session_state["filter_config"],
                )
                st.session_state["peptide_pool"].append(new_db_rec)
                ensure_generation_active(0)
                invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
                st.success(f"Se incorporó '{hit_obj.neighbor_name}' al Peptide Pool activo.")
                st.rerun()

st.divider()

# 3. Topología del Espacio Químico Global (Ejecución lazy del motor seleccionado)
st.markdown(
    "#### 3. Topología del Espacio Químico Global (`UMAP` + `KDE / Convex Hull AD`) y Mapas Autoorganizados (`MiniSom`)"
)
if len(df_vault_all) > 1500:
    st.caption(
        f"⚡ Bóveda grande (`{len(df_vault_all)}` secuencias): k-NN busca sobre el 100% de la bóveda; "
        "UMAP / KDE / SOM proyectan un subconjunto estratificado de 1,500 péptidos priorizando datos MIC/IC50/HC50."
    )
col_top0, col_top1, col_top2, col_top3 = st.columns([1.2, 1.0, 1.1, 0.9])
with col_top0:
    hotspot_engine_mode = st.radio(
        "Motor de detección de zonas subexploradas:",
        options=["kde_hull", "som_legacy"],
        format_func=lambda m: (
            "KDE + Convex Hull AD (Fase 3 — Recomendado)"
            if m == "kde_hull"
            else "Kohonen SOM (Clásico)"
        ),
        index=0,
        key="mod3_hotspot_engine_mode",
    )
    use_plm_in_kde = st.checkbox(
        "Usar embeddings ESM-2 en proyección KDE/UMAP",
        value=False,
        disabled=(hotspot_engine_mode != "kde_hull"),
        key="mod3_use_plm_kde",
        help="Combina descriptores M1 con embeddings ESM-2 8M (caché DuckDB) antes de proyectar UMAP + KDE.",
    )
with col_top1:
    manifold_method = st.selectbox(
        "Método de proyección continua 2D:",
        options=["umap", "tsne", "pca"],
        format_func=lambda m: {
            "umap": "UMAP (DB-fit congelado)",
            "tsne": "t-SNE (Vecindad Estocástica)",
            "pca": "PCA (Componentes Principales)",
        }[m],
        index=0,
    )
with col_top2:
    color_by_manifold = st.selectbox(
        "Colorear mapa 2D por:",
        options=["activity_category"] + DB_DESCRIPTOR_COLUMNS,
        format_func=lambda k: (
            "Categoría de Actividad Reportada (Dual AMP+ACP / ACP / AMP / Hemo)"
            if k == "activity_category"
            else PLOTTABLE_DESCRIPTOR_LABELS.get(k, k)
        ),
        index=0,
    )
with col_top3:
    som_grid_dim = st.selectbox(
        "Resolución Kohonen SOM:",
        options=[5, 6, 7],
        format_func=lambda d: f"Grilla {d} × {d}",
        index=1,
        disabled=(hotspot_engine_mode != "som_legacy"),
    )

eff_topo_features = tuple(knn_feature_cols if filtered_pool else DEFAULT_KNN_FEATURES)
pool_sig = tuple(
    (
        r.id,
        r.name,
        r.generation,
        r.canonical_sequence,
        r.functional.passes_exclusion_filters,
        round(r.functional.desirability_score, 3),
    )
    for r in filtered_pool
)
active_tmode = st.session_state["filter_config"].targeting_mode
topo_cache_key = (
    st.session_state["vault_version"],
    pool_sig,
    hotspot_engine_mode,
    use_plm_in_kde,
    manifold_method,
    som_grid_dim if hotspot_engine_mode == "som_legacy" else 0,
    active_tmode,
    eff_topo_features,
)
run_topo_clicked = st.button(
    "🗺️ Recalcular Topología Manualmente (UMAP + KDE/Hull / SOM)",
    key="btn_run_mod3_topo",
)
topo_cache = st.session_state["mod3_topology_cache"]
if run_topo_clicked or topo_cache.get("key") != topo_cache_key:
    with st.spinner("Sincronizando topología 2D con el Pool Activo..."):
        proj_df, used_method_label = compute_2d_manifold_projection(
            db_df=df_vault_all,
            pool_records=filtered_pool,
            feature_cols=list(eff_topo_features),
            method=manifold_method,
        )
        kde_res: Dict[str, Any] = {}
        som_res: Dict[str, Any] = {}
        if hotspot_engine_mode == "kde_hull":
            kde_res = compute_kde_embedding_hotspots(
                db_df=df_vault_all,
                pool_records=filtered_pool,
                method="umap" if manifold_method == "umap" else "pca",
                feature_cols=list(eff_topo_features),
                use_plm_embeddings=bool(use_plm_in_kde),
                engine=get_cached_plm_engine() if use_plm_in_kde else None,
                targeting_mode=active_tmode,
            )
        else:
            som_res = compute_som_grid_analysis(
                db_df=df_vault_all,
                pool_records=filtered_pool,
                feature_cols=list(eff_topo_features),
                grid_size=(som_grid_dim, som_grid_dim),
                targeting_mode=active_tmode,
            )
        st.session_state["mod3_topology_cache"] = {
            "key": topo_cache_key,
            "proj_df": proj_df,
            "used_method_label": used_method_label,
            "kde_res": kde_res,
            "som_res": som_res,
        }

proj_df = st.session_state["mod3_topology_cache"]["proj_df"]
used_method_label = st.session_state["mod3_topology_cache"]["used_method_label"]
kde_res = st.session_state["mod3_topology_cache"].get("kde_res", {})
som_res = st.session_state["mod3_topology_cache"].get("som_res", {})

col_map_left, col_map_right = st.columns(2)
visible_pool_ids_m3 = [r.id for r in filtered_pool]
with col_map_left:
    fig_manifold = plot_chemical_space_manifold_2d(
        proj_df=proj_df,
        method_label=used_method_label,
        color_by=color_by_manifold,
        selected_ids=selected_ids,
    )
    ev_m3_man = st.plotly_chart(
        fig_manifold,
        width="stretch",
        key="plt_m3_manifold",
        on_select="rerun",
        selection_mode=("points", "box", "lasso"),
    )
    sync_pool_plotly_customdata_selection(ev_m3_man, visible_pool_ids_m3, "plt_m3_manifold")
with col_map_right:
    if hotspot_engine_mode == "kde_hull" and kde_res:
        kde_surface_mode = st.radio(
            "Superficie KDE acotada al Convex Hull (AD):",
            options=["potential", "density"],
            format_func=lambda m: (
                "Potencial Bioactivo (Evidencia Experimental + Hueco)"
                if m == "potential"
                else "Densidad Continua de Secuencias DB (KDE)"
            ),
            horizontal=True,
            key="mod3_kde_surface_mode",
        )
        fig_kde = plot_kde_chemical_space_hotspots(
            kde_res, surface_mode=kde_surface_mode, selected_ids=selected_ids
        )
        ev_m3_kde = st.plotly_chart(
            fig_kde,
            width="stretch",
            key="plt_m3_kde",
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
        )
        sync_pool_plotly_customdata_selection(ev_m3_kde, visible_pool_ids_m3, "plt_m3_kde")
    else:
        som_metric_mode = st.radio(
            "Variable en celdas del Mapa de Kohonen (SOM):",
            options=["potential", "occupancy"],
            format_func=lambda m: (
                "Potencial Bioactivo Anfipático Dual"
                if m == "potential"
                else "Densidad / Ocupación de Secuencias en DB"
            ),
            horizontal=True,
        )
        fig_som = plot_som_kohonen_map(som_res, metric_mode=som_metric_mode, selected_ids=selected_ids)
        st.plotly_chart(fig_som, width="stretch")

# 4. Detección de Espacios Químicos Vacíos / Subexplorados
st.markdown(
    "#### 🎯 Zonas Vecinas Subexploradas con Alto Potencial Anfipático (`UnexploredHotspot` → Semilla de Destino para Panel 4)"
)
hotspots_list = (
    kde_res.get("hotspots", [])
    if (hotspot_engine_mode == "kde_hull" and kde_res)
    else som_res.get("hotspots", [])
)
if hotspots_list:
    hs_rows = []
    for h in hotspots_list:
        row_d = {
            "Hotspot ID": h.hotspot_id,
            "Coord / Nodo": f"({h.proj_x:.2f}, {h.proj_y:.2f})" if hotspot_engine_mode == "kde_hull" else f"({h.som_node[0]}, {h.som_node[1]})",
            "Ocupación DB": h.occupancy_count,
            "Score Potencial": h.potential_score,
            "Carga Objetivo": h.target_descriptors.get("net_charge_ph7_4", 0.0),
            "μH Objetivo": h.target_descriptors.get("mu_h", 0.0),
            "Razón Hidrofóbica Obj.": h.target_descriptors.get("hydrophobic_ratio", 0.0),
            "Índice Alifático Obj.": h.target_descriptors.get("aliphatic_index", 0.0),
            "Índice Boman Obj.": h.target_descriptors.get("boman_index", 0.0),
            "Péptidos Conocidos Vecinos": ", ".join(h.nearest_known_peptides),
        }
        hs_rows.append(row_d)
    with st.container():
        st.dataframe(style_numeric_dataframe(pd.DataFrame(hs_rows)), width="stretch")

    hs_option_labels = [
        f"{h.hotspot_id} — Carga={h.target_descriptors.get('net_charge_ph7_4', 0.0):+.2f}, "
        f"μH={h.target_descriptors.get('mu_h', 0.0):.2f}, HR={h.target_descriptors.get('hydrophobic_ratio', 0.0):.2f} "
        f"(Pot={h.potential_score:.2f})"
        for h in hotspots_list
    ]
    col_hs_sel, col_hs_btn = st.columns([2.0, 1.0])
    with col_hs_sel:
        selected_hs_label = st.selectbox(
            "Selecciona un Hotspot vacío para fijar sus coordenadas como objetivo (X*, Y*) del Infill Mutator (Panel 4):",
            options=hs_option_labels,
        )
    with col_hs_btn:
        if st.button("🎯 Fijar Punto Objetivo (X*, Y*) en Sesión", width="stretch"):
            idx_hs = hs_option_labels.index(selected_hs_label)
            chosen_hs = hotspots_list[idx_hs]
            set_infill_target_point(chosen_hs.target_descriptors)
            st.success(
                f"Punto objetivo {chosen_hs.hotspot_id} guardado en st.session_state['infill_target_point']: "
                f"{chosen_hs.target_descriptors}"
            )
            st.rerun()
        if st.session_state.get("infill_target_point"):
            if st.button("🧬 Abrir Panel 4 (Motor B)", width="stretch", key="btn_m3_go_p4"):
                st.switch_page("ui/pages/p4_mutator.py")
else:
    st.info("No se detectaron zonas subexploradas con suficiente soporte de vecinos reales bajo la configuración actual.")

st.divider()

# 5. Alineamiento Global Múltiple (Estilo Clustal Omega) con Visualización RasMol
st.markdown(
    "#### 4. Alineamiento Global Múltiple (Estilo Clustal Omega) y Visor de Colores RasMol"
)
clustalo_path_detected = detect_clustalo_binary()
st.caption(
    "Alinea globalmente secuencias de las diferentes generaciones del Pool Activo (`Gen_#`) frente a "
    "los hits y referencias de las bases de datos (`DBAASP`, `DRAMP`, `APD3`, `CancerPPD`, `CAMPr4`), "
    "visualizando el alineamiento con la paleta oficial **RasMol (`amino`)**, símbolos de consenso "
    "Clustal (`*`, `:`, `.`) y Matriz de Identidad por Pares (`PIM`). "
    f"CLI `clustalo` local: {'✅ Detectado' if clustalo_path_detected else '⚙️ No instalado (usando motor nativo BLOSUM62 + UPGMA 100% offline)'}."
)

avail_pool_gens = sorted(
    {f"Gen_{r.generation}" for r in peptide_pool},
    key=lambda g: int(g.split("_")[1]) if "_" in g else 0,
)
col_msa_1, col_msa_2, col_msa_3 = st.columns([1.15, 1.35, 1.1])
with col_msa_1:
    msa_sel_gens = st.multiselect(
        "Generaciones del Pool a alinear:",
        options=avail_pool_gens,
        default=avail_pool_gens,
        key="mod3_msa_gens_sel",
    )
    msa_include_knn = st.checkbox(
        f"Incluir Top vecinos k-NN identificados ({len(st.session_state.get('mod3_last_knn_hits', []))})",
        value=True,
        key="mod3_msa_inc_knn",
    )
with col_msa_2:
    db_opt_map: Dict[str, Any] = {}
    if not df_vault_all.empty:
        for _, row_db in df_vault_all.iterrows():
            lbl_db = f"{row_db['name']} [{row_db['source_db']} | {row_db['activity_category']}]"
            if lbl_db not in db_opt_map:
                db_opt_map[lbl_db] = row_db
    msa_extra_db_labels = st.multiselect(
        "Añadir referencias adicionales de la Bóveda (opcional):",
        options=list(db_opt_map.keys()),
        default=[],
        key="mod3_msa_extra_db_sel",
    )
    msa_knn_limit = st.slider(
        "Máximo de vecinos k-NN a incluir:",
        min_value=1,
        max_value=15,
        value=6,
        key="mod3_msa_knn_limit",
    )
with col_msa_3:
    msa_backend_choice = st.selectbox(
        "Motor de Alineamiento Global:",
        options=list(MSA_BACKENDS.keys()),
        index=0,
        format_func=lambda k: MSA_BACKENDS[k],
        key="mod3_msa_backend_sel",
    )
    msa_rasmol_mode = st.radio(
        "Estilo visual RasMol:",
        options=["full", "diff"],
        format_func=lambda m: "RasMol Completo" if m == "full" else "RasMol Diferencial (vs. Ref.)",
        horizontal=True,
        key="mod3_msa_rasmol_mode",
    )

if st.button("🧬 Ejecutar Alineamiento Global (MSA + RasMol)", type="primary", key="btn_run_mod3_msa"):
    msa_inputs: List[MSASequenceInput] = []
    seen_msa_keys: set[Tuple[str, str]] = set()

    sel_gen_set = set(msa_sel_gens)
    for rec in peptide_pool:
        g_lbl = f"Gen_{rec.generation}"
        if g_lbl not in sel_gen_set:
            continue
        k_pair = (rec.name, rec.canonical_sequence)
        if k_pair in seen_msa_keys:
            continue
        seen_msa_keys.add(k_pair)
        msa_inputs.append(
            MSASequenceInput(
                id=rec.id,
                name=rec.name,
                sequence=rec.canonical_sequence,
                group_label=g_lbl,
                origin_type="pool",
                non_natural_positions=dict(rec.chem_info.non_natural_positions or {}),
            )
        )

    if msa_include_knn:
        for hit in (st.session_state.get("mod3_last_knn_hits") or [])[:msa_knn_limit]:
            k_pair = (hit.neighbor_name, hit.sequence)
            if k_pair in seen_msa_keys:
                continue
            seen_msa_keys.add(k_pair)
            msa_inputs.append(
                MSASequenceInput(
                    id=hit.db_id,
                    name=hit.neighbor_name,
                    sequence=hit.sequence,
                    group_label=hit.source_db,
                    origin_type="database",
                )
            )

    for lbl_db in msa_extra_db_labels:
        row_db = db_opt_map[lbl_db]
        k_pair = (str(row_db["name"]), str(row_db["sequence"]))
        if k_pair in seen_msa_keys:
            continue
        seen_msa_keys.add(k_pair)
        msa_inputs.append(
            MSASequenceInput(
                id=str(row_db["db_id"]),
                name=str(row_db["name"]),
                sequence=str(row_db["sequence"]),
                group_label=str(row_db["source_db"]),
                origin_type="database",
            )
        )

    if len(msa_inputs) < 2:
        st.warning("Selecciona al menos 2 secuencias (del Pool y/o de las Bases de Datos) para alinear.")
    else:
        if len(msa_inputs) > 45:
            st.info(f"Se acotó la alineación interactiva a las primeras 45 secuencias (de {len(msa_inputs)}).")
            msa_inputs = msa_inputs[:45]
        with st.spinner(f"Alineando {len(msa_inputs)} secuencias globalmente (BLOSUM62 + UPGMA)..."):
            st.session_state["mod3_msa_result"] = run_global_msa(
                entries=msa_inputs,
                backend=msa_backend_choice,
                order_by_guide_tree=True,
                refine_iterations=1,
            )

msa_res = st.session_state.get("mod3_msa_result")
if msa_res is not None and getattr(msa_res, "entries", None):
    c_ms1, c_ms2, c_ms3, c_ms4, c_ms5 = st.columns(5)
    c_ms1.metric("Secuencias Alineadas", str(len(msa_res.entries)))
    c_ms2.metric("Longitud Alineamiento", f"{msa_res.alignment_length} cols")
    c_ms3.metric("Columnas Idénticas (*)", f"{msa_res.n_fully_conserved_cols} ({msa_res.n_strongly_similar_cols} ':')")
    c_ms4.metric("Identidad Media (PIM)", f"{msa_res.mean_pairwise_identity_pct:.1f}%")
    c_ms5.metric("Tiempo de Cómputo", f"{msa_res.runtime_ms:.0f} ms")
    st.caption(f"Motor ejecutado: `{msa_res.backend_used}`")

    msa_ref_idx = 0
    if msa_rasmol_mode == "diff" and len(msa_res.entries) >= 2:
        ref_opts = [f"{i + 1}. {e.name} [{e.group_label}]" for i, e in enumerate(msa_res.entries)]
        chosen_ref_lbl = st.selectbox(
            "Secuencia de referencia para modo RasMol Diferencial:",
            options=ref_opts,
            index=0,
            key="mod3_msa_ref_sel",
        )
        msa_ref_idx = ref_opts.index(chosen_ref_lbl)

    rasmol_html = render_rasmol_alignment_html(
        msa_res,
        mode=msa_rasmol_mode,
        reference_idx=msa_ref_idx,
        show_legend=True,
    )
    viewer_height = min(680, max(250, 28 * len(msa_res.entries) + 195))
    components.html(rasmol_html, height=viewer_height, scrolling=True)

    col_msa_dl1, col_msa_dl2, col_msa_dl3, col_msa_dl4 = st.columns(4)
    with col_msa_dl1:
        st.download_button(
            "⬇️ Descargar CLUSTAL (.aln)",
            data=msa_res.clustal_aln_text.encode("utf-8"),
            file_name="cad_peptides_msa.aln",
            mime="text/plain",
            width="stretch",
            key="dl_msa_aln",
        )
    with col_msa_dl2:
        st.download_button(
            "⬇️ Descargar Aligned FASTA (.fasta)",
            data=msa_res.aligned_fasta_text.encode("utf-8"),
            file_name="cad_peptides_msa.fasta",
            mime="text/plain",
            width="stretch",
            key="dl_msa_fasta",
        )
    with col_msa_dl3:
        pim_lbls = [f"{e.name} [{e.group_label}]" for e in msa_res.entries]
        pim_csv_bytes = pd.DataFrame(
            msa_res.identity_matrix, index=pim_lbls, columns=pim_lbls
        ).to_csv().encode("utf-8")
        st.download_button(
            "⬇️ Descargar Matriz PIM (.csv)",
            data=pim_csv_bytes,
            file_name="cad_peptides_pim.csv",
            mime="text/csv",
            width="stretch",
            key="dl_msa_pim",
        )
    with col_msa_dl4:
        st.download_button(
            "⬇️ Descargar Visor RasMol (.html)",
            data=rasmol_html.encode("utf-8"),
            file_name="cad_peptides_rasmol_msa.html",
            mime="text/html",
            width="stretch",
            key="dl_msa_html",
        )

    col_msa_p1, col_msa_p2 = st.columns(2)
    with col_msa_p1:
        st.plotly_chart(plot_msa_identity_matrix(msa_res), width="stretch", key="plt_m3_pim")
    with col_msa_p2:
        st.plotly_chart(plot_msa_conservation_profile(msa_res), width="stretch", key="plt_m3_cons")
else:
    st.info(
        "Selecciona las generaciones del Pool y/o los vecinos de bases de datos arriba y pulsa "
        "**🧬 Ejecutar Alineamiento Global (MSA + RasMol)** para visualizar el alineamiento."
    )
