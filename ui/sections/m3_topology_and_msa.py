"""Secciones del Módulo 3: topología del espacio químico (UMAP/KDE/SOM) y MSA RasMol."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.database_mod3 import (
    DB_DESCRIPTOR_COLUMNS,
    DEFAULT_KNN_FEATURES,
    compute_2d_manifold_projection,
    compute_kde_embedding_hotspots,
    compute_som_grid_analysis,
    plot_chemical_space_manifold_2d,
    plot_kde_chemical_space_hotspots,
    plot_som_kohonen_map,
)
from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS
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
from ui.session_schema import ActivePageContext
from ui.state import get_cached_plm_engine, set_infill_target_point


def _render_hotspot_handoff_section(ctx: ActivePageContext, hotspots_list: Sequence[Any], hotspot_engine_mode: str) -> None:
    st.markdown(
        "#### 🎯 Zonas Vecinas Subexploradas con Alto Potencial Anfipático (`UnexploredHotspot` → Semilla de Destino para Panel 4)"
    )
    if not hotspots_list:
        st.info("No se detectaron zonas subexploradas con suficiente soporte de vecinos reales bajo la configuración actual.")
        return

    hs_rows = [
        {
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
        for h in hotspots_list
    ]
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
            chosen_hs = hotspots_list[hs_option_labels.index(selected_hs_label)]
            set_infill_target_point(chosen_hs.target_descriptors)
            st.success(
                f"Punto objetivo {chosen_hs.hotspot_id} guardado en st.session_state['infill_target_point']: "
                f"{chosen_hs.target_descriptors}"
            )
            st.rerun()
        if ctx.state.infill_target_point and st.button("🧬 Abrir Panel 4 (Motor B)", width="stretch", key="btn_m3_go_p4"):
            st.switch_page("ui/pages/p4_mutator.py")


def render_m3_topology_and_hotspots(
    ctx: ActivePageContext,
    df_vault_all: pd.DataFrame,
    knn_feature_cols: Sequence[str],
) -> None:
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
            format_func=lambda m: "KDE + Convex Hull AD (Fase 3 — Recomendado)" if m == "kde_hull" else "Kohonen SOM (Clásico)",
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
            format_func=lambda m: {"umap": "UMAP (DB-fit congelado)", "tsne": "t-SNE (Vecindad Estocástica)", "pca": "PCA (Componentes Principales)"}[m],
            index=0,
        )
    with col_top2:
        color_by_manifold = st.selectbox(
            "Colorear mapa 2D por:",
            options=["activity_category"] + DB_DESCRIPTOR_COLUMNS,
            format_func=lambda k: "Categoría de Actividad Reportada (Dual AMP+ACP / ACP / AMP / Hemo)" if k == "activity_category" else PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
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

    eff_topo_features = tuple(knn_feature_cols if ctx.filtered_pool else DEFAULT_KNN_FEATURES)
    pool_sig = tuple(
        (r.id, r.name, r.generation, r.canonical_sequence, r.functional.passes_exclusion_filters, round(r.functional.desirability_score, 3))
        for r in ctx.filtered_pool
    )
    active_tmode = ctx.filter_config.targeting_mode
    topo_cache_key = (
        ctx.state.vault_version, pool_sig, hotspot_engine_mode, use_plm_in_kde,
        manifold_method, som_grid_dim if hotspot_engine_mode == "som_legacy" else 0,
        active_tmode, eff_topo_features,
    )
    run_topo_clicked = st.button("🗺️ Recalcular Topología Manualmente (UMAP + KDE/Hull / SOM)", key="btn_run_mod3_topo")
    topo_cache = ctx.state.mod3_topology_cache
    if run_topo_clicked or topo_cache.get("key") != topo_cache_key:
        with st.spinner("Sincronizando topología 2D con el Pool Activo..."):
            proj_df, used_method_label = compute_2d_manifold_projection(
                db_df=df_vault_all, pool_records=ctx.filtered_pool, feature_cols=list(eff_topo_features), method=manifold_method
            )
            kde_res: Dict[str, Any] = {}
            som_res: Dict[str, Any] = {}
            if hotspot_engine_mode == "kde_hull":
                kde_res = compute_kde_embedding_hotspots(
                    db_df=df_vault_all, pool_records=ctx.filtered_pool,
                    method="umap" if manifold_method == "umap" else "pca",
                    feature_cols=list(eff_topo_features), use_plm_embeddings=bool(use_plm_in_kde),
                    engine=get_cached_plm_engine() if use_plm_in_kde else None, targeting_mode=active_tmode,
                )
            else:
                som_res = compute_som_grid_analysis(
                    db_df=df_vault_all, pool_records=ctx.filtered_pool, feature_cols=list(eff_topo_features),
                    grid_size=(som_grid_dim, som_grid_dim), targeting_mode=active_tmode,
                )
            ctx.state.mod3_topology_cache = {
                "key": topo_cache_key, "proj_df": proj_df, "used_method_label": used_method_label,
                "kde_res": kde_res, "som_res": som_res,
            }

    cache_now = ctx.state.mod3_topology_cache
    proj_df = cache_now["proj_df"]
    used_method_label = cache_now["used_method_label"]
    kde_res = cache_now.get("kde_res", {})
    som_res = cache_now.get("som_res", {})

    col_map_left, col_map_right = st.columns(2)
    visible_pool_ids_m3 = [r.id for r in ctx.filtered_pool]
    with col_map_left:
        fig_manifold = plot_chemical_space_manifold_2d(
            proj_df=proj_df, method_label=used_method_label, color_by=color_by_manifold, selected_ids=ctx.selected_ids
        )
        ev_m3_man = st.plotly_chart(
            fig_manifold, width="stretch", key="plt_m3_manifold", on_select="rerun", selection_mode=("points", "box", "lasso")
        )
        sync_pool_plotly_customdata_selection(ev_m3_man, visible_pool_ids_m3, "plt_m3_manifold")
    with col_map_right:
        if hotspot_engine_mode == "kde_hull" and kde_res:
            kde_surface_mode = st.radio(
                "Superficie KDE acotada al Convex Hull (AD):",
                options=["potential", "density"],
                format_func=lambda m: "Potencial Bioactivo (Evidencia Experimental + Hueco)" if m == "potential" else "Densidad Continua de Secuencias DB (KDE)",
                horizontal=True,
                key="mod3_kde_surface_mode",
            )
            ev_m3_kde = st.plotly_chart(
                plot_kde_chemical_space_hotspots(kde_res, surface_mode=kde_surface_mode, selected_ids=ctx.selected_ids),
                width="stretch", key="plt_m3_kde", on_select="rerun", selection_mode=("points", "box", "lasso"),
            )
            sync_pool_plotly_customdata_selection(ev_m3_kde, visible_pool_ids_m3, "plt_m3_kde")
        else:
            som_metric_mode = st.radio(
                "Variable en celdas del Mapa de Kohonen (SOM):",
                options=["potential", "occupancy"],
                format_func=lambda m: "Potencial Bioactivo Anfipático Dual" if m == "potential" else "Densidad / Ocupación de Secuencias en DB",
                horizontal=True,
            )
            st.plotly_chart(plot_som_kohonen_map(som_res, metric_mode=som_metric_mode, selected_ids=ctx.selected_ids), width="stretch")

    hotspots_list = kde_res.get("hotspots", []) if (hotspot_engine_mode == "kde_hull" and kde_res) else som_res.get("hotspots", [])
    _render_hotspot_handoff_section(ctx, hotspots_list, hotspot_engine_mode)


def _collect_msa_inputs(
    ctx: ActivePageContext,
    msa_sel_gens: Sequence[str],
    msa_include_knn: bool,
    msa_knn_limit: int,
    msa_extra_db_labels: Sequence[str],
    db_opt_map: Dict[str, Any],
) -> List[MSASequenceInput]:
    msa_inputs: List[MSASequenceInput] = []
    seen_msa_keys: set[Tuple[str, str]] = set()
    sel_gen_set = set(msa_sel_gens)
    for rec in ctx.peptide_pool:
        g_lbl = f"Gen_{rec.generation}"
        k_pair = (rec.name, rec.canonical_sequence)
        if g_lbl not in sel_gen_set or k_pair in seen_msa_keys:
            continue
        seen_msa_keys.add(k_pair)
        msa_inputs.append(
            MSASequenceInput(
                id=rec.id, name=rec.name, sequence=rec.canonical_sequence, group_label=g_lbl,
                origin_type="pool", non_natural_positions=dict(rec.chem_info.non_natural_positions or {}),
            )
        )
    if msa_include_knn:
        for hit in (ctx.state.mod3_last_knn_hits or [])[:msa_knn_limit]:
            k_pair = (hit.neighbor_name, hit.sequence)
            if k_pair not in seen_msa_keys:
                seen_msa_keys.add(k_pair)
                msa_inputs.append(
                    MSASequenceInput(id=hit.db_id, name=hit.neighbor_name, sequence=hit.sequence, group_label=hit.source_db, origin_type="database")
                )
    for lbl_db in msa_extra_db_labels:
        row_db = db_opt_map[lbl_db]
        k_pair = (str(row_db["name"]), str(row_db["sequence"]))
        if k_pair not in seen_msa_keys:
            seen_msa_keys.add(k_pair)
            msa_inputs.append(
                MSASequenceInput(id=str(row_db["db_id"]), name=str(row_db["name"]), sequence=str(row_db["sequence"]), group_label=str(row_db["source_db"]), origin_type="database")
            )
    return msa_inputs


def _render_msa_results(msa_res: Any, msa_rasmol_mode: str) -> None:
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
        chosen_ref_lbl = st.selectbox("Secuencia de referencia para modo RasMol Diferencial:", options=ref_opts, index=0, key="mod3_msa_ref_sel")
        msa_ref_idx = ref_opts.index(chosen_ref_lbl)

    rasmol_html = render_rasmol_alignment_html(msa_res, mode=msa_rasmol_mode, reference_idx=msa_ref_idx, show_legend=True)
    components.html(rasmol_html, height=min(680, max(250, 28 * len(msa_res.entries) + 195)), scrolling=True)

    col_msa_dl1, col_msa_dl2, col_msa_dl3, col_msa_dl4 = st.columns(4)
    with col_msa_dl1:
        st.download_button("⬇️ Descargar CLUSTAL (.aln)", data=msa_res.clustal_aln_text.encode("utf-8"), file_name="cad_peptides_msa.aln", mime="text/plain", width="stretch", key="dl_msa_aln")
    with col_msa_dl2:
        st.download_button("⬇️ Descargar Aligned FASTA (.fasta)", data=msa_res.aligned_fasta_text.encode("utf-8"), file_name="cad_peptides_msa.fasta", mime="text/plain", width="stretch", key="dl_msa_fasta")
    with col_msa_dl3:
        pim_lbls = [f"{e.name} [{e.group_label}]" for e in msa_res.entries]
        pim_csv_bytes = pd.DataFrame(msa_res.identity_matrix, index=pim_lbls, columns=pim_lbls).to_csv().encode("utf-8")
        st.download_button("⬇️ Descargar Matriz PIM (.csv)", data=pim_csv_bytes, file_name="cad_peptides_pim.csv", mime="text/csv", width="stretch", key="dl_msa_pim")
    with col_msa_dl4:
        st.download_button("⬇️ Descargar Visor RasMol (.html)", data=rasmol_html.encode("utf-8"), file_name="cad_peptides_rasmol_msa.html", mime="text/html", width="stretch", key="dl_msa_html")

    col_msa_p1, col_msa_p2 = st.columns(2)
    with col_msa_p1:
        st.plotly_chart(plot_msa_identity_matrix(msa_res), width="stretch", key="plt_m3_pim")
    with col_msa_p2:
        st.plotly_chart(plot_msa_conservation_profile(msa_res), width="stretch", key="plt_m3_cons")


def render_m3_global_msa(ctx: ActivePageContext, df_vault_all: pd.DataFrame) -> None:
    st.markdown("#### 4. Alineamiento Global Múltiple (Estilo Clustal Omega) y Visor de Colores RasMol")
    clustalo_path_detected = detect_clustalo_binary()
    st.caption(
        "Alinea globalmente secuencias de las diferentes generaciones del Pool Activo (`Gen_#`) frente a "
        "los hits y referencias de las bases de datos (`DBAASP`, `DRAMP`, `APD3`, `CancerPPD`, `CAMPr4`), "
        "visualizando el alineamiento con la paleta oficial **RasMol (`amino`)**, símbolos de consenso "
        "Clustal (`*`, `:`, `.`) y Matriz de Identidad por Pares (`PIM`). "
        f"CLI `clustalo` local: {'✅ Detectado' if clustalo_path_detected else '⚙️ No instalado (usando motor nativo BLOSUM62 + UPGMA 100% offline)'}."
    )

    avail_pool_gens = sorted({f"Gen_{r.generation}" for r in ctx.peptide_pool}, key=lambda g: int(g.split("_")[1]) if "_" in g else 0)
    col_msa_1, col_msa_2, col_msa_3 = st.columns([1.15, 1.35, 1.1])
    with col_msa_1:
        msa_sel_gens = st.multiselect("Generaciones del Pool a alinear:", options=avail_pool_gens, default=avail_pool_gens, key="mod3_msa_gens_sel")
        msa_include_knn = st.checkbox(
            f"Incluir Top vecinos k-NN identificados ({len(ctx.state.mod3_last_knn_hits)})", value=True, key="mod3_msa_inc_knn"
        )
    with col_msa_2:
        db_opt_map: Dict[str, Any] = {}
        if not df_vault_all.empty:
            for _, row_db in df_vault_all.iterrows():
                db_opt_map.setdefault(f"{row_db['name']} [{row_db['source_db']} | {row_db['activity_category']}]", row_db)
        msa_extra_db_labels = st.multiselect("Añadir referencias adicionales de la Bóveda (opcional):", options=list(db_opt_map.keys()), default=[], key="mod3_msa_extra_db_sel")
        msa_knn_limit = st.slider("Máximo de vecinos k-NN a incluir:", min_value=1, max_value=15, value=6, key="mod3_msa_knn_limit")
    with col_msa_3:
        msa_backend_choice = st.selectbox("Motor de Alineamiento Global:", options=list(MSA_BACKENDS.keys()), index=0, format_func=lambda k: MSA_BACKENDS[k], key="mod3_msa_backend_sel")
        msa_rasmol_mode = st.radio("Estilo visual RasMol:", options=["full", "diff"], format_func=lambda m: "RasMol Completo" if m == "full" else "RasMol Diferencial (vs. Ref.)", horizontal=True, key="mod3_msa_rasmol_mode")

    if st.button("🧬 Ejecutar Alineamiento Global (MSA + RasMol)", type="primary", key="btn_run_mod3_msa"):
        msa_inputs = _collect_msa_inputs(ctx, msa_sel_gens, msa_include_knn, msa_knn_limit, msa_extra_db_labels, db_opt_map)
        if len(msa_inputs) < 2:
            st.warning("Selecciona al menos 2 secuencias (del Pool y/o de las Bases de Datos) para alinear.")
        else:
            if len(msa_inputs) > 45:
                st.info(f"Se acotó la alineación interactiva a las primeras 45 secuencias (de {len(msa_inputs)}).")
                msa_inputs = msa_inputs[:45]
            with st.spinner(f"Alineando {len(msa_inputs)} secuencias globalmente (BLOSUM62 + UPGMA)..."):
                ctx.state.mod3_msa_result = run_global_msa(
                    entries=msa_inputs, backend=msa_backend_choice, order_by_guide_tree=True, refine_iterations=1
                )

    msa_res = ctx.state.mod3_msa_result
    if msa_res is not None and getattr(msa_res, "entries", None):
        _render_msa_results(msa_res, msa_rasmol_mode)
    else:
        st.info(
            "Selecciona las generaciones del Pool y/o los vecinos de bases de datos arriba y pulsa "
            "**🧬 Ejecutar Alineamiento Global (MSA + RasMol)** para visualizar el alineamiento."
        )
