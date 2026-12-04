"""Página Módulo 1: Descriptores 1D/2D, Rueda Helicoidal, Superficie 3D y Clustering."""

from __future__ import annotations

from typing import List

import pandas as pd
import streamlit as st

from src.descriptors_mod1 import (
    PLOTTABLE_DESCRIPTOR_LABELS,
    enrich_peptide_record,
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    plot_response_surface_3d,
    records_to_dataframe,
)
from src.models import PeptideRecord
from ui.components import render_selectable_dataframe, style_numeric_dataframe, sync_plotly_selection
from ui.state import get_active_context, invalidate_derived_caches


@st.fragment
def _render_m1_3d_surfaces_fragment(
    filtered_pool: List[PeptideRecord],
    plottable_keys: List[str],
    selected_ids: List[str],
) -> None:
    st.markdown("##### 🏔️ Panel Multi-Superficie Topográfica 3D (4 Gráficos Simultáneos)")
    render_3d_surfaces = st.checkbox(
        "Renderizar 4 Superficies Topográficas 3D interpoladas (`scipy.griddata`)",
        value=False,
        key="chk_render_m1_3d",
        help="Desactivado por defecto para mantener interacción instantánea en cada clic.",
    )
    surface_presets = [
        ("Superficie 1 — Seguridad Hemolítica (HC50)", "aliphatic_index", "boman_index", "hc50_um"),
        ("Superficie 2 — Potencia Anticancerígena (ACP)", "net_charge_ph7_4", "mu_h", "acp_score"),
        ("Superficie 3 — Potencia Antimicrobiana (AMP)", "hydrophobic_ratio", "helix_propensity_pct", "amp_ensemble_prob"),
        ("Superficie 4 — Estabilidad / Desarrollabilidad", "solubility_score", "spps_difficulty_score", "developability_score"),
    ]

    if render_3d_surfaces:
        if len(filtered_pool) < 6:
            st.warning(
                "⚠️ **Pool pequeño (< 6 péptidos):** la superficie 3D está dominada por interpolación "
                "sintética IDW (36 puntos de soporte); interpretar únicamente como tendencia exploratoria."
            )
        for row_idx in range(2):
            surf_cols = st.columns(2)
            for col_idx in range(2):
                s_idx = row_idx * 2 + col_idx
                s_title, def_x, def_y, def_z = surface_presets[s_idx]
                with surf_cols[col_idx]:
                    st.markdown(f"**{s_title}**")
                    sc1, sc2, sc3 = st.columns(3)
                    with sc1:
                        sx_col = st.selectbox(
                            "Eje X:",
                            options=plottable_keys,
                            index=plottable_keys.index(def_x) if def_x in plottable_keys else 0,
                            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                            key=f"m1_3d_x_{s_idx}",
                        )
                    with sc2:
                        sy_col = st.selectbox(
                            "Eje Y:",
                            options=plottable_keys,
                            index=plottable_keys.index(def_y) if def_y in plottable_keys else 1,
                            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                            key=f"m1_3d_y_{s_idx}",
                        )
                    with sc3:
                        sz_col = st.selectbox(
                            "Eje Z:",
                            options=plottable_keys,
                            index=plottable_keys.index(def_z) if def_z in plottable_keys else 2,
                            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
                            key=f"m1_3d_z_{s_idx}",
                        )
                    fig_3d_sub = plot_response_surface_3d(
                        filtered_pool,
                        x_col=sx_col,
                        y_col=sy_col,
                        z_col=sz_col,
                        selected_ids=selected_ids,
                        height=440,
                    )
                    st.plotly_chart(fig_3d_sub, width="stretch", key=f"plt_m1_3d_{s_idx}")


@st.fragment
def _render_m1_clustering_fragment(
    filtered_pool: List[PeptideRecord],
    plottable_keys: List[str],
) -> None:
    st.markdown("#### 🌳 Clustering Jerárquico Aglomerativo y Mapa de Calor Z-Score (`scipy.cluster.hierarchy`)")
    col_cl1, col_cl2 = st.columns([2.2, 1.0])
    default_clust_cols = [
        c
        for c in (
            "mw",
            "net_charge_ph7_4",
            "charge_density",
            "pi",
            "mu_h",
            "hydrophobic_ratio",
            "aliphatic_index",
            "boman_index",
            "gravy",
            "flexibility_avg",
            "shannon_entropy",
            "hc50_um",
            "acp_score",
        )
        if c in plottable_keys
    ]
    with col_cl1:
        selected_cluster_features = st.multiselect(
            "Variables incluidas en la matriz de similitud jerárquica:",
            options=plottable_keys,
            default=default_clust_cols,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )
    with col_cl2:
        linkage_method = st.selectbox(
            "Método de agrupamiento (Linkage):",
            options=["ward", "complete", "average", "single"],
            index=0,
        )

    if len(filtered_pool) >= 2 and len(selected_cluster_features) >= 2:
        fig_clust = plot_hierarchical_clustering(
            filtered_pool,
            feature_cols=selected_cluster_features,
            method=linkage_method,
        )
        st.plotly_chart(fig_clust, width="stretch")
    else:
        st.info("Selecciona al menos 2 péptidos y 2 descriptores para construir el dendrograma.")


monomer_dict, _peptide_pool, filtered_pool, _vault_db, selected_ids = get_active_context()

if not filtered_pool:
    st.warning("El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles.")
else:
    st.subheader("Módulo 1: Caracterización Fisicoquímica 1D/2D (Escala de Colores) y Topografía Estructural")

    df_master = records_to_dataframe(filtered_pool)
    all_m1_table_cols = [
        "name",
        "generation",
        "length",
        "mw",
        "net_charge_ph7_4",
        "net_charge_ph7_0",
        "net_charge_ph6_4",
        "delta_charge_tumor_blood",
        "charge_density",
        "pi",
        "mu_h",
        "mu_h_global",
        "phi_apolar_deg",
        "phi_polar_deg",
        "hydrophobic_ratio",
        "aliphatic_index",
        "boman_index",
        "gravy",
        "hydrophobicity_eisenberg",
        "instability_index",
        "trypsin_sites",
        "proteolysis_protection_pct",
        "aggregation_score",
        "max_aggregation_window",
        "solubility_score",
        "spps_difficulty_score",
        "developability_score",
        "aromaticity",
        "flexibility_avg",
        "shannon_entropy",
        "extinction_coeff_reduced",
        "biosynthesis_energy_cost",
        "basic_fraction",
        "acidic_fraction",
        "polar_neutral_fraction",
        "k_to_r_ratio",
        "helix_propensity_pct",
        "sec_struct_helix_frac",
        "sec_struct_turn_frac",
        "sec_struct_sheet_frac",
        "half_life_min",
        "crippen_logp",
        "crippen_mr",
        "tpsa",
        "fraction_csp3",
        "acp_score",
        "hc50_um",
        "viability_status",
        "raw_sequence",
    ]
    available_m1_cols = [c for c in all_m1_table_cols if c in df_master.columns]

    m1_view_presets = {
        "Resumen Biofísico": [
            "name",
            "generation",
            "length",
            "mw",
            "net_charge_ph7_4",
            "pi",
            "mu_h",
            "hydrophobic_ratio",
            "aliphatic_index",
            "boman_index",
            "helix_propensity_pct",
            "developability_score",
            "viability_status",
        ],
        "Hélice y Carga": [
            "name",
            "generation",
            "length",
            "net_charge_ph7_4",
            "net_charge_ph7_0",
            "net_charge_ph6_4",
            "delta_charge_tumor_blood",
            "charge_density",
            "mu_h",
            "mu_h_global",
            "phi_apolar_deg",
            "phi_polar_deg",
            "helix_propensity_pct",
            "hydrophobic_moment_3d",
            "helix_content_3d_pct",
        ],
        "Desarrollabilidad": [
            "name",
            "generation",
            "developability_score",
            "trypsin_sites",
            "proteolysis_protection_pct",
            "aggregation_score",
            "max_aggregation_window",
            "solubility_score",
            "spps_difficulty_score",
            "instability_index",
            "half_life_min",
        ],
        f"Completa ({len(available_m1_cols)} cols)": available_m1_cols,
    }
    m1_table_view = st.radio(
        "Vista de tabla:",
        options=list(m1_view_presets.keys()),
        index=0,
        horizontal=True,
        key="m1_table_view",
    )
    m1_display_cols = [c for c in m1_view_presets[m1_table_view] if c in df_master.columns]

    with st.container():
        st.caption(
            "💡 Selecciona una o más filas en la tabla (o puntos en las gráficas) para resaltarlas en toda la aplicación."
        )
        render_selectable_dataframe(
            df_full=df_master,
            display_cols=m1_display_cols,
            widget_key="tbl_m1_master",
            id_col="id",
        )

    with st.expander("🧬 Linaje de Generaciones (Padre → Hijo)", expanded=False):
        by_id_lin = {r.id: r for r in st.session_state.get("peptide_pool", [])}
        lineage_rows = []
        for r in filtered_pool:
            p_rec = by_id_lin.get(r.parent_id) if r.parent_id else None
            lineage_rows.append(
                {
                    "Péptido": r.name,
                    "Generación": f"Gen_{r.generation}",
                    "Padre": p_rec.name if p_rec else "Semilla raíz",
                    "Módulo Origen": r.origin_module,
                    "ΔCarga (7.4)": round(r.descriptors.net_charge_ph7_4 - p_rec.descriptors.net_charge_ph7_4, 2) if p_rec else 0.0,
                    "ΔμH": round(r.helical.mu_h - p_rec.helical.mu_h, 3) if p_rec else 0.0,
                    "ΔHC50 (µM)": round(r.functional.hc50_um - p_rec.functional.hc50_um, 1) if p_rec else 0.0,
                }
            )
        st.dataframe(style_numeric_dataframe(pd.DataFrame(lineage_rows)), width="stretch", hide_index=True)

    st.divider()

    # Subpanel A: Rueda Helicoidal Interactiva y Bloqueo Manual de Posiciones
    st.markdown(
        "#### 🎡 Proyección de Rueda Helicoidal Interactiva (100°/residuo) — "
        "Residuos Hidrofóbicos y Cara Apolar en GRIS"
    )
    col_wh_cfg1, col_wh_cfg2 = st.columns([1.2, 1.8])
    rec_by_id_m1 = {r.id: r for r in filtered_pool}
    rec_ids_m1 = list(rec_by_id_m1.keys())

    with col_wh_cfg1:
        primary_pep_id = st.selectbox(
            "Péptido principal:",
            options=rec_ids_m1,
            index=min(1, len(rec_ids_m1) - 1),
            format_func=lambda rid: f"{rec_by_id_m1[rid].name} (Gen_{rec_by_id_m1[rid].generation} | {rid[:8]})",
            key="m1_primary_pep_sel",
        )
        primary_rec = rec_by_id_m1[primary_pep_id]

        compare_mode = st.checkbox("Comparar lado a lado con un segundo péptido", value=True)
        secondary_pep_id = None
        if compare_mode and len(rec_ids_m1) > 1:
            default_sec_idx = min(4, len(rec_ids_m1) - 1)
            secondary_pep_id = st.selectbox(
                "Péptido de comparación:",
                options=rec_ids_m1,
                index=default_sec_idx,
                format_func=lambda rid: f"{rec_by_id_m1[rid].name} (Gen_{rec_by_id_m1[rid].generation} | {rid[:8]})",
                key="m1_secondary_pep_sel",
            )

        polar_half_angle = st.slider(
            "Semi-apertura del hemisferio polar (Δφ máx. en grados):",
            min_value=45,
            max_value=90,
            value=70,
            step=5,
        )

    with col_wh_cfg2:
        st.markdown(f"**Bloqueo Manual de Posiciones para `{primary_rec.name}`** *(Sin bloqueos por defecto)*")
        pos_labels = [
            f"{pt.index}:{pt.token}" for pt in primary_rec.helical.wheel_points
        ]
        current_locked_labels = [
            f"{pt.index}:{pt.token}"
            for pt in primary_rec.helical.wheel_points
            if pt.index in primary_rec.locked_positions
        ]
        updated_locked_labels = st.multiselect(
            "Selecciona residuos a bloquear/conservar (se resaltan con 🔒 en la rueda helicoidal):",
            options=pos_labels,
            default=current_locked_labels,
            key=f"lock_sel_{primary_rec.id}",
        )
        updated_locked_positions = [int(item.split(":")[0]) for item in updated_locked_labels]
        if sorted(updated_locked_positions) != sorted(primary_rec.locked_positions):
            primary_rec.locked_positions = sorted(updated_locked_positions)
            enrich_peptide_record(
                primary_rec,
                monomer_dict=monomer_dict,
                filter_cfg=st.session_state["filter_config"],
            )
            pending_locks = set(st.session_state.get("_pending_lock_sync_ids", []))
            pending_locks.add(primary_rec.id)
            st.session_state["_pending_lock_sync_ids"] = pending_locks
            invalidate_derived_caches(keep_3d_ids=[r.id for r in st.session_state["peptide_pool"]])
            st.rerun()

        m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
        m_c1.metric("μH (ventana/global)", f"{primary_rec.helical.mu_h:.2f} / {primary_rec.helical.mu_h_global:.2f}")
        m_c2.metric("Carga 7.4 / 6.4 (ΔZ)", f"{primary_rec.descriptors.net_charge_ph7_4:+.2f} / {primary_rec.descriptors.net_charge_ph6_4:+.2f}")
        m_c3.metric("Desarrollabilidad", f"{primary_rec.developability.developability_score:.2f} ({'OK' if primary_rec.developability.developability_pass else 'Alerta'})")
        m_c4.metric("Tripsina / SPPS", f"{primary_rec.developability.trypsin_sites} sitios / {primary_rec.developability.spps_difficulty_score:.0f}")
        m_c5.metric("Centro Polar (φ_polar)", f"{primary_rec.helical.phi_polar_deg:.1f}°")
        if primary_rec.helical.conformational_warnings:
            st.warning(" | ".join(primary_rec.helical.conformational_warnings))

    if compare_mode and secondary_pep_id:
        secondary_rec = rec_by_id_m1[secondary_pep_id]
        c_wheel1, c_wheel2 = st.columns(2)
        with c_wheel1:
            fig_w1 = plot_helical_wheel(
                primary_rec, polar_arc_half_width_deg=float(polar_half_angle)
            )
            st.plotly_chart(fig_w1, width="stretch")
        with c_wheel2:
            fig_w2 = plot_helical_wheel(
                secondary_rec, polar_arc_half_width_deg=float(polar_half_angle)
            )
            st.plotly_chart(fig_w2, width="stretch")
    else:
        fig_w1 = plot_helical_wheel(
            primary_rec, polar_arc_half_width_deg=float(polar_half_angle)
        )
        st.plotly_chart(fig_w1, width="stretch")

    with st.expander(f"📋 Ver Tabla Posicional de Fase Angular e Hidrofobicidad para {primary_rec.name}"):
        wheel_rows = [
            {
                "Posición (i)": pt.index,
                "Residuo": pt.token,
                "Canónico": pt.canonical_aa,
                "Categoría": pt.category,
                "Ángulo δ_i (°)": round(pt.angle_deg, 1),
                "Δφ al Centro Polar (°)": round(pt.delta_phi_polar_deg, 1),
                "Δφ al Centro Apolar (°)": round(pt.delta_phi_apolar_deg, 1),
                "En Cara Polar (<= Δφ)": "✅ Sí" if pt.delta_phi_polar_deg <= polar_half_angle else "No",
                "H (Eisenberg)": pt.hydrophobicity,
                "Bloqueado": "🔒 Sí" if pt.is_locked else "Libre",
            }
            for pt in primary_rec.helical.wheel_points
        ]
        st.dataframe(style_numeric_dataframe(pd.DataFrame(wheel_rows)), width="stretch")

    st.divider()

    # Subpanel B: Menú Ampliado de Variables Fisicoquímicas para Espacio Químico 2D y Superficie 3D
    plottable_keys = [k for k in PLOTTABLE_DESCRIPTOR_LABELS if k in df_master.columns]
    st.markdown(
        f"#### 🏔️ Analizador del Espacio Químico 2D y Superficie Topográfica 3D (Menú Ampliado de {len(plottable_keys)} Variables)"
    )

    with st.expander("📖 Ver Catálogo Completo de Variables Fisicoquímicas, Estructurales, Atómicas y Funcionales Disponibles"):
        cat_rows = [
            {"Código Interno": k, "Descripción y Herramienta Bioinformática": v}
            for k, v in PLOTTABLE_DESCRIPTOR_LABELS.items()
            if k in plottable_keys
        ]
        st.dataframe(pd.DataFrame(cat_rows), width="stretch")

    c_ax1, c_ax2, c_ax3, c_ax4 = st.columns(4)
    idx_x = plottable_keys.index("aliphatic_index") if "aliphatic_index" in plottable_keys else 0
    idx_y = plottable_keys.index("boman_index") if "boman_index" in plottable_keys else 1
    idx_z = plottable_keys.index("hc50_um") if "hc50_um" in plottable_keys else 2
    idx_sz = plottable_keys.index("mu_h") if "mu_h" in plottable_keys else 0

    with c_ax1:
        x_axis_col = st.selectbox(
            "Variable Eje X:",
            options=plottable_keys,
            index=idx_x,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )
    with c_ax2:
        y_axis_col = st.selectbox(
            "Variable Eje Y:",
            options=plottable_keys,
            index=idx_y,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )
    with c_ax3:
        z_axis_col = st.selectbox(
            "Variable Eje Z (Superficie 3D y Color 2D):",
            options=plottable_keys,
            index=idx_z,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )
    with c_ax4:
        size_axis_col = st.selectbox(
            "Variable Tamaño de Burbuja (2D):",
            options=plottable_keys,
            index=idx_sz,
            format_func=lambda k: PLOTTABLE_DESCRIPTOR_LABELS.get(k, k),
        )

    fig_2d = plot_chemical_space_2d(
        filtered_pool,
        x_col=x_axis_col,
        y_col=y_axis_col,
        color_col=z_axis_col,
        size_col=size_axis_col,
        selected_ids=selected_ids,
    )
    ev_2d = st.plotly_chart(
        fig_2d,
        width="stretch",
        key="plt_m1_2d",
        on_select="rerun",
        selection_mode=("points", "box", "lasso"),
    )
    sync_plotly_selection(ev_2d, df_master["id"].tolist(), widget_key="plt_m1_2d")

    _render_m1_3d_surfaces_fragment(filtered_pool, plottable_keys, selected_ids)

    st.divider()

    _render_m1_clustering_fragment(filtered_pool, plottable_keys)
