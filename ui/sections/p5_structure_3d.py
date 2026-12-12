"""Sección del Panel 5: Validación Estructural 3D Top-K y visores py3Dmol/Plotly."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.models import PeptideRecord
from src.structure_3d import (
    HAS_LOCAL_ESMFOLD,
    HAS_PY3DMOL,
    Structure3DReport,
    attach_structure_3d_to_record,
    build_3dmol_viewer_html,
    plot_structure_3d_plotly,
    predict_structure_3d,
)
from ui.components import style_numeric_dataframe
from ui.session_schema import ActivePageContext
from ui.state import get_cached_local_esmfold_engine


def _execute_p5_3d_folding(
    ctx: ActivePageContext,
    chosen_3d_ids: List[str],
    rec_by_id_3d: Dict[str, PeptideRecord],
    backend_3d_choice: str,
    p5_local_allow_api: bool,
    uploaded_pdb_str: Optional[str],
) -> None:
    if not chosen_3d_ids:
        st.warning("Selecciona al menos un péptido candidato.")
        return
    if backend_3d_choice == "upload_pdb" and not uploaded_pdb_str:
        st.error("Sube primero un archivo `.pdb` válido para el modo Importar PDB.")
        return

    target_3d_ids = chosen_3d_ids[:1] if backend_3d_choice == "upload_pdb" else chosen_3d_ids
    reports_map: Dict[str, Structure3DReport] = dict(ctx.state.p5_structure_3d_reports)
    local_fold_eng = get_cached_local_esmfold_engine() if backend_3d_choice == "esmfold_local" else None
    eff_allow_net = (backend_3d_choice == "auto") or (
        backend_3d_choice == "esmfold_local" and bool(p5_local_allow_api)
    )
    spinner_msg = (
        "Plegando en GPU local con `facebook/esmfold_v1` (primera vez puede tardar por descarga de pesos ~2.7 GB)..."
        if backend_3d_choice == "esmfold_local"
        else "Ejecutando plegamiento y análisis geométrico 3D (`3D-HM`, `Rg`, hélice 3D)..."
    )
    mapped_backend = (
        "esmfold_local"
        if backend_3d_choice == "esmfold_local"
        else ("idealized" if backend_3d_choice == "idealized" else "auto")
    )
    with st.spinner(spinner_msg):
        for idx_r, rid in enumerate(target_3d_ids):
            rec_obj = rec_by_id_3d[rid]
            pdb_override = uploaded_pdb_str if (backend_3d_choice == "upload_pdb" and idx_r == 0) else None
            rep = predict_structure_3d(
                record=rec_obj,
                backend=mapped_backend,
                allow_network=eff_allow_net,
                uploaded_pdb_text=pdb_override,
                uploaded_source_label="Uploaded_PDB_PEPFOLD4_AF3",
                local_engine=local_fold_eng,
            )
            reports_map[rid] = rep
            attach_structure_3d_to_record(rec_obj, rep)
    ctx.state.p5_structure_3d_reports = reports_map
    st.success(f"Análisis 3D completado para {len(target_3d_ids)} candidato(s) y sincronizado al pool.")


def _render_p5_3d_reports_view(
    stored_3d: Dict[str, Structure3DReport],
    chosen_3d_ids: List[str],
    color_3d_scheme: str,
) -> None:
    active_reports = [stored_3d[rid] for rid in chosen_3d_ids if rid in stored_3d]
    if not active_reports:
        st.info("Pulsa **🧬 Ejecutar Validación Estructural 3D** para plegar e inspeccionar los candidatos Top-K.")
        return

    st.markdown("#### Resumen Comparativo de Geometría 3D")
    st.dataframe(style_numeric_dataframe(pd.DataFrame([rep.to_summary_dict() for rep in active_reports])), width="stretch")

    inspect_3d_id = st.selectbox(
        "Inspeccionar estructura 3D interactiva:",
        options=[rep.peptide_id for rep in active_reports],
        format_func=lambda rid: f"{stored_3d[rid].peptide_name} [{stored_3d[rid].source_backend}]",
        key="p5_inspect_3d_id",
    )
    sel_rep = stored_3d[inspect_3d_id]

    if sel_rep.is_fallback:
        st.warning(
            f"⚠️ **Modelo Geométrico Idealizado (`{sel_rep.source_backend}`):** "
            "respaldo determinista offline; no representa plegamiento predictivo ni pLDDT real."
        )
    else:
        st.success(f"✅ **Plegamiento 3D Real (`{sel_rep.source_backend}`)**")
    for w_msg in sel_rep.warnings:
        st.warning(f"⚠️ {w_msg}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("3D-HM (Eisenberg 3D)", f"{sel_rep.hydrophobic_moment_3d:.3f}")
    m2.metric("Hélice α 3D (%)", f"{sel_rep.helix_content_3d_pct:.1f}%")
    m3.metric("Radio de Giro Rg", f"{sel_rep.radius_of_gyration_a:.2f} Å")
    m4.metric("Dist. Extremo-Extremo", f"{sel_rep.end_to_end_distance_a:.2f} Å")
    m5.metric("pLDDT Medio", f"{sel_rep.mean_plddt:.1f}" if sel_rep.mean_plddt is not None else "N/A (Idealizado)")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown("**Visor Molecular Interactivo (`py3Dmol`)**")
        if HAS_PY3DMOL:
            components.html(build_3dmol_viewer_html(sel_rep, color_scheme=color_3d_scheme, width=620, height=460), height=480, scrolling=False)
        else:
            st.info("`py3Dmol` no está instalado; usa la vista Plotly 3D interactiva a la derecha.")
    with col_v2:
        st.markdown("**Traza Cα + Cadenas Laterales + Vector 3D-HM (Plotly Offline)**")
        st.plotly_chart(plot_structure_3d_plotly(sel_rep, color_by=color_3d_scheme), width="stretch")

    st.download_button(
        label=f"⬇️ Descargar PDB ({sel_rep.peptide_name}.pdb)",
        data=sel_rep.pdb_text.encode("utf-8"),
        file_name=f"{sel_rep.peptide_name}_3d.pdb",
        mime="chemical/x-pdb",
        key=f"dl_pdb_{sel_rep.peptide_id}",
    )


def render_p5_structure_3d_tab(ctx: ActivePageContext) -> None:
    if not ctx.filtered_pool:
        st.warning("El Peptide Pool activo está vacío. Carga candidatos en Panel 0.")
        return

    ranked_pool_3d = sorted(
        ctx.filtered_pool,
        key=lambda r: (-(r.functional.conservative_desirability or r.functional.desirability_score), -r.functional.hc50_um),
    )
    rec_by_id_3d = {r.id: r for r in ranked_pool_3d}
    valid_3d_ids = [r.id for r in ranked_pool_3d]
    default_top_ids = valid_3d_ids[: min(3, len(valid_3d_ids))]
    if "p5_selected_3d_ids" not in ctx.state.raw:
        ctx.state.raw["p5_selected_3d_ids"] = default_top_ids
    else:
        pruned_3d = [rid for rid in ctx.state.raw["p5_selected_3d_ids"] if rid in rec_by_id_3d]
        ctx.state.raw["p5_selected_3d_ids"] = pruned_3d or default_top_ids

    c3d_1, c3d_2, c3d_3 = st.columns([1.6, 1.1, 1.0])
    with c3d_1:
        chosen_3d_ids = st.multiselect(
            "Candidatos Top-K para validación 3D:",
            options=valid_3d_ids,
            format_func=lambda rid: (
                f"{rec_by_id_3d[rid].name} (Gen_{rec_by_id_3d[rid].generation}, "
                f"{rec_by_id_3d[rid].descriptors.length} aa, D={rec_by_id_3d[rid].functional.desirability_score:.2f})"
            ),
            key="p5_selected_3d_ids",
        )
    with c3d_2:
        backend_opts = (
            ["esmfold_local", "auto", "idealized", "upload_pdb"] if HAS_LOCAL_ESMFOLD else ["auto", "idealized", "upload_pdb"]
        )
        backend_3d_choice = st.selectbox(
            "Motor de plegamiento 3D:",
            options=backend_opts,
            format_func=lambda b: {
                "esmfold_local": "ESMFold Local GPU/CPU (facebook/esmfold_v1 — Sin API externa)",
                "auto": "ESMFold API Remota (api.esmatlas.com + caché)",
                "idealized": "Hélice Alfa Idealizada 3D (100% Offline)",
                "upload_pdb": "Importar PDB Externo (PEP-FOLD4 / AlphaFold3)",
            }[b],
            index=0,
            key="p5_backend_3d",
        )
    with c3d_3:
        color_3d_scheme = st.radio(
            "Coloreado 3D:",
            options=["hydrophobicity", "plddt"],
            format_func=lambda c: "Hidrofobicidad (Caras)" if c == "hydrophobicity" else "Confianza pLDDT",
            horizontal=True,
            key="p5_color_3d",
        )

    p5_local_allow_api = False
    if backend_3d_choice == "esmfold_local":
        st.caption(
            "ℹ️ **ESMFold Local (`facebook/esmfold_v1`):** corre en tu GPU CUDA (fp16 en ESM + trunk fp32) "
            "con caché PDB en disco (`data/cache/structures_3d/`). La primera ejecución descarga ~2.7 GB una única vez."
        )
        p5_local_allow_api = st.checkbox("Permitir respaldo a API remota ESMFold si falla el motor local", value=False, key="p5_local_allow_api")

    uploaded_pdb_str: Optional[str] = None
    if backend_3d_choice == "upload_pdb":
        if len(chosen_3d_ids) > 1:
            st.warning(
                "⚠️ En modo **Importar PDB Externo** se evaluará únicamente el **primer candidato seleccionado** "
                "para evitar generar respaldos idealizados silenciosos en el resto."
            )
        up_pdb = st.file_uploader(
            "Sube un archivo `.pdb` generado en PEP-FOLD4, AlphaFold3 o ColabFold (se asignará al primer candidato seleccionado):",
            type=["pdb", "ent"],
            key="p5_pdb_uploader",
        )
        if up_pdb is not None:
            uploaded_pdb_str = up_pdb.read().decode("utf-8", errors="replace")

    if st.button("🧬 Ejecutar Validación Estructural 3D", type="primary", key="btn_run_p5_3d"):
        _execute_p5_3d_folding(ctx, chosen_3d_ids, rec_by_id_3d, backend_3d_choice, p5_local_allow_api, uploaded_pdb_str)

    _render_p5_3d_reports_view(ctx.state.p5_structure_3d_reports, chosen_3d_ids, color_3d_scheme)
