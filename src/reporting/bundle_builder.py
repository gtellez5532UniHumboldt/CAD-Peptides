"""
Empaquetador global ZIP + PDF reproducible (`build_global_report_bundle`).
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.descriptors_mod1 import (
    plot_chemical_space_2d,
    plot_helical_wheel,
    records_to_dataframe,
)
from src.functional_mod2 import (
    plot_multiobjective_radar,
    plot_viability_quadrants,
)
from src.models import FilterConfig, NeighborHit, PeptideRecord
from src.reporting.charts_png import (
    _safe_filename,
    render_chemical_space_png,
    render_helical_wheels_grid_png,
    render_structure_3d_png,
    render_topology_2d_png,
    render_viability_quadrants_png,
)
from src.reporting.html_builder import build_offline_panel_html_pages
from src.reporting.pdf_builder import build_global_pdf_report
from src.session_manager import sanitize_session_name, serialize_session_state

logger = logging.getLogger(__name__)


def _collect_png_assets(
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    selected_ids: Optional[Sequence[str]],
    topology_cache: Optional[Dict[str, Any]],
    rel_3d: Dict[str, Any],
) -> Tuple[Dict[str, bytes], List[PeptideRecord]]:
    png_assets: Dict[str, bytes] = {
        "m1_chemical_space_2d.png": render_chemical_space_png(records, selected_ids=selected_ids),
        "m2_viability_quadrants.png": render_viability_quadrants_png(records, filter_cfg, selected_ids=selected_ids),
    }

    sel_set = set(selected_ids or [])
    wheel_order = [r for r in records if r.id in sel_set] + [r for r in records if r.id not in sel_set]
    wheels_png = render_helical_wheels_grid_png(wheel_order, max_wheels=4)
    if wheels_png:
        png_assets["m1_helical_wheels_grid.png"] = wheels_png

    if topology_cache:
        kde_r = topology_cache.get("kde_res") or {}
        t_df = (
            kde_r.get("proj_df")
            if isinstance(kde_r, dict) and isinstance(kde_r.get("proj_df"), pd.DataFrame) and not kde_r["proj_df"].empty
            else topology_cache.get("proj_df")
        )
        t_lbl = kde_r.get("method_label") or topology_cache.get("used_method_label", "Topología 2D")
        hull_xy = kde_r.get("hull_xy") if isinstance(kde_r, dict) else None
        if isinstance(t_df, pd.DataFrame) and not t_df.empty:
            topo_png = render_topology_2d_png(t_df, method_label=str(t_lbl), hull_xy=hull_xy, selected_ids=selected_ids)
            if topo_png:
                png_assets["m3_topology_2d.png"] = topo_png

    for rid, rep in rel_3d.items():
        p3d_png = render_structure_3d_png(rep)
        if p3d_png:
            png_assets[f"p5_3d_{_safe_filename(rep.peptide_name, rid)}.png"] = p3d_png

    return png_assets, wheel_order


def _append_interactive_html_to_zip(
    add_fn: Any,
    records: Sequence[PeptideRecord],
    wheel_order: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    selected_ids: Optional[Sequence[str]],
    topology_cache: Optional[Dict[str, Any]],
    al_candidates: Optional[Sequence[Any]],
    rel_3d: Dict[str, Any],
    plotly_ref: Any,
) -> None:
    chart_specs = [
        ("graficos_interactivos_html/m1_espacio_quimico_2d.html", lambda: plot_chemical_space_2d(records, selected_ids=selected_ids)),
        ("graficos_interactivos_html/m2_cuadrantes_viabilidad.html", lambda: plot_viability_quadrants(records, filter_cfg=filter_cfg, selected_ids=selected_ids)),
        ("graficos_interactivos_html/m2_radar_multiobjetivo.html", lambda: plot_multiobjective_radar(records[:8])),
    ]
    for arc_name, builder in chart_specs:
        try:
            add_fn(arc_name, builder().to_html(include_plotlyjs=plotly_ref))
        except Exception:
            logger.debug("Skipping %s HTML export", arc_name, exc_info=True)

    for rec in wheel_order[:6]:
        if rec.helical.wheel_points:
            try:
                add_fn(
                    f"graficos_interactivos_html/m1_rueda_{_safe_filename(rec.name, rec.id)}.html",
                    plot_helical_wheel(rec).to_html(include_plotlyjs=plotly_ref),
                )
            except Exception:
                logger.debug("Skipping helical wheel HTML for %s", rec.name, exc_info=True)

    if topology_cache and topology_cache.get("kde_res"):
        try:
            from src.database_mod3 import plot_kde_chemical_space_hotspots

            fkde = plot_kde_chemical_space_hotspots(topology_cache["kde_res"], selected_ids=selected_ids)
            add_fn("graficos_interactivos_html/m3_topologia_kde_hull.html", fkde.to_html(include_plotlyjs=plotly_ref))
        except Exception:
            logger.debug("Skipping KDE topology HTML export", exc_info=True)

    if al_candidates:
        try:
            from src.active_learning import plot_active_learning_pareto

            add_fn(
                "graficos_interactivos_html/p5_active_learning_pareto.html",
                plot_active_learning_pareto(al_candidates).to_html(include_plotlyjs=plotly_ref),
            )
        except Exception:
            logger.debug("Skipping active learning HTML export", exc_info=True)

    for rid, rep in rel_3d.items():
        try:
            from src.structure_3d import plot_structure_3d_plotly

            f3d = plot_structure_3d_plotly(rep, color_by="hydrophobicity")
            add_fn(
                f"graficos_interactivos_html/p5_estructura_3d_{_safe_filename(rep.peptide_name, rid)}.html",
                f3d.to_html(include_plotlyjs=plotly_ref),
            )
        except Exception:
            logger.debug("Skipping 3D structure HTML export for %s", rep.peptide_name, exc_info=True)


def _append_msa_and_3d_artifacts(
    add_fn: Any,
    rel_3d: Dict[str, Any],
    msa_result: Optional[Any],
) -> bool:
    if rel_3d:
        summary_3d_list = []
        for rid, rep in rel_3d.items():
            add_fn(f"modelos_3d_pdb/{_safe_filename(rep.peptide_name, rid)}_3d.pdb", rep.pdb_text)
            summary_3d_list.append(rep.to_summary_dict())
        add_fn("modelos_3d_pdb/resumen_3d.json", json.dumps(summary_3d_list, indent=2, ensure_ascii=False))

    has_msa = bool(msa_result is not None and getattr(msa_result, "entries", None))
    if not has_msa:
        return False
    try:
        from src.msa_alignment import render_rasmol_alignment_html

        add_fn("alineamiento_msa/alineamiento_clustal.aln", str(msa_result.clustal_aln_text))
        add_fn("alineamiento_msa/alineamiento.fasta", str(msa_result.aligned_fasta_text))
        pim_labels = [f"{e.name} [{e.group_label}]" for e in msa_result.entries]
        df_pim = pd.DataFrame(msa_result.identity_matrix, index=pim_labels, columns=pim_labels)
        add_fn("alineamiento_msa/matriz_identidad_pim.csv", df_pim.to_csv())
        add_fn(
            "alineamiento_msa/visor_rasmol_offline.html",
            render_rasmol_alignment_html(msa_result, mode="full", show_legend=True),
        )
        return True
    except Exception:
        logger.warning("Failed writing MSA artifacts into global report ZIP", exc_info=True)
        return False


def build_global_report_bundle(
    project_name: str,
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    active_generations: Optional[Dict[str, bool]] = None,
    selected_ids: Optional[Sequence[str]] = None,
    infill_target_point: Optional[Dict[str, float]] = None,
    topology_cache: Optional[Dict[str, Any]] = None,
    knn_hits: Optional[Sequence[NeighborHit]] = None,
    motor_a_state: Optional[Dict[str, Any]] = None,
    motor_b_state: Optional[Dict[str, Any]] = None,
    structure_reports: Optional[Dict[str, Any]] = None,
    al_candidates: Optional[Sequence[Any]] = None,
    wetlab_summary_df: Optional[pd.DataFrame] = None,
    msa_result: Optional[Any] = None,
    include_interactive_html: bool = True,
    include_panel_html: bool = True,
) -> Tuple[bytes, bytes, Dict[str, Any]]:
    """Construye simultáneamente informe PDF, paquete reproducible ZIP y manifiesto."""
    if not records:
        raise ValueError("No hay péptidos seleccionados para generar el reporte global.")

    safe_proj = sanitize_session_name(project_name or "CAD_Peptides_Proyecto")
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rec_ids = {r.id for r in records}
    rel_3d = {rid: rep for rid, rep in (structure_reports or {}).items() if rid in rec_ids}

    png_assets, wheel_order = _collect_png_assets(
        records=records,
        filter_cfg=filter_cfg,
        selected_ids=selected_ids,
        topology_cache=topology_cache,
        rel_3d=rel_3d,
    )

    pdf_bytes = build_global_pdf_report(
        project_name=project_name or safe_proj,
        records=records,
        filter_cfg=filter_cfg,
        selected_ids=selected_ids,
        png_assets=png_assets,
        structure_reports=rel_3d,
        knn_hits=knn_hits,
        al_candidates=al_candidates,
        wetlab_summary_df=wetlab_summary_df,
    )

    zip_buf = io.BytesIO()
    files_list: List[str] = []

    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add(arcname: str, payload: bytes | str) -> None:
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            zf.writestr(arcname, data)
            files_list.append(arcname)

        pdf_name = f"informe_global_{safe_proj}_{ts_str}.pdf"
        _add(pdf_name, pdf_bytes)

        n_panel_html = 0
        if include_panel_html:
            panel_pages = build_offline_panel_html_pages(
                project_name=project_name or safe_proj,
                records=records,
                filter_cfg=filter_cfg,
                pdf_filename=pdf_name,
                selected_ids=selected_ids,
                topology_cache=topology_cache,
                knn_hits=knn_hits,
                motor_a_state=motor_a_state,
                motor_b_state=motor_b_state,
                structure_reports=rel_3d,
                al_candidates=al_candidates,
                wetlab_summary_df=wetlab_summary_df,
            )
            for arc_p, content_p in panel_pages.items():
                _add(arc_p, content_p)
                if arc_p.endswith(".html"):
                    n_panel_html += 1

        df_full = records_to_dataframe(records)
        m1_cols = [
            c for c in [
                "id", "name", "generation", "parent_id", "origin_module", "raw_sequence", "canonical_sequence",
                "length", "mw", "net_charge_ph7_4", "net_charge_ph6_4", "delta_charge_tumor_blood", "pi",
                "mu_h", "mu_h_global", "hydrophobic_ratio", "aliphatic_index", "boman_index", "gravy",
                "helix_propensity_pct", "half_life_min", "crippen_logp", "tpsa",
                "total_cleavage_sites", "proteolysis_protection_pct", "aggregation_score",
                "max_aggregation_window", "solubility_score", "spps_difficulty_score",
                "developability_score", "developability_pass",
            ]
            if c in df_full.columns
        ]
        m2_cols = [
            c for c in [
                "id", "name", "generation", "acp_score", "acp_ci_low", "acp_ci_high",
                "acp_ensemble_prob", "amp_ensemble_prob", "amp_ci_low", "amp_ci_high",
                "toxicity_prob", "hemolysis_prob", "tox_hemo_sum", "tox_ci_high",
                "hc50_um", "hc50_ci_low", "hc50_ci_high", "selectivity_index",
                "desirability_score", "conservative_desirability", "ad_status", "ad_distance",
                "prediction_source", "viability_status", "filter_reasons",
            ]
            if c in df_full.columns
        ]
        _add("tablas/m1_descriptores_desarrollabilidad.csv", df_full[m1_cols].to_csv(index=False))
        _add("tablas/m2_prediccion_funcional_conformal.csv", df_full[m2_cols].to_csv(index=False))
        _add("tablas/tabla_maestra_completa.csv", df_full.to_csv(index=False))

        if knn_hits:
            _add("tablas/m3_vecinos_knn.csv", pd.DataFrame([vars(h) for h in knn_hits]).to_csv(index=False))
        if rel_3d:
            _add("tablas/p5_metricas_3d.csv", pd.DataFrame([rep.to_summary_dict() for rep in rel_3d.values()]).to_csv(index=False))
        if al_candidates:
            _add("tablas/p5_active_learning.csv", pd.DataFrame([c.to_dict() for c in al_candidates]).to_csv(index=False))
        if wetlab_summary_df is not None and not wetlab_summary_df.empty:
            _add("tablas/wetlab_consolidado.csv", wetlab_summary_df.to_csv(index=False))

        for fname, png_b in png_assets.items():
            _add(f"graficos_png/{fname}", png_b)

        if include_interactive_html:
            plotly_ref: Any = "../paneles_html/plotly.min.js" if include_panel_html else "cdn"
            _append_interactive_html_to_zip(
                _add, records, wheel_order, filter_cfg, selected_ids, topology_cache, al_candidates, rel_3d, plotly_ref
            )

        has_msa = _append_msa_and_3d_artifacts(_add, rel_3d, msa_result)

        snap_payload = serialize_session_state(
            session_name=project_name or safe_proj,
            peptide_pool=records,
            filter_config=filter_cfg,
            active_generations=active_generations or {f"Gen_{r.generation}": True for r in records},
            selected_peptide_ids=list(selected_ids or []),
            infill_target_point=infill_target_point,
        )
        _add("sesion_reproducible.json", json.dumps(snap_payload, indent=2, ensure_ascii=False))

        manifest = {
            "project_name": project_name or safe_proj,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "n_peptides": len(records),
            "n_viable_m2": sum(1 for r in records if r.functional.passes_exclusion_filters),
            "n_models_3d": len(rel_3d),
            "n_png_charts": len(png_assets),
            "n_panel_html": n_panel_html,
            "has_msa_alignment": has_msa,
            "offline_plotlyjs_bundled": bool(include_panel_html),
            "files_count": len(files_list) + 1,
            "files": sorted(files_list + ["manifest_reporte.json"]),
        }
        _add("manifest_reporte.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    return pdf_bytes, zip_buf.getvalue(), manifest
