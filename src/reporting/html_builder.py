"""
Generador de copias HTML interactivas offline por panel (con plotly.min.js local).
"""

from __future__ import annotations

import html
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from plotly.offline import get_plotlyjs

from src.descriptors_mod1 import (
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    records_to_dataframe,
)
from src.functional_mod2 import (
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
)
from src.models import FilterConfig, NeighborHit, PeptideRecord

logger = logging.getLogger(__name__)

_PANEL_CSS = """
:root {
  --bg: #0b1120;
  --surface: #111827;
  --card: #1e293b;
  --border: #334155;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --ok: #10b981;
  --warn: #f59e0b;
  --bad: #ef4444;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.5;
}
.topbar {
  position: sticky; top: 0; z-index: 50;
  background: rgba(15, 23, 42, 0.96);
  border-bottom: 1px solid var(--border);
  padding: 0.75rem 1.5rem;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem;
}
.brand { font-weight: 700; font-size: 1.05rem; color: var(--accent); }
.proj-badge {
  font-size: 0.82rem; color: #cbd5e1;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.35);
  padding: 0.25rem 0.65rem; border-radius: 999px;
}
.nav {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 0.55rem 1.5rem; display: flex; flex-wrap: wrap; gap: 0.5rem;
}
.nav a {
  color: var(--muted); text-decoration: none; font-size: 0.86rem; font-weight: 600;
  padding: 0.35rem 0.75rem; border-radius: 0.45rem; border: 1px solid transparent;
}
.nav a:hover { color: var(--text); background: var(--card); }
.nav a.active { color: #0b1120; background: var(--accent); border-color: var(--accent); }
.container { max-width: 1440px; margin: 0 auto; padding: 1.4rem 1.5rem 3rem; }
h1 { font-size: 1.5rem; margin: 0 0 0.4rem; color: #f8fafc; }
h2 { font-size: 1.15rem; margin: 1.6rem 0 0.65rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
h3 { font-size: 0.98rem; margin: 1.1rem 0 0.45rem; color: #cbd5e1; }
.meta { font-size: 0.86rem; color: var(--muted); margin-bottom: 1.1rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 0.85rem; margin: 1rem 0 1.4rem; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 0.65rem; padding: 0.85rem 1rem; }
.kpi .lbl { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi .val { font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin-top: 0.2rem; }
.card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 1rem; margin: 1rem 0; }
.nav-card {
  display: block; text-decoration: none; color: inherit;
  background: var(--card); border: 1px solid var(--border); border-radius: 0.7rem; padding: 1rem 1.15rem;
}
.nav-card:hover { border-color: var(--accent); }
.nav-card .title { font-weight: 700; color: var(--accent); margin-bottom: 0.3rem; }
.nav-card .desc { font-size: 0.85rem; color: var(--muted); }
.chart-box {
  background: var(--surface); border: 1px solid var(--border); border-radius: 0.7rem;
  padding: 0.7rem; margin: 0.9rem 0; overflow: hidden;
}
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 1rem; }
.table-wrap {
  overflow-x: auto; background: var(--surface); border: 1px solid var(--border);
  border-radius: 0.65rem; margin: 0.75rem 0 1.2rem;
}
table.pd-table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
table.pd-table th {
  background: #0f172a; color: #38bdf8; text-align: left;
  padding: 0.55rem 0.65rem; border-bottom: 1px solid var(--border); white-space: nowrap;
}
table.pd-table td {
  padding: 0.45rem 0.65rem; border-bottom: 1px solid rgba(51, 65, 85, 0.55); white-space: nowrap;
}
table.pd-table tr:nth-child(even) td { background: rgba(30, 41, 59, 0.45); }
.note-box {
  background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.35);
  border-radius: 0.6rem; padding: 0.8rem 1rem; color: #cbd5e1; font-size: 0.86rem; margin: 0.75rem 0;
}
.viewer3d-wrap {
  background: #0f172a; border: 1px solid var(--border); border-radius: 0.65rem;
  padding: 0.5rem; overflow: hidden;
}
"""

_NAV_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("index.html", "🏠 Resumen"),
    ("modulo_1_descriptores.html", "📊 Módulo 1: Descriptores"),
    ("modulo_2_funcional.html", "🎯 Módulo 2: Funcional & Conformal"),
    ("modulo_3_topologia_knn.html", "🌐 Módulo 3: Topología & k-NN"),
    ("panel_4_mutadores.html", "🧬 Panel 4: Mutadores"),
    ("panel_5_3d_active_learning.html", "🔬 Panel 5: 3D & Wet-Lab"),
)


def _df_to_styled_html(df: pd.DataFrame, max_rows: int = 200) -> str:
    if df is None or df.empty:
        return '<div class="note-box">Sin datos registrados en esta tabla para el alcance seleccionado.</div>'
    clean_df = df.head(max_rows).copy()
    tbl_html = clean_df.to_html(index=False, escape=True, classes="pd-table", border=0, na_rep="-")
    return f'<div class="table-wrap">{tbl_html}</div>'


def _plotly_div(fig: Any) -> str:
    try:
        snippet = fig.to_html(full_html=False, include_plotlyjs=False)
        return f'<div class="chart-box">{snippet}</div>'
    except Exception as exc:
        logger.debug("Plotly HTML export failed: %s", exc, exc_info=True)
        return f'<div class="note-box">No se pudo renderizar el gráfico interactivo ({html.escape(str(exc))}).</div>'


def _wrap_panel_page(
    page_filename: str,
    page_title: str,
    project_name: str,
    generated_at: str,
    body_html: str,
    include_plotly_script: bool = True,
) -> str:
    nav_links = "\n".join(
        f'<a href="{fname}" class="{"active" if fname == page_filename else ""}">{label}</a>'
        for fname, label in _NAV_ITEMS
    )
    plotly_tag = '<script src="plotly.min.js"></script>' if include_plotly_script else ""
    safe_proj = html.escape(project_name)
    safe_title = html.escape(page_title)
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title} — {safe_proj} | CAD-Peptides</title>
  <style>{_PANEL_CSS}</style>
  {plotly_tag}
</head>
<body>
  <div class="topbar">
    <div class="brand">🧬 CAD-Peptides — Instantánea Interactiva Offline</div>
    <div class="proj-badge">📁 Proyecto: {safe_proj} &nbsp;|&nbsp; {html.escape(generated_at)}</div>
  </div>
  <nav class="nav">{nav_links}</nav>
  <main class="container">
    {body_html}
  </main>
</body>
</html>
"""


def _build_html_index_page(
    clean_proj: str,
    now_str: str,
    pdf_filename: str,
    filter_cfg: FilterConfig,
    records: Sequence[PeptideRecord],
    df_full: pd.DataFrame,
    rel_3d_count: int,
) -> str:
    n_tot = len(records)
    n_viab = sum(1 for r in records if r.functional.passes_exclusion_filters)
    n_plm = sum(1 for r in records if r.functional.plm_model_id)
    gens = sorted({f"Gen_{r.generation}" for r in records})
    idx_cols = [
        c for c in ["name", "generation", "length", "mw", "net_charge_ph7_4", "mu_h", "acp_score", "hc50_um", "ad_status", "viability_status", "raw_sequence"]
        if c in df_full.columns
    ]
    idx_body = f"""
    <h1>📁 Proyecto: {html.escape(clean_proj)}</h1>
    <div class="meta">
      Copia interactiva offline generada el {html.escape(now_str)} · Objetivo: <b>{html.escape(filter_cfg.targeting_mode)}</b> ·
      Cortes M2: ACP &gt; {filter_cfg.min_acp_score:.2f}, AMP &gt; {filter_cfg.min_amp_prob:.2f}, Tox+Hemo &lt; {filter_cfg.max_tox_hemo_sum:.2f}, HC50 &gt; {filter_cfg.min_hc50_um:.1f} µM ·
      <a href="../{html.escape(pdf_filename)}" style="color:#38bdf8;">📄 Abrir Informe PDF</a>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Péptidos Analizados</div><div class="val">{n_tot}</div></div>
      <div class="kpi"><div class="lbl">Viables (Módulo 2)</div><div class="val">{n_viab} / {n_tot}</div></div>
      <div class="kpi"><div class="lbl">Generaciones</div><div class="val">{html.escape(', '.join(gens) or '-')}</div></div>
      <div class="kpi"><div class="lbl">Con PLM + Conformal</div><div class="val">{n_plm} / {n_tot}</div></div>
      <div class="kpi"><div class="lbl">Modelos 3D (.pdb)</div><div class="val">{rel_3d_count}</div></div>
    </div>
    <h2>Navegación por Paneles</h2>
    <div class="card-grid">
      <a class="nav-card" href="modulo_1_descriptores.html"><div class="title">📊 Módulo 1: Descriptores y Ruedas</div><div class="desc">Tabla fisicoquímica + desarrollabilidad, espacio químico 2D, ruedas helicoidales alfa y clustering.</div></a>
      <a class="nav-card" href="modulo_2_funcional.html"><div class="title">🎯 Módulo 2: Predicción Funcional</div><div class="desc">Consenso 5× ACP / 5× AMP, intervalos Conformales 90%, AD, cuadrantes, radar, tejidos, cepas y Cavaco.</div></a>
      <a class="nav-card" href="modulo_3_topologia_knn.html"><div class="title">🌐 Módulo 3: Topología y k-NN</div><div class="desc">UMAP, KDE + Convex Hull AD, mapa SOM, hotspots inexplorados y vecinos más cercanos en bóveda.</div></a>
      <a class="nav-card" href="panel_4_mutadores.html"><div class="title">🧬 Panel 4: Rediseño y Mutadores</div><div class="desc">Resultados capturados del Motor A fisicoquímico/evolutivo y Motor B Infill NSGA-II (Frente de Pareto).</div></a>
      <a class="nav-card" href="panel_5_3d_active_learning.html"><div class="title">🔬 Panel 5: Validación 3D y Wet-Lab</div><div class="desc">Métricas 3D-HM, modelos 3D interactivos, Active Learning MaxMin y resumen experimental GM-MIC/PBMCs/HC50.</div></a>
    </div>
    <h2>Resumen Rápido de Péptidos Incluidos</h2>
    {_df_to_styled_html(df_full[idx_cols])}
    """
    return _wrap_panel_page(
        "index.html", "Resumen del Proyecto", clean_proj, now_str, idx_body, include_plotly_script=False
    )


def _build_html_m1_page(
    clean_proj: str,
    now_str: str,
    records: Sequence[PeptideRecord],
    wheel_order: Sequence[PeptideRecord],
    df_full: pd.DataFrame,
    selected_ids: Optional[Sequence[str]],
) -> str:
    m1_cols = [
        c for c in [
            "name", "generation", "length", "mw", "net_charge_ph7_4", "net_charge_ph6_4",
            "delta_charge_tumor_blood", "pi", "mu_h", "mu_h_global", "hydrophobic_ratio",
            "aliphatic_index", "boman_index", "gravy", "helix_propensity_pct", "half_life_min",
            "total_cleavage_sites", "proteolysis_protection_pct", "max_aggregation_window",
            "solubility_score", "spps_difficulty_score", "developability_score", "raw_sequence",
        ]
        if c in df_full.columns
    ]
    m1_parts = [
        "<h1>📊 Módulo 1: Descriptores Fisicoquímicos, Hélice Alfa y Desarrollabilidad</h1>",
        "<h2>Tabla Maestra Fisicoquímica y Desarrollabilidad</h2>",
        _df_to_styled_html(df_full[m1_cols]),
        "<h2>Espacio Químico 2D Interactivo</h2>",
        _plotly_div(plot_chemical_space_2d(records, selected_ids=selected_ids)),
    ]
    wheel_divs = [_plotly_div(plot_helical_wheel(rec)) for rec in wheel_order[:6] if rec.helical.wheel_points]
    if wheel_divs:
        m1_parts.append("<h2>Ruedas Helicoidales Alfa Interactivas (Top / Seleccionadas)</h2>")
        m1_parts.append(f'<div class="two-col">{"".join(wheel_divs)}</div>')
    if len(records) >= 3:
        try:
            m1_parts.append("<h2>Clustering Jerárquico Aglomerativo</h2>")
            m1_parts.append(_plotly_div(plot_hierarchical_clustering(records)))
        except Exception:
            logger.debug("Hierarchical clustering chart failed in HTML report", exc_info=True)
    return _wrap_panel_page(
        "modulo_1_descriptores.html", "Módulo 1: Descriptores", clean_proj, now_str, "\n".join(m1_parts)
    )


def _build_html_m2_page(
    clean_proj: str,
    now_str: str,
    records: Sequence[PeptideRecord],
    df_full: pd.DataFrame,
    filter_cfg: FilterConfig,
    selected_ids: Optional[Sequence[str]],
) -> str:
    m2_cols = [
        c for c in [
            "name", "generation", "acp_score", "acp_ci_low", "acp_ci_high",
            "acp_ensemble_prob", "amp_ensemble_prob", "toxicity_prob", "hemolysis_prob",
            "tox_hemo_sum", "hc50_um", "hc50_ci_low", "hc50_ci_high", "selectivity_index",
            "desirability_score", "conservative_desirability", "ad_status", "ad_distance",
            "prediction_source", "viability_status", "filter_reasons",
        ]
        if c in df_full.columns
    ]
    m2_parts = [
        "<h1>🎯 Módulo 2: Predicción Funcional Multimodelo, Conformal 90% y Selectividad</h1>",
        "<h2>Tabla Semáforo Funcional y Dominio de Aplicabilidad (AD)</h2>",
        _df_to_styled_html(df_full[m2_cols]),
        "<h2>Cuadrantes de Viabilidad Terapéutica y Perfil Radar</h2>",
        '<div class="two-col">'
        + _plotly_div(plot_viability_quadrants(records, filter_cfg=filter_cfg, selected_ids=selected_ids))
        + _plotly_div(plot_multiobjective_radar(records[:8]))
        + "</div>",
        "<h2>Consenso de Predictores Redundantes (5× ACP y 5× AMP)</h2>",
        '<div class="two-col">'
        + _plotly_div(plot_redundant_predictors_comparison(records[:12], domain="ACP"))
        + _plotly_div(plot_redundant_predictors_comparison(records[:12], domain="AMP"))
        + "</div>",
        "<h2>Perfiles por Tejido Tumoral (xDeep-AcPEP), 11 Cepas (PyAMPA) y Vida Media (Cavaco)</h2>",
        _plotly_div(plot_xdeep_acpep_tissues_heatmap(records[:15])),
        _plotly_div(plot_pyampa_strain_heatmap(records[:15])),
        _plotly_div(plot_cavaco_halflife_breakdown(records[:15])),
    ]
    return _wrap_panel_page(
        "modulo_2_funcional.html", "Módulo 2: Funcional", clean_proj, now_str, "\n".join(m2_parts)
    )


def _build_html_m3_page(
    clean_proj: str,
    now_str: str,
    topology_cache: Optional[Dict[str, Any]],
    knn_hits: Optional[Sequence[NeighborHit]],
    selected_ids: Optional[Sequence[str]],
) -> str:
    m3_parts = ["<h1>🌐 Módulo 3: Bases de Datos, Topología del Espacio Químico y k-NN</h1>"]
    if topology_cache:
        from src.database_mod3 import (
            plot_chemical_space_manifold_2d,
            plot_kde_chemical_space_hotspots,
            plot_som_kohonen_map,
        )

        m3_charts: List[str] = []
        p_df = topology_cache.get("proj_df")
        if isinstance(p_df, pd.DataFrame) and not p_df.empty:
            m3_charts.append(
                _plotly_div(
                    plot_chemical_space_manifold_2d(
                        proj_df=p_df,
                        method_label=str(topology_cache.get("used_method_label", "Topología 2D")),
                        selected_ids=selected_ids,
                    )
                )
            )
        kde_r = topology_cache.get("kde_res")
        if isinstance(kde_r, dict) and isinstance(kde_r.get("proj_df"), pd.DataFrame) and not kde_r["proj_df"].empty:
            m3_charts.append(
                _plotly_div(plot_kde_chemical_space_hotspots(kde_r, surface_mode="potential", selected_ids=selected_ids))
            )
        elif topology_cache.get("som_res"):
            m3_charts.append(
                _plotly_div(plot_som_kohonen_map(topology_cache["som_res"], metric_mode="potential", selected_ids=selected_ids))
            )
        if m3_charts:
            m3_parts.append("<h2>Mapas Topológicos 2D (Bóveda DB vs. Pool Activo)</h2>")
            m3_parts.append(f'<div class="two-col">{"".join(m3_charts)}</div>')

        hs_list = (kde_r.get("hotspots", []) if isinstance(kde_r, dict) else []) or (
            topology_cache.get("som_res", {}).get("hotspots", []) if isinstance(topology_cache.get("som_res"), dict) else []
        )
        if hs_list:
            hs_df = pd.DataFrame(
                [
                    {
                        "Hotspot": h.hotspot_id,
                        "Potencial": h.potential_score,
                        "Carga Obj.": h.target_descriptors.get("net_charge_ph7_4", 0.0),
                        "μH Obj.": h.target_descriptors.get("mu_h", 0.0),
                        "HR Obj.": h.target_descriptors.get("hydrophobic_ratio", 0.0),
                        "Vecinos Conocidos": ", ".join(h.nearest_known_peptides),
                        "Justificación": h.rationale,
                    }
                    for h in hs_list
                ]
            )
            m3_parts.append("<h2>Hotspots Inexplorados Detectados</h2>")
            m3_parts.append(_df_to_styled_html(hs_df))
    else:
        m3_parts.append('<div class="note-box">No se había ejecutado la topología del Módulo 3 al momento de generar este reporte.</div>')

    if knn_hits:
        from src.database_mod3 import plot_knn_distance_comparison

        q_name = knn_hits[0].query_name
        m3_parts.append(f"<h2>Rastreo de Vecinos Más Cercanos (k-NN para {html.escape(q_name)})</h2>")
        m3_parts.append(_plotly_div(plot_knn_distance_comparison(q_name, knn_hits)))
        m3_parts.append(_df_to_styled_html(pd.DataFrame([vars(h) for h in knn_hits])))
    else:
        m3_parts.append('<div class="note-box">No se había ejecutado la consulta k-NN al momento de generar este reporte.</div>')

    return _wrap_panel_page(
        "modulo_3_topologia_knn.html", "Módulo 3: Topología y k-NN", clean_proj, now_str, "\n".join(m3_parts)
    )


def _build_html_p4_page(
    clean_proj: str,
    now_str: str,
    records: Sequence[PeptideRecord],
    motor_a_state: Optional[Dict[str, Any]],
    motor_b_state: Optional[Dict[str, Any]],
    selected_ids: Optional[Sequence[str]],
) -> str:
    p4_parts = ["<h1>🧬 Panel 4: Rediseño Dirigido, Motor A y Motor B (Infill NSGA-II)</h1>"]
    has_p4_any = False
    if motor_a_state and motor_a_state.get("candidates"):
        from src.mutator_panel4 import candidates_to_dataframe, plot_mutation_alignment_matrix

        has_p4_any = True
        ma_cands = motor_a_state["candidates"]
        p4_parts.append(f"<h2>Motor A — Variantes Generadas para {html.escape(str(motor_a_state.get('seed_name', 'Semilla')))}</h2>")
        p4_parts.append(_df_to_styled_html(candidates_to_dataframe(ma_cands)))
        seed_match = next((r for r in records if r.id == motor_a_state.get("seed_id")), None)
        if seed_match is not None:
            p4_parts.append(_plotly_div(plot_mutation_alignment_matrix(seed_match, ma_cands, max_rows=10)))
    if motor_b_state and isinstance(motor_b_state.get("res"), dict) and motor_b_state["res"].get("pareto_candidates"):
        from src.mutator_panel4 import (
            candidates_to_dataframe,
            plot_infill_chemical_space_trajectory,
            plot_pareto_front_tradeoff,
        )

        has_p4_any = True
        mb_res = motor_b_state["res"]
        mb_pareto = mb_res.get("pareto_candidates", [])
        mb_all = mb_res.get("all_candidates", [])
        x_col = str(motor_b_state.get("x_col", "net_charge_ph7_4"))
        y_col = str(motor_b_state.get("y_col", "mu_h"))
        p4_parts.append("<h2>Motor B — Frente de Pareto NSGA-II (Infill Mutator)</h2>")
        p4_parts.append(_df_to_styled_html(candidates_to_dataframe(mb_pareto, x_col=x_col, y_col=y_col)))
        seed_b = next((r for r in records if r.id == motor_b_state.get("seed_id")), None)
        mb_plots: List[str] = []
        if seed_b is not None:
            mb_plots.append(
                _plotly_div(
                    plot_infill_chemical_space_trajectory(
                        seed_record=seed_b, pool_records=records, infill_result=mb_res, selected_ids=selected_ids
                    )
                )
            )
        if mb_all:
            mb_plots.append(_plotly_div(plot_pareto_front_tradeoff(mb_all[:35])))
        if mb_plots:
            p4_parts.append(f'<div class="two-col">{"".join(mb_plots)}</div>')
    if not has_p4_any:
        p4_parts.append(
            '<div class="note-box">No había corridas activas de Motor A o Motor B al exportar este paquete. '
            'Cuando ejecutes alguno de los mutadores en el Panel 4 y regeneres el reporte, aparecerán aquí sus tablas, alineamientos y frente de Pareto.</div>'
        )
    return _wrap_panel_page(
        "panel_4_mutadores.html", "Panel 4: Mutadores", clean_proj, now_str, "\n".join(p4_parts)
    )


def _build_html_p5_page(
    clean_proj: str,
    now_str: str,
    rel_3d: Dict[str, Any],
    al_candidates: Optional[Sequence[Any]],
    wetlab_summary_df: Optional[pd.DataFrame],
) -> str:
    p5_parts = ["<h1>🔬 Panel 5: Validación Estructural 3D Top-K y Ciclo Wet-Lab (Active Learning)</h1>"]
    if rel_3d:
        from src.structure_3d import HAS_PY3DMOL, build_3dmol_viewer_html, plot_structure_3d_plotly

        p5_parts.append("<h2>Resumen Comparativo de Geometría 3D</h2>")
        p5_parts.append(_df_to_styled_html(pd.DataFrame([rep.to_summary_dict() for rep in rel_3d.values()])))
        for _, rep in rel_3d.items():
            p5_parts.append(
                f"<h3>🧊 {html.escape(rep.peptide_name)} — {html.escape(rep.source_backend)} "
                f"(3D-HM={rep.hydrophobic_moment_3d:.3f} | Hélice 3D={rep.helix_content_3d_pct:.1f}% | "
                f"pLDDT={f'{rep.mean_plddt:.1f}' if rep.mean_plddt is not None else 'N/A'})</h3>"
            )
            p3d_div = _plotly_div(plot_structure_3d_plotly(rep, color_by="hydrophobicity"))
            if HAS_PY3DMOL:
                dmol_html = build_3dmol_viewer_html(rep, color_scheme="hydrophobicity", width=560, height=440)
                p5_parts.append(
                    '<div class="note-box">Nota: El visor py3Dmol carga 3Dmol-min.js desde CDN externo (requiere internet); '
                    "el visor Plotly 3D adjunto funciona 100% offline.</div>"
                    f'<div class="two-col"><div class="viewer3d-wrap">{dmol_html}</div>{p3d_div}</div>'
                )
            else:
                p5_parts.append(p3d_div)
    else:
        p5_parts.append('<div class="note-box">No se generaron modelos estructurales 3D para los péptidos de este reporte.</div>')

    if al_candidates:
        from src.active_learning import plot_active_learning_pareto

        p5_parts.append("<h2>Priorización de Lote de Síntesis (Active Learning MaxMin)</h2>")
        p5_parts.append(_plotly_div(plot_active_learning_pareto(al_candidates)))
        p5_parts.append(_df_to_styled_html(pd.DataFrame([c.to_dict() for c in al_candidates])))

    if wetlab_summary_df is not None and not wetlab_summary_df.empty:
        p5_parts.append("<h2>Resumen Experimental Wet-Lab Consolidado (GM-MIC, Tumoral, PBMCs y Hemólisis)</h2>")
        p5_parts.append(_df_to_styled_html(wetlab_summary_df))

    return _wrap_panel_page(
        "panel_5_3d_active_learning.html", "Panel 5: 3D y Active Learning", clean_proj, now_str, "\n".join(p5_parts)
    )


def build_offline_panel_html_pages(
    project_name: str,
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    pdf_filename: str,
    selected_ids: Optional[Sequence[str]] = None,
    topology_cache: Optional[Dict[str, Any]] = None,
    knn_hits: Optional[Sequence[NeighborHit]] = None,
    motor_a_state: Optional[Dict[str, Any]] = None,
    motor_b_state: Optional[Dict[str, Any]] = None,
    structure_reports: Optional[Dict[str, Any]] = None,
    al_candidates: Optional[Sequence[Any]] = None,
    wetlab_summary_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Construye una copia HTML interactiva 100% offline por cada panel de la plataforma."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    clean_proj = (project_name or "CAD_Peptides_Proyecto").strip()
    df_full = records_to_dataframe(records)
    sel_set = set(selected_ids or [])
    wheel_order = [r for r in records if r.id in sel_set] + [r for r in records if r.id not in sel_set]
    rec_ids = {r.id for r in records}
    rel_3d = {rid: rep for rid, rep in (structure_reports or {}).items() if rid in rec_ids}

    return {
        "paneles_html/plotly.min.js": get_plotlyjs(),
        "paneles_html/index.html": _build_html_index_page(
            clean_proj, now_str, pdf_filename, filter_cfg, records, df_full, len(rel_3d)
        ),
        "paneles_html/modulo_1_descriptores.html": _build_html_m1_page(
            clean_proj, now_str, records, wheel_order, df_full, selected_ids
        ),
        "paneles_html/modulo_2_funcional.html": _build_html_m2_page(
            clean_proj, now_str, records, df_full, filter_cfg, selected_ids
        ),
        "paneles_html/modulo_3_topologia_knn.html": _build_html_m3_page(
            clean_proj, now_str, topology_cache, knn_hits, selected_ids
        ),
        "paneles_html/panel_4_mutadores.html": _build_html_p4_page(
            clean_proj, now_str, records, motor_a_state, motor_b_state, selected_ids
        ),
        "paneles_html/panel_5_3d_active_learning.html": _build_html_p5_page(
            clean_proj, now_str, rel_3d, al_candidates, wetlab_summary_df
        ),
    }
