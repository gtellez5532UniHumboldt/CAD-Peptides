"""
Exportador de Reporte Global Científico: Informe PDF y Paquete Comprimido ZIP (src/report_exporter.py).

Fachada de compatibilidad sobre el paquete modular `src.reporting`.
"""

from __future__ import annotations

from src.reporting.bundle_builder import build_global_report_bundle
from src.reporting.charts_png import (
    _fig_to_png_bytes,
    _safe_filename,
    render_chemical_space_png,
    render_helical_wheels_grid_png,
    render_structure_3d_png,
    render_topology_2d_png,
    render_viability_quadrants_png,
)
from src.reporting.html_builder import (
    _df_to_styled_html,
    _plotly_div,
    _wrap_panel_page,
    build_offline_panel_html_pages,
)
from src.reporting.pdf_builder import (
    HAS_REPORTLAB,
    _build_styled_table,
    build_global_pdf_report,
)

__all__ = [
    "HAS_REPORTLAB",
    "_build_styled_table",
    "_df_to_styled_html",
    "_fig_to_png_bytes",
    "_plotly_div",
    "_safe_filename",
    "_wrap_panel_page",
    "build_global_pdf_report",
    "build_global_report_bundle",
    "build_offline_panel_html_pages",
    "render_chemical_space_png",
    "render_helical_wheels_grid_png",
    "render_structure_3d_png",
    "render_topology_2d_png",
    "render_viability_quadrants_png",
]
