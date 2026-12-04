"""Paquete modular de exportación científica (PNG, PDF, HTML offline y ZIP)."""

from __future__ import annotations

from src.reporting.bundle_builder import build_global_report_bundle
from src.reporting.charts_png import (
    render_chemical_space_png,
    render_helical_wheels_grid_png,
    render_structure_3d_png,
    render_topology_2d_png,
    render_viability_quadrants_png,
)
from src.reporting.html_builder import build_offline_panel_html_pages
from src.reporting.pdf_builder import HAS_REPORTLAB, build_global_pdf_report

__all__ = [
    "HAS_REPORTLAB",
    "build_global_pdf_report",
    "build_global_report_bundle",
    "build_offline_panel_html_pages",
    "render_chemical_space_png",
    "render_helical_wheels_grid_png",
    "render_structure_3d_png",
    "render_topology_2d_png",
    "render_viability_quadrants_png",
]
