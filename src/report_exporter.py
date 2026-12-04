"""
Exportador de Reporte Global Científico: Informe PDF y Paquete Comprimido ZIP (src/report_exporter.py).

Módulo puro Python, desacoplado de Streamlit, que compila en un único paquete reproducible
todos los análisis realizados para un conjunto de péptidos:
  - Informe ejecutivo multi-sección en PDF (`reportlab` + figuras 240 DPI en `matplotlib`).
  - Paquete comprimido `.zip` con:
      1. El informe PDF completo.
      2. Tablas CSV (M1 descriptores/desarrollabilidad, M2 funcional/conformal, M3 k-NN,
         Panel 5 métricas 3D, Active Learning y resumen experimental Wet-Lab).
      3. Gráficas de alta resolución en PNG (las mismas embebidas en el PDF).
      4. Gráficas interactivas independientes en Plotly HTML (`.html`).
      5. Modelos estructurales 3D en formato `.pdb` y resumen JSON.
      6. Instantánea reproducible de sesión v2.0 (`sesion_reproducible.json`).
"""

from __future__ import annotations

import html
import io
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from src.descriptors_mod1 import (
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    records_to_dataframe,
)
from src.functional_mod2 import (
    TARGETING_PROFILES,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
)
from src.models import FilterConfig, NeighborHit, PeptideRecord
from src.session_manager import sanitize_session_name, serialize_session_state

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image as RLImage,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def _safe_filename(name: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:48] or fallback


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 240) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ============================================================================
# 1. RENDERIZADORES MATPLOTLIB DE ALTA RESOLUCIÓN PARA PDF Y PNG
# ============================================================================


def render_chemical_space_png(
    records: Sequence[PeptideRecord],
    selected_ids: Optional[Sequence[str]] = None,
) -> bytes:
    """Gráfica 2D: Carga Neta (pH 7.4) vs. Momento Hidrofóbico (μH), tamaño por HR."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sel_set = set(selected_ids or [])

    for r in records:
        x = r.descriptors.net_charge_ph7_4
        y = r.helical.mu_h
        is_v = r.functional.passes_exclusion_filters
        is_sel = r.id in sel_set
        col = "#059669" if is_v else "#DC2626"
        sz = 180 if is_sel else 95
        marker = "*" if is_sel else "o"
        edge = "#0EA5E9" if is_sel else "#0F172A"
        ax.scatter(x, y, s=sz, c=col, marker=marker, edgecolors=edge, linewidths=1.3, alpha=0.9, zorder=4 if is_sel else 3)
        ax.annotate(
            r.name[:16],
            (x, y),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            color="#0F172A",
            fontweight="bold" if is_sel else "normal",
        )

    ax.axhline(0.45, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(4.0, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title("Espacio Químico 2D (M1): Carga Neta (pH 7.4) vs. Momento Hidrofóbico (μH)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Carga Neta a pH 7.4", fontsize=9)
    ax.set_ylabel("Momento Hidrofóbico de Eisenberg (μH)", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Leyenda manual compacta
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Viable (Pasa M2)", markerfacecolor="#059669", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Excluido (M2)", markerfacecolor="#DC2626", markersize=8),
        Line2D([0], [0], marker="*", color="w", label="Resaltado", markerfacecolor="#0EA5E9", markersize=11),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)
    return _fig_to_png_bytes(fig)


def render_viability_quadrants_png(
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    selected_ids: Optional[Sequence[str]] = None,
) -> bytes:
    """Gráfica de Cuadrantes de Viabilidad Terapéutica (HC50 vs. Score ACP)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sel_set = set(selected_ids or [])

    xs = [r.functional.acp_score for r in records]
    ys = [r.functional.hc50_um for r in records]
    x_max = max(3.1, (max(xs) + 0.15) if xs else 3.1)
    y_max = max(260.0, (max(ys) * 1.15) if ys else 260.0)

    # Zona terapéutica óptima
    ax.axvspan(filter_cfg.min_acp_score, x_max, ymin=min(1.0, filter_cfg.min_hc50_um / y_max), ymax=1.0, color="#10B981", alpha=0.13)
    ax.axvline(filter_cfg.min_acp_score, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Corte ACP > {filter_cfg.min_acp_score:.2f}")
    ax.axhline(filter_cfg.min_hc50_um, color="#DC2626", linestyle=":", linewidth=1.2, label=f"Corte HC50 > {filter_cfg.min_hc50_um:.0f} µM")

    for r in records:
        is_v = r.functional.passes_exclusion_filters
        is_sel = r.id in sel_set
        col = "#059669" if is_v else "#EF4444"
        marker = "*" if is_sel else "o"
        sz = 185 if is_sel else 95
        ax.scatter(
            r.functional.acp_score,
            r.functional.hc50_um,
            s=sz,
            c=col,
            marker=marker,
            edgecolors="#0EA5E9" if is_sel else "#0F172A",
            linewidths=1.2,
            zorder=4 if is_sel else 3,
        )
        ax.annotate(
            r.name[:16],
            (r.functional.acp_score, r.functional.hc50_um),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold" if is_sel else "normal",
        )

    ax.set_xlim(min(1.2, (min(xs) - 0.15) if xs else 1.2), x_max)
    ax.set_ylim(0.0, y_max)
    ax.set_title("Cuadrantes de Viabilidad Terapéutica (M2): HC50 (µM) vs. Score ACP", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Score Integral Anticancerígeno (ACP, escala 0–3)", fontsize=9)
    ax.set_ylabel("HC50 Predicha (µM)", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8)
    return _fig_to_png_bytes(fig)


def render_helical_wheels_grid_png(records: Sequence[PeptideRecord], max_wheels: int = 4) -> Optional[bytes]:
    """Dibuja una cuadrícula limpia (hasta 2×2) de ruedas helicoidales alfa (100°/residuo)."""
    valid = [r for r in records if r.helical.wheel_points][:max_wheels]
    if not valid:
        return None

    n = len(valid)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.4 * nrows))
    if not isinstance(axes, np.ndarray):
        axes_list = [axes]
    else:
        axes_list = list(axes.ravel())

    cat_colors = {
        "basic": "#2563EB",
        "acidic": "#DC2626",
        "polar_neutral": "#10B981",
        "hydrophobic": "#64748B",
    }

    for idx, ax in enumerate(axes_list):
        if idx >= n:
            ax.axis("off")
            continue
        rec = valid[idx]
        pts = rec.helical.wheel_points
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]

        # Circunferencia base
        th = np.linspace(0, 2 * math.pi, 180)
        ax.plot(np.cos(th), np.sin(th), color="#CBD5E1", linewidth=1.0, zorder=1)
        ax.plot(xs, ys, color="#94A3B8", linewidth=0.8, alpha=0.75, zorder=2)

        for p in pts:
            col = cat_colors.get(p.category, "#64748B")
            edge = "#F59E0B" if p.is_locked else "#0F172A"
            lw = 2.0 if p.is_locked else 0.9
            ax.scatter(p.x, p.y, s=260, c=col, edgecolors=edge, linewidths=lw, zorder=4)
            lbl_tok = p.token if len(p.token) <= 4 else p.canonical_aa
            ax.text(
                p.x,
                p.y,
                f"{lbl_tok}{p.index}",
                ha="center",
                va="center",
                fontsize=6.2,
                color="white",
                fontweight="bold",
                zorder=5,
            )

        # Flecha del momento hidrofóbico
        mu_x, mu_y = rec.helical.mu_x, rec.helical.mu_y
        mu_norm = math.hypot(mu_x, mu_y)
        if mu_norm > 1e-4:
            scale = min(0.88, max(0.35, rec.helical.mu_h))
            ax.annotate(
                "",
                xy=(scale * mu_x / mu_norm, scale * mu_y / mu_norm),
                xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", color="#EA580C", lw=2.3),
                zorder=6,
            )

        ax.set_xlim(-1.42, 1.42)
        ax.set_ylim(-1.42, 1.42)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"{rec.name[:22]} ({rec.descriptors.length} aa)\n"
            f"μH={rec.helical.mu_h:.2f} | Q={rec.descriptors.net_charge_ph7_4:+.1f} | HR={rec.descriptors.hydrophobic_ratio:.2f}",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def render_topology_2d_png(
    proj_df: pd.DataFrame,
    method_label: str = "UMAP / KDE",
    hull_xy: Optional[np.ndarray] = None,
    selected_ids: Optional[Sequence[str]] = None,
) -> Optional[bytes]:
    """Renderiza el mapa 2D de la bóveda DB frente al pool activo para el PDF."""
    if proj_df is None or proj_df.empty or "proj_x" not in proj_df.columns:
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    db_sub = proj_df[~proj_df["is_pool"]]
    pool_sub = proj_df[proj_df["is_pool"]]
    cat_cols = {
        "Dual AMP+ACP": "#10B981",
        "ACP": "#8B5CF6",
        "AMP": "#3B82F6",
        "Hemolytic/Toxic": "#EF4444",
    }

    if hull_xy is not None and len(hull_xy) >= 3:
        ax.plot(hull_xy[:, 0], hull_xy[:, 1], linestyle="--", color="#0284C7", linewidth=1.4, label="Frontera AD (Convex Hull)")

    for cat, col in cat_cols.items():
        sub = db_sub[db_sub["activity_category"] == cat]
        if not sub.empty:
            ax.scatter(sub["proj_x"], sub["proj_y"], s=36, c=col, alpha=0.68, label=f"DB: {cat} ({len(sub)})", edgecolors="#0F172A", linewidths=0.4)

    sel_set = set(selected_ids or [])
    if not pool_sub.empty:
        for _, row in pool_sub.iterrows():
            is_sel = str(row["id"]) in sel_set
            ax.scatter(
                row["proj_x"],
                row["proj_y"],
                s=195 if is_sel else 120,
                c="#0EA5E9" if is_sel else "#F59E0B",
                marker="*",
                edgecolors="#0F172A",
                linewidths=0.9,
                zorder=5,
            )
            ax.annotate(
                str(row["name"])[:16],
                (row["proj_x"], row["proj_y"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
            )

    ax.set_title(f"Topología del Espacio Químico (M3) — {method_label}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Dimensión Topológica 1", fontsize=8.5)
    ax.set_ylabel("Dimensión Topológica 2", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=7.5, ncol=2)
    return _fig_to_png_bytes(fig)


def render_structure_3d_png(report: Any) -> Optional[bytes]:
    """Renderiza una vista 3D estática de alta calidad (esqueleto Cα + cadenas laterales + vector 3D-HM)."""
    details = getattr(report, "residue_details", None) or []
    if not details:
        return None

    fig = plt.figure(figsize=(6.4, 4.4))
    ax = fig.add_subplot(111, projection="3d")

    xs = np.array([d["x"] for d in details], dtype=float)
    ys = np.array([d["y"] for d in details], dtype=float)
    zs = np.array([d["z"] for d in details], dtype=float)
    cxs = np.array([d["cx"] for d in details], dtype=float)
    cys = np.array([d["cy"] for d in details], dtype=float)
    czs = np.array([d["cz"] for d in details], dtype=float)
    hyd = np.array([d["hydrophobicity"] for d in details], dtype=float)

    ax.plot(xs, ys, zs, color="#64748B", linewidth=2.2, label="Esqueleto Cα")
    sc = ax.scatter(cxs, cys, czs, c=hyd, cmap="RdYlBu_r", s=58, edgecolors="#0F172A", linewidths=0.6)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
    cbar.set_label("Hidrofobicidad (Eisenberg)", fontsize=8)

    # Vector 3D-HM
    hm3d = float(getattr(report, "hydrophobic_moment_3d", 0.0))
    mu_v = np.array(getattr(report, "mu_3d_vector", (0.0, 0.0, 0.0)), dtype=float)
    norm_v = float(np.linalg.norm(mu_v))
    if hm3d > 0.02 and norm_v > 1e-6:
        ctr = np.array([xs.mean(), ys.mean(), zs.mean()], dtype=float)
        vec_len = 5.0 + 5.0 * min(1.0, hm3d)
        d_v = (mu_v / norm_v) * vec_len
        ax.quiver(
            ctr[0], ctr[1], ctr[2], d_v[0], d_v[1], d_v[2],
            color="#EA580C", linewidth=2.4, arrow_length_ratio=0.22,
            label=f"Vector 3D-HM ({hm3d:.3f})",
        )

    plddt_str = f"pLDDT={report.mean_plddt:.1f}" if getattr(report, "mean_plddt", None) is not None else "pLDDT=N/A"
    ax.set_title(
        f"Modelo 3D: {report.peptide_name} [{report.source_backend}]\n"
        f"{plddt_str} | 3D-HM={hm3d:.3f} | Hélice 3D={report.helix_content_3d_pct:.1f}% | Rg={report.radius_of_gyration_a:.1f} Å",
        fontsize=8.8,
        fontweight="bold",
    )
    ax.set_xlabel("X (Å)", fontsize=8)
    ax.set_ylabel("Y (Å)", fontsize=8)
    ax.set_zlabel("Z (Å)", fontsize=8)
    ax.legend(loc="upper left", fontsize=7.5)
    return _fig_to_png_bytes(fig)


# ============================================================================
# 2. GENERADOR DE INFORME EJECUTIVO PDF (REPORTLAB)
# ============================================================================


def _build_styled_table(
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    font_size: float = 7.2,
) -> "Table":
    data = [headers] + rows
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 1), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def build_global_pdf_report(
    project_name: str,
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    selected_ids: Optional[Sequence[str]] = None,
    png_assets: Optional[Dict[str, bytes]] = None,
    structure_reports: Optional[Dict[str, Any]] = None,
    knn_hits: Optional[Sequence[NeighborHit]] = None,
    al_candidates: Optional[Sequence[Any]] = None,
    wetlab_summary_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """
    Compila el informe PDF global multi-sección en formato horizontal (A4 Landscape)
    con portada, tablas M1/M2/3D/k-NN/Wet-Lab y gráficas científicas embebidas.
    """
    if not HAS_REPORTLAB:
        raise RuntimeError("reportlab no está instalado en el entorno Python activo.")

    buf = io.BytesIO()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    clean_proj = (project_name or "CAD_Peptides_Proyecto").strip()

    def _on_page(canvas_obj: Any, doc_obj: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 7.5)
        canvas_obj.setFillColor(colors.HexColor("#64748B"))
        canvas_obj.drawString(1.4 * cm, 0.8 * cm, f"CAD-Peptides | Proyecto: {clean_proj} | Generado: {now_str}")
        canvas_obj.drawRightString(landscape(A4)[0] - 1.4 * cm, 0.8 * cm, f"Página {doc_obj.page}")
        canvas_obj.restoreState()

    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=1.3 * cm,
        rightMargin=1.3 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.4 * cm,
        title=f"CAD-Peptides — {clean_proj}",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("PDTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=6)
    st_h2 = ParagraphStyle("PDH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=5)
    st_body = ParagraphStyle("PDBody", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1E293B"))
    st_small = ParagraphStyle("PDSmall", parent=styles["Normal"], fontSize=7.5, leading=10, textColor=colors.HexColor("#475569"))

    assets = png_assets or {}
    story: List[Any] = []

    # ---- PORTADA / RESUMEN EJECUTIVO ----
    story.append(Paragraph(f"Reporte Global de Análisis Peptídico — {clean_proj}", st_title))
    t_label = TARGETING_PROFILES.get(filter_cfg.targeting_mode, {}).get("label", filter_cfg.targeting_mode)
    # Quitar emojis que Helvetica estándar de ReportLab no renderiza
    t_label_ascii = re.sub(r"[^\x20-\x7EÁÉÍÓÚáéíóúÑñµαβγ±≥≤°·—–]+", "", t_label).strip()
    n_tot = len(records)
    n_viab = sum(1 for r in records if r.functional.passes_exclusion_filters)
    gens = sorted({f"Gen_{r.generation}" for r in records})
    n_plm = sum(1 for r in records if r.functional.plm_model_id)
    rel_3d = {
        r.id: structure_reports[r.id]
        for r in records
        if structure_reports and r.id in structure_reports
    }

    story.append(
        Paragraph(
            f"<b>Fecha de generación:</b> {now_str} &nbsp;|&nbsp; "
            f"<b>Objetivo terapéutico:</b> {t_label_ascii} ({filter_cfg.targeting_mode})<br/>"
            f"<b>Péptidos incluidos:</b> {n_tot} &nbsp;|&nbsp; "
            f"<b>Viables (Módulo 2):</b> {n_viab}/{n_tot} &nbsp;|&nbsp; "
            f"<b>Generaciones:</b> {', '.join(gens) if gens else 'Ninguna'} &nbsp;|&nbsp; "
            f"<b>Con evaluación PLM+Conformal:</b> {n_plm}/{n_tot} &nbsp;|&nbsp; "
            f"<b>Modelos 3D:</b> {len(rel_3d)}<br/>"
            f"<b>Criterios de viabilidad M2:</b> ACP &gt; {filter_cfg.min_acp_score:.2f}, "
            f"AMP &gt; {filter_cfg.min_amp_prob:.2f}, Tox+Hemo &lt; {filter_cfg.max_tox_hemo_sum:.2f}, "
            f"HC50 &gt; {filter_cfg.min_hc50_um:.1f} µM.",
            st_body,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    # ---- SECCIÓN 1: TABLA MAESTRA MÓDULO 1 + DESARROLLABILIDAD ----
    story.append(Paragraph("1. Descriptores Fisicoquímicos, Hélice Alfa y Desarrollabilidad Preclínica (Módulo 1)", st_h2))
    m1_headers = [
        "Péptido", "Gen", "Len", "MW (Da)", "Q(7.4)", "Q(6.4)", "pI",
        "μH", "HR", "AI", "Boman", "t1/2 (m)", "Prot. Sitios", "AGGR", "SPPS",
    ]
    m1_rows: List[List[str]] = []
    for r in records:
        hl = r.functional.half_life_min if r.functional.half_life_min > 0 else r.descriptors.half_life_min
        m1_rows.append(
            [
                r.name[:22],
                f"G{r.generation}",
                str(r.descriptors.length),
                f"{r.descriptors.mw:.1f}",
                f"{r.descriptors.net_charge_ph7_4:+.2f}",
                f"{r.descriptors.net_charge_ph6_4:+.2f}",
                f"{r.descriptors.pi:.2f}",
                f"{r.helical.mu_h:.2f}",
                f"{r.descriptors.hydrophobic_ratio:.2f}",
                f"{r.descriptors.aliphatic_index:.1f}",
                f"{r.descriptors.boman_index:.2f}",
                f"{hl:.1f}",
                str(r.developability.total_unprotected_cleavage_sites),
                f"{r.developability.max_aggregation_window:.2f}",
                f"{r.developability.spps_difficulty_score:.0f}",
            ]
        )
    story.append(_build_styled_table(m1_headers, m1_rows, font_size=7.0))
    story.append(Spacer(1, 0.3 * cm))

    # Secuencias de referencia
    seq_lines = "<br/>".join(
        f"<b>{r.name}</b> [Gen_{r.generation}]: <font name='Courier' size='7'>{r.raw_sequence or r.canonical_sequence}</font>"
        for r in records[:30]
    )
    story.append(Paragraph(f"<b>Secuencias analizadas (hasta 30 mostradas; ver CSV completo en el ZIP):</b><br/>{seq_lines}", st_small))
    story.append(Spacer(1, 0.3 * cm))

    # ---- SECCIÓN 2: TABLA FUNCIONAL, CONFORMAL 90% Y AD (MÓDULO 2) ----
    story.append(Paragraph("2. Predicción Funcional Multimodelo, Intervalos Conformales 90% y Dominio de Aplicabilidad (Módulo 2)", st_h2))
    m2_headers = [
        "Péptido", "ACP (CI 90%)", "AMP (CI 90%)", "Tox+Hemo", "HC50 µM (CI 90%)",
        "SI", "D Std", "D Cons.", "Estado AD", "Viabilidad",
    ]
    m2_rows: List[List[str]] = []
    for r in records:
        f = r.functional
        acp_txt = f"{f.acp_score:.2f} [{f.acp_ci_low:.2f}-{f.acp_ci_high:.2f}]" if f.plm_model_id else f"{f.acp_score:.2f}"
        amp_txt = f"{f.amp_ensemble_prob:.2f} [{f.amp_ci_low:.2f}-{f.amp_ci_high:.2f}]" if f.plm_model_id else f"{f.amp_ensemble_prob:.2f}"
        hc_txt = f"{f.hc50_um:.1f} [{f.hc50_ci_low:.0f}-{f.hc50_ci_high:.0f}]" if f.plm_model_id else f"{f.hc50_um:.1f}"
        m2_rows.append(
            [
                r.name[:22],
                acp_txt,
                amp_txt,
                f"{f.tox_hemo_sum:.2f}",
                hc_txt,
                f"{f.selectivity_index:.1f}",
                f"{f.desirability_score:.3f}",
                f"{f.conservative_desirability:.3f}" if f.plm_model_id else "-",
                f.ad_status or "No eval.",
                "VIABLE" if f.passes_exclusion_filters else "EXCLUIDO",
            ]
        )
    story.append(_build_styled_table(m2_headers, m2_rows, font_size=7.0))

    # ---- SECCIÓN 3: GRÁFICAS BIOFÍSICAS Y FUNCIONALES ----
    if "m1_chemical_space_2d.png" in assets or "m2_viability_quadrants.png" in assets:
        story.append(PageBreak())
        story.append(Paragraph("3. Visualizaciones del Espacio Químico y Viabilidad Terapéutica", st_h2))
        img_row: List[Any] = []
        for key in ("m1_chemical_space_2d.png", "m2_viability_quadrants.png"):
            if key in assets:
                img_row.append(RLImage(io.BytesIO(assets[key]), width=13.0 * cm, height=7.8 * cm))
        if img_row:
            grid_tbl = Table([img_row])
            grid_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(grid_tbl)
            story.append(Spacer(1, 0.35 * cm))

    # Ruedas helicoidales
    if "m1_helical_wheels_grid.png" in assets:
        story.append(Paragraph("4. Proyecciones de Rueda Helicoidal Alfa (100°/residuo)", st_h2))
        story.append(RLImage(io.BytesIO(assets["m1_helical_wheels_grid.png"]), width=16.5 * cm, height=12.5 * cm))

    # ---- SECCIÓN 5: TOPOLOGÍA MÓDULO 3 Y VECINOS k-NN ----
    if "m3_topology_2d.png" in assets or knn_hits:
        story.append(PageBreak())
        story.append(Paragraph("5. Topología del Espacio Químico y Vecindario en Base de Datos (Módulo 3)", st_h2))
        if "m3_topology_2d.png" in assets:
            story.append(RLImage(io.BytesIO(assets["m3_topology_2d.png"]), width=16.5 * cm, height=10.0 * cm))
            story.append(Spacer(1, 0.3 * cm))
        if knn_hits:
            knn_headers = ["Consulta", "Vecino DB", "Fuente", "Categoría", "Dist. M1", "Identidad %", "Levenshtein", "MIC µM", "IC50 µM", "HC50 µM"]
            knn_rows = [
                [
                    h.query_name[:18],
                    h.neighbor_name[:20],
                    h.source_db[:12],
                    h.activity_category[:14],
                    f"{h.descriptor_distance:.2f}",
                    f"{h.sequence_identity_pct:.1f}%",
                    str(h.levenshtein_distance),
                    f"{h.reported_mic_um:.1f}" if h.reported_mic_um is not None else "-",
                    f"{h.reported_ic50_um:.1f}" if h.reported_ic50_um is not None else "-",
                    f"{h.reported_hc50_um:.1f}" if h.reported_hc50_um is not None else "-",
                ]
                for h in list(knn_hits)[:15]
            ]
            story.append(_build_styled_table(knn_headers, knn_rows, font_size=7.0))

    # ---- SECCIÓN 6: VALIDACIÓN ESTRUCTURAL 3D TOP-K ----
    if rel_3d:
        story.append(PageBreak())
        story.append(Paragraph("6. Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (Panel 5)", st_h2))
        h3d = ["Péptido", "Motor 3D", "Res.", "pLDDT", "3D-HM", "Hélice 3D %", "Rg (Å)", "d_EE (Å)", "Anfip. 3D", "Notas"]
        r3d: List[List[str]] = []
        for rep in rel_3d.values():
            r3d.append(
                [
                    rep.peptide_name[:20],
                    rep.source_backend[:26],
                    str(rep.n_residues),
                    f"{rep.mean_plddt:.1f}" if rep.mean_plddt is not None else "N/A",
                    f"{rep.hydrophobic_moment_3d:.3f}",
                    f"{rep.helix_content_3d_pct:.1f}%",
                    f"{rep.radius_of_gyration_a:.2f}",
                    f"{rep.end_to_end_distance_a:.2f}",
                    f"{rep.amphipathic_3d_ratio:.2f}",
                    ("; ".join(rep.warnings)[:42]) if rep.warnings else "OK",
                ]
            )
        story.append(_build_styled_table(h3d, r3d, font_size=6.8))
        story.append(Spacer(1, 0.35 * cm))

        # Embeber hasta 4 imágenes 3D en filas de 2
        img_3d_keys = [k for k in assets if k.startswith("p5_3d_")]
        for i in range(0, min(len(img_3d_keys), 4), 2):
            pair = [
                RLImage(io.BytesIO(assets[k]), width=12.8 * cm, height=8.8 * cm)
                for k in img_3d_keys[i : i + 2]
            ]
            t_pair = Table([pair])
            t_pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(t_pair)
            story.append(Spacer(1, 0.25 * cm))

    # ---- SECCIÓN 7: ACTIVE LEARNING Y RESUMEN WET-LAB ----
    has_al = bool(al_candidates)
    has_wl = wetlab_summary_df is not None and not wetlab_summary_df.empty
    if has_al or has_wl:
        story.append(PageBreak())
        story.append(Paragraph("7. Active Learning Multiobjetivo y Evidencia Experimental Wet-Lab (DBTL)", st_h2))
        if has_al:
            al_headers = ["Rank", "Lote", "Péptido", "Gen", "Adquisición", "Explotación", "Incertidumbre", "Diversidad", "Estado AD"]
            al_rows = [
                [
                    str(c.batch_rank or "-"),
                    "SI" if c.selected_for_batch else "No",
                    c.name[:20],
                    f"G{c.generation}",
                    f"{c.acquisition_score:.3f}",
                    f"{c.exploit_score:.3f}",
                    f"{c.uncertainty_score:.3f}",
                    f"{c.diversity_gain:.2f}",
                    c.ad_status,
                ]
                for c in list(al_candidates)[:15]
            ]
            story.append(_build_styled_table(al_headers, al_rows, font_size=7.0))
            story.append(Spacer(1, 0.35 * cm))
        if has_wl and wetlab_summary_df is not None:
            story.append(Paragraph("Resumen Consolidado de Ensayos Wet-Lab (GM-MIC, Tumoral, PBMCs y Hemólisis):", st_body))
            wl_cols = [c for c in ["Péptido", "Nº Ensayos", "GM-MIC (µM)", "GM-IC50 Tumor (µM)", "CC50 Sanas/PBMCs (µM)", "HC50 Hemólisis (µM)", "Techo Seguridad (µM)", "SI Experimental"] if c in wetlab_summary_df.columns]
            wl_rows = [
                [("-" if pd.isna(row[c]) else str(row[c])) for c in wl_cols]
                for _, row in wetlab_summary_df.head(20).iterrows()
            ]
            story.append(_build_styled_table(wl_cols, wl_rows, font_size=7.0))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()


# ============================================================================
# 3. GENERADOR DE COPIAS HTML OFFLINE POR PANEL (CON PLOTLY.MIN.JS LOCAL)
# ============================================================================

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
    """
    Construye una copia HTML interactiva 100% offline por cada panel de la plataforma
    respaldada por un único `paneles_html/plotly.min.js` local empaquetado en el ZIP.
    """
    pages: Dict[str, str] = {}
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    clean_proj = (project_name or "CAD_Peptides_Proyecto").strip()

    # Incluir plotly.min.js local una única vez (compartido por todas las páginas HTML)
    pages["paneles_html/plotly.min.js"] = get_plotlyjs()

    df_full = records_to_dataframe(records)
    sel_set = set(selected_ids or [])
    wheel_order = [r for r in records if r.id in sel_set] + [r for r in records if r.id not in sel_set]
    rec_ids = {r.id for r in records}
    rel_3d = {rid: rep for rid, rep in (structure_reports or {}).items() if rid in rec_ids}

    n_tot = len(records)
    n_viab = sum(1 for r in records if r.functional.passes_exclusion_filters)
    n_plm = sum(1 for r in records if r.functional.plm_model_id)
    gens = sorted({f"Gen_{r.generation}" for r in records})

    # ---- 0. INDEX / PORTADA ----
    idx_cols = [c for c in ["name", "generation", "length", "mw", "net_charge_ph7_4", "mu_h", "acp_score", "hc50_um", "ad_status", "viability_status", "raw_sequence"] if c in df_full.columns]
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
      <div class="kpi"><div class="lbl">Modelos 3D (.pdb)</div><div class="val">{len(rel_3d)}</div></div>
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
    pages["paneles_html/index.html"] = _wrap_panel_page(
        "index.html", "Resumen del Proyecto", clean_proj, now_str, idx_body, include_plotly_script=False
    )

    # ---- 1. MÓDULO 1: DESCRIPTORES ----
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
    wheel_divs = [
        _plotly_div(plot_helical_wheel(rec))
        for rec in wheel_order[:6]
        if rec.helical.wheel_points
    ]
    if wheel_divs:
        m1_parts.append("<h2>Ruedas Helicoidales Alfa Interactivas (Top / Seleccionadas)</h2>")
        m1_parts.append(f'<div class="two-col">{"".join(wheel_divs)}</div>')
    if len(records) >= 3:
        try:
            m1_parts.append("<h2>Clustering Jerárquico Aglomerativo</h2>")
            m1_parts.append(_plotly_div(plot_hierarchical_clustering(records)))
        except Exception:
            pass
    pages["paneles_html/modulo_1_descriptores.html"] = _wrap_panel_page(
        "modulo_1_descriptores.html", "Módulo 1: Descriptores", clean_proj, now_str, "\n".join(m1_parts)
    )

    # ---- 2. MÓDULO 2: FUNCIONAL ----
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
    pages["paneles_html/modulo_2_funcional.html"] = _wrap_panel_page(
        "modulo_2_funcional.html", "Módulo 2: Funcional", clean_proj, now_str, "\n".join(m2_parts)
    )

    # ---- 3. MÓDULO 3: TOPOLOGÍA Y k-NN ----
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

    pages["paneles_html/modulo_3_topologia_knn.html"] = _wrap_panel_page(
        "modulo_3_topologia_knn.html", "Módulo 3: Topología y k-NN", clean_proj, now_str, "\n".join(m3_parts)
    )

    # ---- 4. PANEL 4: MUTADORES ----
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
    pages["paneles_html/panel_4_mutadores.html"] = _wrap_panel_page(
        "panel_4_mutadores.html", "Panel 4: Mutadores", clean_proj, now_str, "\n".join(p4_parts)
    )

    # ---- 5. PANEL 5: VALIDACIÓN 3D + ACTIVE LEARNING + WET-LAB ----
    p5_parts = ["<h1>🔬 Panel 5: Validación Estructural 3D Top-K y Ciclo Wet-Lab (Active Learning)</h1>"]
    if rel_3d:
        from src.structure_3d import HAS_PY3DMOL, build_3dmol_viewer_html, plot_structure_3d_plotly

        p5_parts.append("<h2>Resumen Comparativo de Geometría 3D</h2>")
        p5_parts.append(_df_to_styled_html(pd.DataFrame([rep.to_summary_dict() for rep in rel_3d.values()])))
        for rid, rep in rel_3d.items():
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

    pages["paneles_html/panel_5_3d_active_learning.html"] = _wrap_panel_page(
        "panel_5_3d_active_learning.html", "Panel 5: 3D y Active Learning", clean_proj, now_str, "\n".join(p5_parts)
    )

    return pages


# ============================================================================
# 4. EMPAQUETADOR GLOBAL ZIP + PDF
# ============================================================================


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
    """
    Construye simultáneamente:
      1. `pdf_bytes`: Informe ejecutivo completo en PDF.
      2. `zip_bytes`: Archivo comprimido `.zip` con PDF, copias HTML interactivas offline
         de cada panel (`paneles_html/` con `plotly.min.js` local), tablas CSV, gráficos PNG 240 DPI,
         gráficos interactivos Plotly HTML, modelos `.pdb` 3D y snapshot JSON de sesión.
      3. `manifest`: Diccionario resumen con inventario y conteos de artefactos generados.
    """
    if not records:
        raise ValueError("No hay péptidos seleccionados para generar el reporte global.")

    safe_proj = sanitize_session_name(project_name or "CAD_Peptides_Proyecto")
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rec_ids = {r.id for r in records}
    rel_3d = {
        rid: rep
        for rid, rep in (structure_reports or {}).items()
        if rid in rec_ids
    }

    # 1. Renderizar gráficos PNG (compartidos por el PDF y el ZIP)
    png_assets: Dict[str, bytes] = {}
    png_assets["m1_chemical_space_2d.png"] = render_chemical_space_png(records, selected_ids=selected_ids)
    png_assets["m2_viability_quadrants.png"] = render_viability_quadrants_png(records, filter_cfg, selected_ids=selected_ids)

    # Priorizar seleccionadas para la cuadrícula de ruedas helicoidales
    sel_set = set(selected_ids or [])
    wheel_order = [r for r in records if r.id in sel_set] + [r for r in records if r.id not in sel_set]
    wheels_png = render_helical_wheels_grid_png(wheel_order, max_wheels=4)
    if wheels_png:
        png_assets["m1_helical_wheels_grid.png"] = wheels_png

    if topology_cache:
        kde_r = topology_cache.get("kde_res") or {}
        t_df = kde_r.get("proj_df") if isinstance(kde_r, dict) and isinstance(kde_r.get("proj_df"), pd.DataFrame) and not kde_r["proj_df"].empty else topology_cache.get("proj_df")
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

    # 2. Construir el PDF global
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

    # 3. Empaquetar el ZIP completo
    zip_buf = io.BytesIO()
    files_list: List[str] = []

    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add(arcname: str, payload: bytes | str) -> None:
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            zf.writestr(arcname, data)
            files_list.append(arcname)

        pdf_name = f"informe_global_{safe_proj}_{ts_str}.pdf"
        _add(pdf_name, pdf_bytes)

        # Copias HTML interactivas 100% offline por panel (con plotly.min.js local)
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

        # Tablas CSV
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
            df_knn = pd.DataFrame([vars(h) for h in knn_hits])
            _add("tablas/m3_vecinos_knn.csv", df_knn.to_csv(index=False))

        if rel_3d:
            df_3d = pd.DataFrame([rep.to_summary_dict() for rep in rel_3d.values()])
            _add("tablas/p5_metricas_3d.csv", df_3d.to_csv(index=False))

        if al_candidates:
            df_al = pd.DataFrame([c.to_dict() for c in al_candidates])
            _add("tablas/p5_active_learning.csv", df_al.to_csv(index=False))

        if wetlab_summary_df is not None and not wetlab_summary_df.empty:
            _add("tablas/wetlab_consolidado.csv", wetlab_summary_df.to_csv(index=False))

        # Gráficos PNG 240 DPI
        for fname, png_b in png_assets.items():
            _add(f"graficos_png/{fname}", png_b)

        # Gráficos interactivos Plotly HTML (reutilizan plotly.min.js local offline si existe)
        plotly_ref: Any = "../paneles_html/plotly.min.js" if include_panel_html else "cdn"
        if include_interactive_html:
            try:
                fig_m1 = plot_chemical_space_2d(records, selected_ids=selected_ids)
                _add("graficos_interactivos_html/m1_espacio_quimico_2d.html", fig_m1.to_html(include_plotlyjs=plotly_ref))
            except Exception:
                pass
            try:
                fig_m2 = plot_viability_quadrants(records, filter_cfg=filter_cfg, selected_ids=selected_ids)
                _add("graficos_interactivos_html/m2_cuadrantes_viabilidad.html", fig_m2.to_html(include_plotlyjs=plotly_ref))
            except Exception:
                pass
            try:
                fig_rad = plot_multiobjective_radar(records[:8])
                _add("graficos_interactivos_html/m2_radar_multiobjetivo.html", fig_rad.to_html(include_plotlyjs=plotly_ref))
            except Exception:
                pass
            for rec in wheel_order[:6]:
                if rec.helical.wheel_points:
                    try:
                        fw = plot_helical_wheel(rec)
                        _add(
                            f"graficos_interactivos_html/m1_rueda_{_safe_filename(rec.name, rec.id)}.html",
                            fw.to_html(include_plotlyjs=plotly_ref),
                        )
                    except Exception:
                        pass
            if topology_cache and topology_cache.get("kde_res"):
                try:
                    from src.database_mod3 import plot_kde_chemical_space_hotspots

                    fkde = plot_kde_chemical_space_hotspots(topology_cache["kde_res"], selected_ids=selected_ids)
                    _add("graficos_interactivos_html/m3_topologia_kde_hull.html", fkde.to_html(include_plotlyjs=plotly_ref))
                except Exception:
                    pass
            if al_candidates:
                try:
                    from src.active_learning import plot_active_learning_pareto

                    fal = plot_active_learning_pareto(al_candidates)
                    _add("graficos_interactivos_html/p5_active_learning_pareto.html", fal.to_html(include_plotlyjs=plotly_ref))
                except Exception:
                    pass
            for rid, rep in rel_3d.items():
                try:
                    from src.structure_3d import plot_structure_3d_plotly

                    f3d = plot_structure_3d_plotly(rep, color_by="hydrophobicity")
                    _add(
                        f"graficos_interactivos_html/p5_estructura_3d_{_safe_filename(rep.peptide_name, rid)}.html",
                        f3d.to_html(include_plotlyjs=plotly_ref),
                    )
                except Exception:
                    pass

        # Modelos 3D (.pdb + resumen JSON)
        if rel_3d:
            summary_3d_list = []
            for rid, rep in rel_3d.items():
                pdb_fname = f"modelos_3d_pdb/{_safe_filename(rep.peptide_name, rid)}_3d.pdb"
                _add(pdb_fname, rep.pdb_text)
                summary_3d_list.append(rep.to_summary_dict())
            _add("modelos_3d_pdb/resumen_3d.json", json.dumps(summary_3d_list, indent=2, ensure_ascii=False))

        # Alineamiento Global Múltiple (MSA tipo Clustal + Visor RasMol offline)
        has_msa = bool(msa_result is not None and getattr(msa_result, "entries", None))
        if has_msa:
            try:
                from src.msa_alignment import render_rasmol_alignment_html

                _add("alineamiento_msa/alineamiento_clustal.aln", str(msa_result.clustal_aln_text))
                _add("alineamiento_msa/alineamiento.fasta", str(msa_result.aligned_fasta_text))
                pim_labels = [f"{e.name} [{e.group_label}]" for e in msa_result.entries]
                df_pim = pd.DataFrame(msa_result.identity_matrix, index=pim_labels, columns=pim_labels)
                _add("alineamiento_msa/matriz_identidad_pim.csv", df_pim.to_csv())
                _add(
                    "alineamiento_msa/visor_rasmol_offline.html",
                    render_rasmol_alignment_html(msa_result, mode="full", show_legend=True),
                )
            except Exception:
                has_msa = False

        # Instantánea reproducible de sesión v2.0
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
