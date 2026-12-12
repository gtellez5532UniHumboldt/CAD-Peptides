"""
Generador de informe ejecutivo multi-sección en PDF mediante ReportLab.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.functional_mod2 import TARGETING_PROFILES
from src.models import FilterConfig, NeighborHit, PeptideRecord

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import (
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


def _append_pdf_3d_section(
    story: List[Any],
    rel_3d: Dict[str, Any],
    assets: Dict[str, bytes],
    st_h2: Any,
) -> None:
    if not rel_3d:
        return
    story.append(PageBreak())
    story.append(Paragraph("6. Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (Panel 5)", st_h2))
    h3d = ["Péptido", "Motor 3D", "Res.", "pLDDT", "3D-HM", "Hélice 3D %", "Rg (Å)", "d_EE (Å)", "Anfip. 3D", "Notas"]
    r3d = [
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
        for rep in rel_3d.values()
    ]
    story.append(_build_styled_table(h3d, r3d, font_size=6.8))
    story.append(Spacer(1, 0.35 * cm))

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


def _append_pdf_al_wetlab_section(
    story: List[Any],
    al_candidates: Optional[Sequence[Any]],
    wetlab_summary_df: Optional[pd.DataFrame],
    st_h2: Any,
    st_body: Any,
) -> None:
    has_al = bool(al_candidates)
    has_wl = wetlab_summary_df is not None and not wetlab_summary_df.empty
    if not (has_al or has_wl):
        return
    story.append(PageBreak())
    story.append(Paragraph("7. Active Learning Multiobjetivo y Evidencia Experimental Wet-Lab (DBTL)", st_h2))
    if al_candidates:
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
        wl_cols = [
            c for c in ["Péptido", "Nº Ensayos", "GM-MIC (µM)", "GM-IC50 Tumor (µM)", "CC50 Sanas/PBMCs (µM)", "HC50 Hemólisis (µM)", "Techo Seguridad (µM)", "SI Experimental"]
            if c in wetlab_summary_df.columns
        ]
        wl_rows = [
            [("-" if pd.isna(row[c]) else str(row[c])) for c in wl_cols]
            for _, row in wetlab_summary_df.head(20).iterrows()
        ]
        story.append(_build_styled_table(wl_cols, wl_rows, font_size=7.0))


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

    story.append(Paragraph(f"Reporte Global de Análisis Peptídico — {clean_proj}", st_title))
    t_label = TARGETING_PROFILES.get(filter_cfg.targeting_mode, {}).get("label", filter_cfg.targeting_mode)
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

    seq_lines = "<br/>".join(
        f"<b>{r.name}</b> [Gen_{r.generation}]: <font name='Courier' size='7'>{r.raw_sequence or r.canonical_sequence}</font>"
        for r in records[:30]
    )
    story.append(Paragraph(f"<b>Secuencias analizadas (hasta 30 mostradas; ver CSV completo en el ZIP):</b><br/>{seq_lines}", st_small))
    story.append(Spacer(1, 0.3 * cm))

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

    if "m1_chemical_space_2d.png" in assets or "m2_viability_quadrants.png" in assets:
        story.append(PageBreak())
        story.append(Paragraph("3. Visualizaciones del Espacio Químico y Viabilidad Terapéutica", st_h2))
        img_row: List[Any] = [
            RLImage(io.BytesIO(assets[key]), width=13.0 * cm, height=7.8 * cm)
            for key in ("m1_chemical_space_2d.png", "m2_viability_quadrants.png")
            if key in assets
        ]
        if img_row:
            grid_tbl = Table([img_row])
            grid_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(grid_tbl)
            story.append(Spacer(1, 0.35 * cm))

    if "m1_helical_wheels_grid.png" in assets:
        story.append(Paragraph("4. Proyecciones de Rueda Helicoidal Alfa (100°/residuo)", st_h2))
        story.append(RLImage(io.BytesIO(assets["m1_helical_wheels_grid.png"]), width=16.5 * cm, height=12.5 * cm))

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

    _append_pdf_3d_section(story, rel_3d, assets, st_h2)
    _append_pdf_al_wetlab_section(story, al_candidates, wetlab_summary_df, st_h2, st_body)

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()
