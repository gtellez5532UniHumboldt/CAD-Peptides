"""Visualización RasMol (`amino`), Heatmap PIM y Perfil de Conservación MSA."""

from __future__ import annotations

import html
from typing import Dict, List, Tuple

import plotly.graph_objects as go

from src.msa.engine import MSAResult, MSASequenceInput

RASMOL_AA_COLORS: Dict[str, Tuple[str, str, str]] = {
    "D": ("#E60A0A", "#FFFFFF", "Ácido (D, E)"),
    "E": ("#E60A0A", "#FFFFFF", "Ácido (D, E)"),
    "C": ("#E6E600", "#0F172A", "Azufre (C, M)"),
    "M": ("#E6E600", "#0F172A", "Azufre (C, M)"),
    "K": ("#145AFF", "#FFFFFF", "Básico (K, R)"),
    "R": ("#145AFF", "#FFFFFF", "Básico (K, R)"),
    "S": ("#FA9600", "#0F172A", "Hidroxilo Polar (S, T)"),
    "T": ("#FA9600", "#0F172A", "Hidroxilo Polar (S, T)"),
    "F": ("#3232AA", "#FFFFFF", "Aromático (F, Y)"),
    "Y": ("#3232AA", "#FFFFFF", "Aromático (F, Y)"),
    "N": ("#00DCDC", "#0F172A", "Amida Polar (N, Q)"),
    "Q": ("#00DCDC", "#0F172A", "Amida Polar (N, Q)"),
    "G": ("#EBEBEB", "#0F172A", "Glicina (G)"),
    "L": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "V": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "I": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "A": ("#C8C8C8", "#0F172A", "Alanina (A)"),
    "W": ("#B45AB4", "#FFFFFF", "Triptófano (W)"),
    "H": ("#8282D2", "#FFFFFF", "Histidina (H)"),
    "P": ("#DC9682", "#0F172A", "Prolina (P)"),
    "-": ("#1E293B", "#64748B", "Gap (-)"),
}

RASMOL_LEGEND_ITEMS: Tuple[Tuple[str, str, str], ...] = (
    ("D, E", "#E60A0A", "#FFFFFF"),
    ("K, R", "#145AFF", "#FFFFFF"),
    ("H", "#8282D2", "#FFFFFF"),
    ("L, V, I", "#0F820F", "#FFFFFF"),
    ("F, Y", "#3232AA", "#FFFFFF"),
    ("W", "#B45AB4", "#FFFFFF"),
    ("S, T", "#FA9600", "#0F172A"),
    ("N, Q", "#00DCDC", "#0F172A"),
    ("C, M", "#E6E600", "#0F172A"),
    ("A", "#C8C8C8", "#0F172A"),
    ("G", "#EBEBEB", "#0F172A"),
    ("P", "#DC9682", "#0F172A"),
)

_RASMOL_CSS = """  body {
    margin: 0;
    padding: 8px 10px;
    background: #0F172A;
    color: #E2E8F0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .msa-wrap {
    overflow-x: auto;
    border: 1px solid #334155;
    border-radius: 8px;
    background: #0B1220;
    padding: 8px 10px;
  }
  table.msa-tbl { border-collapse: collapse; white-space: nowrap; }
  td.lbl {
    position: sticky;
    left: 0;
    z-index: 2;
    background: #0B1220;
    padding: 2px 10px 2px 2px;
    border-right: 1px solid #334155;
    font-size: 12px;
    vertical-align: middle;
  }
  .badge {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
    margin-right: 6px;
    min-width: 54px;
    text-align: center;
  }
  .seqname {
    display: inline-block;
    max-width: 155px;
    overflow: hidden;
    text-overflow: ellipsis;
    vertical-align: bottom;
    color: #F1F5F9;
    font-weight: 600;
    margin-right: 6px;
  }
  .idpct { font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; color: #94A3B8; }
  td.seqcell { padding: 1px 4px; font-family: "JetBrains Mono", Consolas, "Courier New", monospace; font-size: 13px; line-height: 1; }
  .aa {
    display: inline-block;
    width: 21px;
    height: 22px;
    line-height: 22px;
    text-align: center;
    font-weight: 700;
    border-radius: 2px;
    margin-right: 1px;
    box-sizing: border-box;
  }
  .mod-aa { border-bottom: 3px solid #FACC15 !important; box-shadow: inset 0 0 0 1px rgba(250, 204, 21, 0.75); }
  .rc { display: inline-block; width: 21px; text-align: center; font-size: 10px; color: #64748B; margin-right: 1px; }
  .rc-num { color: #CBD5E1; font-weight: 700; }
  .sym { display: inline-block; width: 21px; height: 18px; line-height: 18px; text-align: center; font-weight: 800; font-size: 14px; margin-right: 1px; }
  .cbar-wrap { display: inline-flex; align-items: flex-end; justify-content: center; width: 21px; height: 26px; margin-right: 1px; }
  .cbar { display: inline-block; width: 14px; border-radius: 2px 2px 0 0; }
  .sep-row td { border-top: 1px solid #334155; padding-top: 4px; }
  .legend { margin-top: 8px; display: flex; flex-wrap: wrap; align-items: center; gap: 5px; font-size: 11px; color: #CBD5E1; }
  .ltitle { font-weight: 700; margin-right: 4px; }
  .lchip { display: inline-block; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 10.5px; }
  .lsep { color: #475569; margin: 0 4px; }
  .lsym { margin-right: 6px; }"""


def _badge_style_for_group(origin_type: str, group_label: str) -> Tuple[str, str]:
    """Asigna color distintivo de badge para generaciones del Pool vs. bases de datos."""
    if origin_type == "pool":
        palette_pool = {
            "Gen_0": ("#0284C7", "#FFFFFF"),
            "Gen_1": ("#059669", "#FFFFFF"),
            "Gen_2": ("#7C3AED", "#FFFFFF"),
            "Gen_3": ("#D97706", "#FFFFFF"),
        }
        return palette_pool.get(group_label, ("#0D9488", "#FFFFFF"))
    palette_db = {
        "DBAASP": ("#334155", "#E2E8F0"),
        "DRAMP": ("#475569", "#F8FAFC"),
        "APD3": ("#3F3F46", "#F4F4F5"),
        "CancerPPD": ("#581C87", "#F3E8FF"),
        "CAMPr4": ("#1E3A8A", "#DBEAFE"),
    }
    return palette_db.get(group_label, ("#334155", "#E2E8F0"))


def _render_sequence_row_html(
    entry: MSASequenceInput,
    aln_seq: str,
    ref_seq: str,
    result: MSAResult,
    idx: int,
    ref_i: int,
    diff_mode: bool,
) -> str:
    bg_badge, fg_badge = _badge_style_for_group(entry.origin_type, entry.group_label)
    id_vs_ref = float(result.identity_matrix[idx, ref_i])
    safe_name = html.escape(entry.name)
    safe_grp = html.escape(entry.group_label)
    ref_marker = "★ " if (diff_mode and idx == ref_i) else ""

    cells: List[str] = []
    ungapped_pos = 0
    for col_i, ch in enumerate(aln_seq):
        if ch != "-":
            ungapped_pos += 1
        bg, fg, grp_name = RASMOL_AA_COLORS.get(ch, ("#334155", "#FFFFFF", "Otro"))
        mod_code = entry.non_natural_positions.get(ungapped_pos) if ch != "-" else None
        cons_pct = round(100.0 * result.column_conservation[col_i], 1)
        mod_note = f" | Modificación química: [{mod_code}]" if mod_code else ""
        title = html.escape(
            f"{entry.name} | Col {col_i + 1} (Res {ungapped_pos if ch != '-' else '-'}): "
            f"{ch} — {grp_name} | Cons: {cons_pct}%{mod_note}"
        )
        cls_extra = " mod-aa" if mod_code else ""
        if diff_mode and idx != ref_i and ch == ref_seq[col_i] and ch != "-":
            cell_style, disp = "background:#1E293B;color:#94A3B8;", "·"
        else:
            cell_style, disp = f"background:{bg};color:{fg};", html.escape(ch)
        cells.append(f"<span class='aa{cls_extra}' style='{cell_style}' title='{title}'>{disp}</span>")

    return (
        "<tr>"
        "<td class='lbl'>"
        f"<span class='badge' style='background:{bg_badge};color:{fg_badge};'>{safe_grp}</span>"
        f"<span class='seqname' title='{safe_name}'>{ref_marker}{safe_name}</span>"
        f"<span class='idpct'>{id_vs_ref:5.1f}%</span>"
        "</td>"
        f"<td class='seqcell'>{''.join(cells)}</td>"
        "</tr>"
    )


def render_rasmol_alignment_html(
    result: MSAResult,
    mode: str = "full",
    reference_idx: int = 0,
    show_legend: bool = True,
) -> str:
    """Genera visor HTML/CSS autocontenido offline del alineamiento con paleta RasMol (`amino`)."""
    if not result.entries or not result.aligned_sequences:
        return "<div style='color:#94A3B8;font-family:sans-serif;'>Sin secuencias alineadas.</div>"

    n, aln_len = len(result.entries), result.alignment_length
    ref_i = max(0, min(n - 1, int(reference_idx)))
    ref_seq = result.aligned_sequences[ref_i]
    diff_mode = (mode or "full").strip().lower() == "diff"

    ruler_cells = [
        f"<span class='rc rc-num'>{c}</span>" if (c == 1 or c % 5 == 0) else "<span class='rc'>·</span>"
        for c in range(1, aln_len + 1)
    ]
    rows_html = [
        _render_sequence_row_html(entry, aln_seq, ref_seq, result, idx, ref_i, diff_mode)
        for idx, (entry, aln_seq) in enumerate(zip(result.entries, result.aligned_sequences, strict=False))
    ]

    sym_colors = {"*": "#10B981", ":": "#38BDF8", ".": "#F59E0B"}
    sym_cells = [
        f"<span class='sym' style='color:{sym_colors.get(sym, '#475569')};' "
        f"title='Col {col_i + 1}: {html.escape(sym or 'Variable')}'>"
        f"{html.escape(sym) if sym != ' ' else '&nbsp;'}</span>"
        for col_i, sym in enumerate(result.clustal_symbols)
    ]
    cons_cells = []
    for col_i, ch in enumerate(result.consensus_sequence):
        bg, fg, grp_name = RASMOL_AA_COLORS.get(ch, ("#1E293B", "#64748B", "Gap"))
        cons_cells.append(
            f"<span class='aa' style='background:{bg};color:{fg};opacity:0.92;' "
            f"title='Consenso Col {col_i + 1}: {ch} ({grp_name})'>{html.escape(ch)}</span>"
        )
    bar_cells = [
        f"<span class='cbar-wrap' title='Col {col_i + 1} Conservación: {cval * 100:.1f}%'>"
        f"<span class='cbar' style='height:{max(2, int(round(cval * 24)))}px;"
        f"background:{'#10B981' if cval >= 0.85 else ('#38BDF8' if cval >= 0.55 else '#64748B')};'></span></span>"
        for col_i, cval in enumerate(result.column_conservation)
    ]

    legend_html = ""
    if show_legend:
        chips = "".join(
            f"<span class='lchip' style='background:{bg};color:{fg};'>{aa_lbl}</span>"
            for aa_lbl, bg, fg in RASMOL_LEGEND_ITEMS
        )
        legend_html = (
            "<div class='legend'><span class='ltitle'>Colores RasMol (amino):</span>"
            f"{chips}<span class='lsep'>|</span>"
            "<span class='lsym'><b style='color:#10B981;'>*</b> Idéntico 100%</span>"
            "<span class='lsym'><b style='color:#38BDF8;'>:</b> Fuertemente conservado</span>"
            "<span class='lsym'><b style='color:#F59E0B;'>.</b> Débilmente conservado</span>"
            "<span class='lsym'><b style='border-bottom:2px solid #FACC15;padding:0 3px;'>X</b> Mod. D-aa / NNAA</span>"
            "</div>"
        )

    return (
        "<!DOCTYPE html>\n<html lang=\"es\">\n<head>\n<meta charset=\"utf-8\" />\n"
        f"<style>\n{_RASMOL_CSS}\n</style>\n</head>\n<body>\n"
        "  <div class=\"msa-wrap\">\n    <table class=\"msa-tbl\">\n"
        "      <tr><td class=\"lbl\" style=\"color:#94A3B8;font-weight:700;\">Origen / Secuencia (%Id ref)</td>"
        f"<td class=\"seqcell\">{''.join(ruler_cells)}</td></tr>\n"
        f"      {''.join(rows_html)}\n"
        "      <tr class=\"sep-row\"><td class=\"lbl\" style=\"color:#94A3B8;font-weight:700;\">Consenso Clustal (* : .)</td>"
        f"<td class=\"seqcell\">{''.join(sym_cells)}</td></tr>\n"
        "      <tr><td class=\"lbl\" style=\"color:#E2E8F0;font-weight:700;\">Secuencia Consenso</td>"
        f"<td class=\"seqcell\">{''.join(cons_cells)}</td></tr>\n"
        "      <tr><td class=\"lbl\" style=\"color:#94A3B8;font-weight:600;\">Conservación (Shannon)</td>"
        f"<td class=\"seqcell\">{''.join(bar_cells)}</td></tr>\n"
        f"    </table>\n  </div>\n  {legend_html}\n</body>\n</html>"
    )


def plot_msa_identity_matrix(result: MSAResult) -> go.Figure:
    """Genera el Heatmap interactivo Plotly de la Matriz de Identidad por Pares (`PIM`, %)."""
    fig = go.Figure()
    if not result.entries or result.identity_matrix.size == 0:
        return fig

    labels = [f"{e.name} [{e.group_label}]" for e in result.entries]
    pim = result.identity_matrix
    fig.add_trace(
        go.Heatmap(
            z=pim[::-1],
            x=labels,
            y=labels[::-1],
            zmin=0.0,
            zmax=100.0,
            colorscale="YlGnBu",
            text=[[f"{v:.0f}%" for v in row] for row in pim[::-1]],
            texttemplate="%{text}" if len(labels) <= 16 else None,
            textfont=dict(size=10),
            hovertemplate="<b>%{y}</b> vs. <b>%{x}</b><br>Identidad global: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Identidad (%)"),
        )
    )
    fig.update_layout(
        title=dict(
            text="Matriz de Identidad Global por Pares (PIM — Ordenada por Árbol Guía UPGMA)",
            x=0.5,
            font=dict(size=13),
        ),
        template="plotly_dark",
        height=max(390, min(680, 26 * len(labels) + 160)),
        margin=dict(l=40, r=30, t=65, b=60),
    )
    return fig


def plot_msa_conservation_profile(result: MSAResult) -> go.Figure:
    """Grafica el perfil de conservación por columna (Shannon invertida + Clustal)."""
    fig = go.Figure()
    if not result.column_conservation:
        return fig

    cols = list(range(1, result.alignment_length + 1))
    scores_pct = [round(100.0 * v, 1) for v in result.column_conservation]
    colors = [
        "#10B981" if sym == "*" else ("#38BDF8" if sym == ":" else ("#F59E0B" if sym == "." else "#64748B"))
        for sym in result.clustal_symbols
    ]
    hover = [
        f"Columna {c} | Consenso: <b>{result.consensus_sequence[c - 1]}</b> "
        f"({result.clustal_symbols[c - 1] if result.clustal_symbols[c - 1] != ' ' else 'Variable'})<br>"
        f"Conservación Shannon: {scores_pct[c - 1]:.1f}%<br>"
        f"Gaps: {result.column_gap_fraction[c - 1] * 100:.1f}%"
        for c in cols
    ]
    fig.add_trace(
        go.Bar(
            x=cols,
            y=scores_pct,
            marker_color=colors,
            text=[result.consensus_sequence[c - 1] for c in cols],
            textposition="outside",
            textfont=dict(size=10),
            hovertext=hover,
            hoverinfo="text",
            name="Conservación (%)",
        )
    )
    fig.update_layout(
        title=dict(
            text="Perfil de Conservación por Columna (Verde=* | Azul=: | Ámbar=. | Gris=Variable)",
            x=0.5,
            font=dict(size=13),
        ),
        xaxis_title="Posición en el Alineamiento Global",
        yaxis=dict(title="Conservación Shannon (%)", range=[0, 114]),
        template="plotly_dark",
        height=390,
        margin=dict(l=45, r=25, t=65, b=45),
    )
    return fig
