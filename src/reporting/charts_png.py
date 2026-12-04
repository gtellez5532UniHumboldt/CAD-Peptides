"""
Renderizadores Matplotlib de alta resolución (PNG) para el informe PDF y el paquete ZIP.
"""

from __future__ import annotations

import io
import math
import re
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models import FilterConfig, PeptideRecord


def _safe_filename(name: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:48] or fallback


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 240) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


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
    axes_list = [axes] if not isinstance(axes, np.ndarray) else list(axes.ravel())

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
