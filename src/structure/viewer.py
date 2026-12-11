"""Visualizadores 3D interactivos (py3Dmol embebible y Plotly nativo offline)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.structure.geometry import Structure3DReport

try:
    import py3Dmol  # type: ignore

    HAS_PY3DMOL = True
except ImportError:
    py3Dmol = None  # type: ignore
    HAS_PY3DMOL = False


def build_3dmol_viewer_html(
    report: Structure3DReport,
    color_scheme: str = "hydrophobicity",
    width: int = 720,
    height: int = 440,
) -> str:
    """Genera HTML interactivo de `py3Dmol` coloreado por hidrofobicidad o pLDDT."""
    if not report.pdb_text or not HAS_PY3DMOL:
        return ""

    view = py3Dmol.view(width=width, height=height)
    view.addModel(report.pdb_text, "pdb")

    if color_scheme == "plddt" and report.mean_plddt is not None:
        max_raw_b = max((float(r.get("raw_bfactor", 0.0)) for r in report.residue_details), default=0.0)
        b_min, b_max = (0.50, 0.95) if 0.0 < max_raw_b <= 1.05 else (50.0, 95.0)
        view.setStyle(
            {},
            {
                "cartoon": {
                    "colorscheme": {"prop": "b", "gradient": "roygb", "min": b_min, "max": b_max}
                },
                "stick": {"radius": 0.14, "opacity": 0.72},
            },
        )
    else:
        view.setStyle({}, {"cartoon": {"color": "#94A3B8"}, "stick": {"radius": 0.14, "color": "#CBD5E1"}})
        for res in report.residue_details:
            h_val = float(res["hydrophobicity"])
            aa = str(res["aa"])
            if aa in ("K", "R", "H"):
                col = "#2563EB"
            elif aa in ("D", "E"):
                col = "#DC2626"
            elif h_val >= 0.65:
                col = "#F59E0B"
            elif h_val >= 0.0:
                col = "#FCD34D"
            else:
                col = "#10B981"
            view.setStyle(
                {"resi": int(res.get("res_seq", res["position"]))},
                {"cartoon": {"color": col}, "stick": {"radius": 0.16, "color": col}},
            )

    if report.residue_details and report.hydrophobic_moment_3d > 0.02:
        pts = np.array([[r["x"], r["y"], r["z"]] for r in report.residue_details], dtype=float)
        center = np.mean(pts, axis=0)
        mu_v = np.array(report.mu_3d_vector, dtype=float)
        norm_v = float(np.linalg.norm(mu_v))
        if norm_v > 1e-6:
            end_pt = center + (mu_v / norm_v) * (4.5 + 5.5 * min(1.0, report.hydrophobic_moment_3d))
            view.addArrow(
                {
                    "start": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
                    "end": {"x": float(end_pt[0]), "y": float(end_pt[1]), "z": float(end_pt[2])},
                    "radius": 0.25,
                    "color": "#F97316",
                }
            )

    view.setBackgroundColor("#0F172A")
    view.zoomTo()
    return str(view._make_html())


def plot_structure_3d_plotly(
    report: Structure3DReport,
    color_by: str = "hydrophobicity",
) -> go.Figure:
    """Visualizador 3D nativo en Plotly (100% offline, sin CDN externo)."""
    fig = go.Figure()
    if not report.residue_details:
        return fig

    xs = [r["x"] for r in report.residue_details]
    ys = [r["y"] for r in report.residue_details]
    zs = [r["z"] for r in report.residue_details]
    cxs = [r["cx"] for r in report.residue_details]
    cys = [r["cy"] for r in report.residue_details]
    czs = [r["cz"] for r in report.residue_details]
    labels = [f"{r['aa']}{r['position']}" for r in report.residue_details]

    if color_by == "plddt" and report.mean_plddt is not None:
        c_vals = [r["plddt"] for r in report.residue_details]
        cscale = "Viridis"
        ctitle = "pLDDT"
    else:
        c_vals = [r["hydrophobicity"] for r in report.residue_details]
        cscale = "RdYlBu_r"
        ctitle = "Hidrofobicidad (Eisenberg)"

    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines+markers",
            name="Esqueleto Cα",
            line=dict(color="#94A3B8", width=6),
            marker=dict(size=5, color="#E2E8F0"),
            text=labels,
            hovertemplate="<b>%{text}</b> (Cα)<br>(%{x:.2f}, %{y:.2f}, %{z:.2f}) Å<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=cxs,
            y=cys,
            z=czs,
            mode="markers+text",
            name="Cadenas Laterales",
            text=labels,
            textfont=dict(size=9, color="#F8FAFC"),
            marker=dict(
                size=9,
                color=c_vals,
                colorscale=cscale,
                colorbar=dict(title=ctitle, len=0.72),
                opacity=0.92,
                line=dict(color="#0F172A", width=1),
            ),
            hovertemplate=f"<b>%{{text}}</b><br>{ctitle}: %{{marker.color:.2f}}<extra></extra>",
        )
    )

    if report.hydrophobic_moment_3d > 0.02:
        center = np.mean(np.column_stack([xs, ys, zs]), axis=0)
        mu_v = np.array(report.mu_3d_vector, dtype=float)
        norm_v = float(np.linalg.norm(mu_v))
        if norm_v > 1e-6:
            end_pt = center + (mu_v / norm_v) * (5.0 + 5.0 * min(1.0, report.hydrophobic_moment_3d))
            fig.add_trace(
                go.Scatter3d(
                    x=[float(center[0]), float(end_pt[0])],
                    y=[float(center[1]), float(end_pt[1])],
                    z=[float(center[2]), float(end_pt[2])],
                    mode="lines+markers",
                    name=f"Vector 3D-HM (μ3D={report.hydrophobic_moment_3d:.3f})",
                    line=dict(color="#F97316", width=8),
                    marker=dict(size=[4, 9], color="#F97316"),
                )
            )

    fig.update_layout(
        title=dict(
            text=(
                f"Estructura 3D: {report.peptide_name} [{report.source_backend}] — "
                f"3D-HM={report.hydrophobic_moment_3d:.3f} | Hélice 3D={report.helix_content_3d_pct:.1f}% | Rg={report.radius_of_gyration_a:.1f} Å"
            ),
            x=0.5,
            font=dict(size=13),
        ),
        scene=dict(
            xaxis_title="X (Å)",
            yaxis_title="Y (Å)",
            zaxis_title="Z (Å)",
            bgcolor="#0F172A",
            aspectmode="data",
        ),
        template="plotly_dark",
        height=500,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig
