"""Paquete modular de validación estructural 3D."""

from __future__ import annotations

from src.structure.folding import (
    DEFAULT_3D_CACHE_DIR,
    DEFAULT_LOCAL_ESMFOLD_ID,
    DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR,
    ESMFOLD_API_URL,
    HAS_LOCAL_ESMFOLD,
    PROJECT_ROOT,
    LocalESMFoldEngine,
    attach_structure_3d_to_record,
    get_default_local_esmfold_engine,
    predict_structure_3d,
)
from src.structure.geometry import (
    AA1_TO_AA3,
    AA3_TO_AA1,
    Structure3DReport,
    _apply_proline_kink,
    _clean_seq,
    _compute_geometric_helix_content,
    _format_pdb_atom,
    analyze_pdb_structure,
    build_idealized_alpha_helix_pdb,
    parse_pdb_residues,
)
from src.structure.viewer import (
    HAS_PY3DMOL,
    build_3dmol_viewer_html,
    plot_structure_3d_plotly,
)

__all__ = [
    "AA1_TO_AA3",
    "AA3_TO_AA1",
    "DEFAULT_3D_CACHE_DIR",
    "DEFAULT_LOCAL_ESMFOLD_ID",
    "DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR",
    "ESMFOLD_API_URL",
    "HAS_LOCAL_ESMFOLD",
    "HAS_PY3DMOL",
    "PROJECT_ROOT",
    "LocalESMFoldEngine",
    "Structure3DReport",
    "_apply_proline_kink",
    "_clean_seq",
    "_compute_geometric_helix_content",
    "_format_pdb_atom",
    "analyze_pdb_structure",
    "attach_structure_3d_to_record",
    "build_3dmol_viewer_html",
    "build_idealized_alpha_helix_pdb",
    "get_default_local_esmfold_engine",
    "parse_pdb_residues",
    "plot_structure_3d_plotly",
    "predict_structure_3d",
]
