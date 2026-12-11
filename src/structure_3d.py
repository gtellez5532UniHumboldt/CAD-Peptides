"""Fachada pública compatible para validación estructural 3D (delegada a `src/structure/`)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional, Tuple

from src.models import PeptideRecord
from src.structure import (
    AA1_TO_AA3,
    AA3_TO_AA1,
    DEFAULT_3D_CACHE_DIR,
    DEFAULT_LOCAL_ESMFOLD_ID,
    DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR,
    ESMFOLD_API_URL,
    HAS_LOCAL_ESMFOLD,
    HAS_PY3DMOL,
    PROJECT_ROOT,
    LocalESMFoldEngine,
    Structure3DReport,
    _apply_proline_kink,
    _clean_seq,
    _compute_geometric_helix_content,
    _format_pdb_atom,
    analyze_pdb_structure,
    attach_structure_3d_to_record,
    build_3dmol_viewer_html,
    build_idealized_alpha_helix_pdb,
    get_default_local_esmfold_engine,
    parse_pdb_residues,
    plot_structure_3d_plotly,
)
from src.structure.folding import predict_structure_3d as _folding_predict_structure_3d

logger = logging.getLogger(__name__)

try:
    import httpx

    HAS_HTTPX = True
except ImportError:
    httpx = None  # type: ignore
    HAS_HTTPX = False


def fetch_esmfold_pdb(
    sequence: str,
    cache_dir: Path = DEFAULT_3D_CACHE_DIR,
    timeout_s: float = 25.0,
    allow_network: bool = True,
) -> Tuple[Optional[str], str, Optional[Path]]:
    """Consulta la API pública de ESMFold (`api.esmatlas.com`) con caché local en disco."""
    seq = _clean_seq(sequence)
    if not seq:
        return None, "Secuencia vacía o sin aminoácidos canónicos.", None
    if len(seq) > 400:
        return None, "ESMFold API admite hasta 400 residuos.", None

    key = hashlib.sha256(f"esmfold::{seq}".encode("utf-8")).hexdigest()[:16]
    cache_file = Path(cache_dir) / f"esmfold_{key}.pdb"
    if cache_file.exists():
        try:
            text = cache_file.read_text(encoding="utf-8")
            if "ATOM" in text:
                return text, "Caché local ESMFold", cache_file
        except OSError:
            logger.debug("Corrupt or unreadable ESMFold cache file %s", cache_file, exc_info=True)

    if not allow_network or not HAS_HTTPX or httpx is None:
        return None, "Red deshabilitada o httpx no instalado.", None

    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            resp = client.post(
                ESMFOLD_API_URL,
                content=seq.encode("utf-8"),
                headers={"Content-Type": "text/plain"},
            )
        if resp.status_code == 200 and "ATOM" in resp.text:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(resp.text, encoding="utf-8")
            return resp.text, "ESMFold API (descargado y cacheado)", cache_file
        return None, f"ESMFold API respondió HTTP {resp.status_code}", None
    except Exception as exc:
        return None, f"ESMFold API no disponible ({type(exc).__name__}: {exc})", None


def predict_structure_3d(
    record: PeptideRecord,
    backend: str = "auto",
    cache_dir: Path = DEFAULT_3D_CACHE_DIR,
    allow_network: bool = True,
    uploaded_pdb_text: Optional[str] = None,
    uploaded_source_label: str = "Uploaded_PDB_PEPFOLD4",
    local_engine: Optional[LocalESMFoldEngine] = None,
    allow_local_esmfold: bool = False,
) -> Structure3DReport:
    """Fachada compatible que preserva `src.structure_3d.httpx.Client` para mocks/tests."""
    return _folding_predict_structure_3d(
        record=record,
        backend=backend,
        cache_dir=cache_dir,
        allow_network=allow_network,
        uploaded_pdb_text=uploaded_pdb_text,
        uploaded_source_label=uploaded_source_label,
        local_engine=local_engine,
        allow_local_esmfold=allow_local_esmfold,
        fetch_fn=fetch_esmfold_pdb,
    )


__all__ = [
    "AA1_TO_AA3",
    "AA3_TO_AA1",
    "DEFAULT_3D_CACHE_DIR",
    "DEFAULT_LOCAL_ESMFOLD_ID",
    "DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR",
    "ESMFOLD_API_URL",
    "HAS_HTTPX",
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
    "fetch_esmfold_pdb",
    "get_default_local_esmfold_engine",
    "parse_pdb_residues",
    "plot_structure_3d_plotly",
    "predict_structure_3d",
]
