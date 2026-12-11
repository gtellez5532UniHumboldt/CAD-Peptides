"""Plegamiento 3D (ESMFold local/remoto + respaldo idealizado) y sincronización con registros."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from src.models import PeptideRecord
from src.structure.geometry import (
    Structure3DReport,
    _clean_seq,
    analyze_pdb_structure,
    build_idealized_alpha_helix_pdb,
)

logger = logging.getLogger(__name__)

try:
    import torch  # type: ignore
    from transformers import AutoTokenizer as _HFAutoTokenizer  # type: ignore
    from transformers import EsmForProteinFolding as _HFEsmForProteinFolding  # type: ignore

    HAS_LOCAL_ESMFOLD = True
except ImportError:
    torch = None  # type: ignore
    _HFAutoTokenizer = None
    _HFEsmForProteinFolding = None
    HAS_LOCAL_ESMFOLD = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_3D_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "structures_3d"
DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR = PROJECT_ROOT / "data" / "models" / "esmfold_v1_safetensors"
ESMFOLD_API_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
DEFAULT_LOCAL_ESMFOLD_ID = "facebook/esmfold_v1"


class LocalESMFoldEngine:
    """Motor local de plegamiento de novo `facebook/esmfold_v1` vía HuggingFace."""

    def __init__(
        self,
        model_id: str = DEFAULT_LOCAL_ESMFOLD_ID,
        prefer_cuda: bool = True,
    ) -> None:
        self.model_id = model_id
        self.prefer_cuda = prefer_cuda
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_error: Optional[str] = None
        self.device: str = self._detect_device()

    def _detect_device(self) -> str:
        if not HAS_LOCAL_ESMFOLD:
            return "unavailable"
        try:
            from src.embeddings_plm import detect_safe_torch_device

            return detect_safe_torch_device(prefer_cuda=self.prefer_cuda)
        except Exception:
            logger.debug("Falling back to torch CUDA check in LocalESMFoldEngine", exc_info=True)
            return "cuda" if (self.prefer_cuda and torch.cuda.is_available()) else "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _resolve_load_source(self) -> Tuple[str, bool]:
        st_dir = DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR
        if (st_dir / "model.safetensors").exists() and (st_dir / "config.json").exists():
            return str(st_dir), True
        return self.model_id, False

    def _ensure_loaded(self) -> bool:
        if self.is_loaded:
            return True
        if not HAS_LOCAL_ESMFOLD:
            self._load_error = "PyTorch o transformers.EsmForProteinFolding no están instalados."
            return False
        try:
            load_src, use_st = self._resolve_load_source()
            tok = _HFAutoTokenizer.from_pretrained(load_src)
            model = _HFEsmForProteinFolding.from_pretrained(
                load_src,
                low_cpu_mem_usage=False,
                use_safetensors=use_st,
            )
            if self.device == "cuda":
                if hasattr(model, "esm"):
                    model.esm = model.esm.half()
                if hasattr(model, "trunk") and hasattr(model.trunk, "set_chunk_size"):
                    model.trunk.set_chunk_size(64)
                model = model.to("cuda")
            else:
                model = model.to("cpu")
            model.eval()
            self._tokenizer = tok
            self._model = model
            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    def fold_sequence(
        self,
        sequence: str,
        cache_dir: Path = DEFAULT_3D_CACHE_DIR,
        num_recycles: int = 3,
    ) -> Tuple[Optional[str], str, Optional[Path]]:
        """Pliega una secuencia peptídica localmente con `facebook/esmfold_v1`."""
        seq = _clean_seq(sequence)
        if not seq:
            return None, "Secuencia vacía o sin aminoácidos canónicos.", None
        if len(seq) > 400:
            return None, "ESMFold local admite hasta 400 residuos.", None

        key = hashlib.sha256(f"esmfold_local::{self.model_id}::{seq}".encode("utf-8")).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"esmfold_local_{key}.pdb"
        if cache_file.exists():
            try:
                text = cache_file.read_text(encoding="utf-8")
                if "ATOM" in text:
                    return text, f"Caché local ESMFold ({self.device.upper()})", cache_file
            except OSError:
                logger.debug("Corrupt or unreadable local ESMFold cache %s", cache_file, exc_info=True)

        if not self._ensure_loaded():
            return None, f"No se pudo cargar ESMFold local ({self._load_error})", None

        try:
            tokenized = self._tokenizer([seq], return_tensors="pt", add_special_tokens=False)
            tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
            with torch.no_grad():
                outputs = self._model(**tokenized, num_recycles=int(num_recycles))
                pdb_list = self._model.output_to_pdb(outputs)
            pdb_text = pdb_list[0] if pdb_list else ""
            if self.device == "cuda":
                torch.cuda.empty_cache()
            if pdb_text and "ATOM" in pdb_text:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(pdb_text, encoding="utf-8")
                return pdb_text, f"ESMFold Local ({self.device.upper()}, cacheado)", cache_file
            return None, "ESMFold local no produjo registros ATOM válidos.", None
        except Exception as exc:
            if self.device == "cuda" and torch is not None:
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    logger.debug("torch.cuda.empty_cache() failed after ESMFold error", exc_info=True)
            return None, f"Error en inferencia ESMFold local ({type(exc).__name__}: {exc})", None


_DEFAULT_LOCAL_ESMFOLD_ENGINE: Optional[LocalESMFoldEngine] = None


def get_default_local_esmfold_engine(
    model_id: str = DEFAULT_LOCAL_ESMFOLD_ID,
    prefer_cuda: bool = True,
) -> LocalESMFoldEngine:
    """Devuelve el singleton reutilizable de `LocalESMFoldEngine`."""
    global _DEFAULT_LOCAL_ESMFOLD_ENGINE
    if _DEFAULT_LOCAL_ESMFOLD_ENGINE is None or _DEFAULT_LOCAL_ESMFOLD_ENGINE.model_id != model_id:
        _DEFAULT_LOCAL_ESMFOLD_ENGINE = LocalESMFoldEngine(
            model_id=model_id, prefer_cuda=prefer_cuda
        )
    return _DEFAULT_LOCAL_ESMFOLD_ENGINE


def predict_structure_3d(
    record: PeptideRecord,
    backend: str = "auto",
    cache_dir: Path = DEFAULT_3D_CACHE_DIR,
    allow_network: bool = True,
    uploaded_pdb_text: Optional[str] = None,
    uploaded_source_label: str = "Uploaded_PDB_PEPFOLD4",
    local_engine: Optional[LocalESMFoldEngine] = None,
    allow_local_esmfold: bool = False,
    fetch_fn: Optional[Callable[..., Tuple[Optional[str], str, Optional[Path]]]] = None,
) -> Structure3DReport:
    """Ejecuta validación estructural 3D bajo demanda para un `PeptideRecord`."""
    nnaas = record.chem_info.non_natural_positions or {}
    if uploaded_pdb_text and "ATOM" in uploaded_pdb_text:
        return analyze_pdb_structure(
            pdb_text=uploaded_pdb_text,
            sequence=record.canonical_sequence,
            peptide_id=record.id,
            peptide_name=record.name,
            source_backend=uploaded_source_label,
            is_fallback=False,
            non_natural_positions=nnaas,
        )

    req = backend.strip().lower()
    failure_notes: List[str] = []

    if req == "esmfold_local" or (req == "auto" and (local_engine is not None or allow_local_esmfold)):
        eng = local_engine or get_default_local_esmfold_engine()
        pdb_text, status_msg, cpath = eng.fold_sequence(
            record.canonical_sequence, cache_dir=cache_dir
        )
        if pdb_text:
            return analyze_pdb_structure(
                pdb_text=pdb_text,
                sequence=record.canonical_sequence,
                peptide_id=record.id,
                peptide_name=record.name,
                source_backend=status_msg,
                is_fallback=False,
                non_natural_positions=nnaas,
                cache_path=str(cpath) if cpath else None,
            )
        failure_notes.append(status_msg)

    if req in ("auto", "esmfold") or (req == "esmfold_local" and allow_network):
        if fetch_fn is None:
            from src.structure_3d import fetch_esmfold_pdb as default_fetch_fn

            eff_fetch = default_fetch_fn
        else:
            eff_fetch = fetch_fn
        pdb_text, status_msg, cpath = eff_fetch(
            record.canonical_sequence,
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        if pdb_text:
            return analyze_pdb_structure(
                pdb_text=pdb_text,
                sequence=record.canonical_sequence,
                peptide_id=record.id,
                peptide_name=record.name,
                source_backend=f"ESMFold_API ({status_msg})",
                is_fallback=False,
                non_natural_positions=nnaas,
                cache_path=str(cpath) if cpath else None,
            )
        failure_notes.append(status_msg)

    fallback_pdb = build_idealized_alpha_helix_pdb(
        record.canonical_sequence, non_natural_positions=nnaas
    )
    rep = analyze_pdb_structure(
        pdb_text=fallback_pdb,
        sequence=record.canonical_sequence,
        peptide_id=record.id,
        peptide_name=record.name,
        source_backend="Idealized_AlphaHelix_3D_Fallback",
        is_fallback=True,
        non_natural_positions=nnaas,
    )
    if req in ("auto", "esmfold", "esmfold_local"):
        joined_err = " | ".join(failure_notes) if failure_notes else "sin respuesta"
        rep.warnings.insert(0, f"ESMFold no disponible ({joined_err}); se activó respaldo 3D idealizado.")
    return rep


def attach_structure_3d_to_record(
    record: PeptideRecord,
    report: Structure3DReport,
) -> PeptideRecord:
    """Sincroniza los descriptores geométricos 3D (`3D-HM`, hélice 3D, pLDDT) en `record.helical`."""
    record.helical.hydrophobic_moment_3d = float(report.hydrophobic_moment_3d)
    record.helical.helix_content_3d_pct = float(report.helix_content_3d_pct)
    record.helical.mean_plddt_3d = float(report.mean_plddt) if report.mean_plddt is not None else None
    record.helical.structure_3d_backend = str(report.source_backend)
    record.helical.structure_3d_is_fallback = bool(report.is_fallback)
    return record
