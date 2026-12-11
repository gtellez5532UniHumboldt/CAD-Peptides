"""
Módulo de Validación Estructural 3D Top-K y Momento Hidrofóbico 3D (src/structure_3d.py).

Implementa la Fase 3 (Validación 3D bajo demanda para finalistas):
1. Conectores de plegamiento 3D:
   - API pública de ESMFold (`https://api.esmatlas.com/foldSequence/v1/pdb/`) con caché
     persistente en disco (`data/cache/structures_3d/`).
   - Importación directa de archivos `.pdb` generados externamente (PEP-FOLD4 sensible a
     pH/fuerza iónica, AlphaFold3, ColabFold o dinámicas moleculares).
   - Constructor local determinista de Hélice Alfa Idealizada 3D (`Idealized_AlphaHelix_3D_Fallback`)
     con átomos reales `N, CA, C, O, CB` y perturbación por Prolina (`P`), claramente etiquetado
     como modelo idealizado para uso offline sin suplantar jamás a ESMFold/PEP-FOLD4.
2. Análisis geométrico 3D real sobre cualquier PDB:
   - Momento Hidrofóbico 3D (`3D-HM`, vector de Reißer/Eisenberg sobre centroides de cadenas laterales).
   - Radio de Giro (`Rg`, Å) y Distancia Extremo-a-Extremo (`d_EE`, Å).
   - Contenido helicoidal alfa geométrico (%) a partir de distancias `CA(i)->CA(i+3)` y `CA(i)->CA(i+4)`.
   - Confianza media `pLDDT` extraída de los B-factors (normalizada automáticamente a escala 0–100).
   - Advertencias explícitas cuando el péptido contiene D-aminoácidos o NNAAs.
3. Visualización interactiva 3D:
   - Visor molecular `py3Dmol` embebible en Streamlit con flecha del vector `3D-HM`.
   - Gráfica 3D nativa en `Plotly` (100% offline, coloreada por hidrofobicidad o pLDDT).
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from src.descriptors_mod1 import EISENBERG_SCALE
from src.models import PeptideRecord

logger = logging.getLogger(__name__)

try:
    import httpx

    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

try:
    import py3Dmol  # type: ignore

    HAS_PY3DMOL = True
except ImportError:
    HAS_PY3DMOL = False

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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_3D_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "structures_3d"
DEFAULT_LOCAL_ESMFOLD_SAFETENSORS_DIR = PROJECT_ROOT / "data" / "models" / "esmfold_v1_safetensors"
ESMFOLD_API_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
DEFAULT_LOCAL_ESMFOLD_ID = "facebook/esmfold_v1"

AA1_TO_AA3: Dict[str, str] = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}
AA3_TO_AA1: Dict[str, str] = {v: k for k, v in AA1_TO_AA3.items()}

# Longitud efectiva del centroide de cadena lateral desde CA (Å) para el modelo idealizado offline
_SIDECHAIN_RADIAL_OFFSET_A: Dict[str, float] = {
    "G": 0.0,
    "A": 1.52,
    "V": 1.95,
    "I": 2.30,
    "L": 2.45,
    "M": 2.65,
    "F": 2.95,
    "Y": 3.10,
    "W": 3.35,
    "S": 1.85,
    "T": 1.95,
    "C": 2.05,
    "P": 1.80,
    "N": 2.35,
    "Q": 2.75,
    "D": 2.35,
    "E": 2.75,
    "K": 3.25,
    "R": 3.55,
    "H": 2.75,
}


@dataclass
class Structure3DReport:
    """Resultado completo de predicción/importación y análisis geométrico 3D de un péptido."""

    peptide_id: str
    peptide_name: str
    sequence: str
    source_backend: str
    is_fallback: bool
    pdb_text: str
    n_residues: int = 0
    mean_plddt: Optional[float] = None
    hydrophobic_moment_3d: float = 0.0
    mu_3d_vector: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_of_gyration_a: float = 0.0
    end_to_end_distance_a: float = 0.0
    helix_content_3d_pct: float = 0.0
    amphipathic_3d_ratio: float = 0.0
    warnings: List[str] = field(default_factory=list)
    cache_path: Optional[str] = None
    residue_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.peptide_id,
            "name": self.peptide_name,
            "length": self.n_residues,
            "source_backend": self.source_backend,
            "is_fallback": self.is_fallback,
            "mean_plddt": round(self.mean_plddt, 1) if self.mean_plddt is not None else None,
            "hydrophobic_moment_3d": round(self.hydrophobic_moment_3d, 3),
            "helix_content_3d_pct": round(self.helix_content_3d_pct, 1),
            "radius_of_gyration_a": round(self.radius_of_gyration_a, 2),
            "end_to_end_distance_a": round(self.end_to_end_distance_a, 2),
            "amphipathic_3d_ratio": round(self.amphipathic_3d_ratio, 2),
            "warnings": "; ".join(self.warnings) if self.warnings else "Ninguna",
        }


def _clean_seq(seq: str) -> str:
    return "".join(ch for ch in (seq or "").strip().upper() if ch in AA1_TO_AA3)


def _format_pdb_atom(
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    x: float,
    y: float,
    z: float,
    bfactor: float,
    element: str,
) -> str:
    aname = f" {atom_name:<3}" if len(atom_name) < 4 else f"{atom_name:<4}"
    return (
        f"ATOM  {serial:5d} {aname} {res_name:>3} {chain_id:1}{res_seq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{bfactor:6.2f}          {element:>2}"
    )


def _apply_proline_kink(pt: np.ndarray, kink_angle: float, kink_origin: np.ndarray) -> np.ndarray:
    """Aplica rotación acumulativa en el plano XZ para modelar quiebres de Prolina."""
    if abs(kink_angle) < 1e-6:
        return pt
    rel = pt - kink_origin
    c_k, s_k = math.cos(kink_angle), math.sin(kink_angle)
    rot = np.array(
        [rel[0] * c_k + rel[2] * s_k, rel[1], -rel[0] * s_k + rel[2] * c_k],
        dtype=float,
    )
    return kink_origin + rot


def build_idealized_alpha_helix_pdb(
    sequence: str,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> str:
    """
    Construye un archivo PDB 3D determinista de hélice alfa idealizada (radio CA = 2.30 Å,
    paso = 1.50 Å/residuo, giro = 100°/residuo) con átomos reales N, CA, C, O y CB radial.
    Introduce un quiebre geométrico realista (~22°) cuando existe Prolina interna (`P`).
    """
    seq = _clean_seq(sequence)
    if not seq:
        return ""

    nnaas = non_natural_positions or {}
    lines: List[str] = [
        "HEADER    IDEALIZED ALPHA-HELIX 3D MODEL (OFFLINE FALLBACK)",
        "REMARK   1 GENERATED BY PEPDESIGN-ALPHA DETERMINISTIC 3D HELIX BUILDER",
        "REMARK   2 NOT AN ESMFOLD OR PEP-FOLD4 DE NOVO FOLDING PREDICTION",
    ]

    r_ca = 2.30
    rise = 1.50
    twist_rad = math.radians(100.0)
    kink_angle = 0.0
    kink_origin = np.zeros(3, dtype=float)

    serial = 1
    for i, aa in enumerate(seq):
        res_seq = i + 1
        res_name = AA1_TO_AA3.get(aa, "ALA")
        theta = i * twist_rad
        # Coordenadas locales en eje Z helicoidal
        ca_local = np.array([r_ca * math.cos(theta), r_ca * math.sin(theta), i * rise], dtype=float)

        # Quiebre ligero ante Prolina interna (pos > 2 y < L-1)
        if aa == "P" and 2 < res_seq < len(seq):
            kink_angle += math.radians(22.0)
            kink_origin = ca_local.copy()

        ca = _apply_proline_kink(ca_local, kink_angle, kink_origin)
        radial = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=float)
        tangent = np.array([-math.sin(theta), math.cos(theta), 0.45], dtype=float)
        tangent /= float(np.linalg.norm(tangent))

        n_pt = _apply_proline_kink(ca_local - 1.25 * tangent - 0.35 * radial, kink_angle, kink_origin)
        c_pt = _apply_proline_kink(ca_local + 1.25 * tangent - 0.30 * radial, kink_angle, kink_origin)
        o_pt = _apply_proline_kink(
            ca_local + 1.55 * tangent + 0.55 * np.array([0.0, 0.0, 1.0]) + 0.45 * radial,
            kink_angle,
            kink_origin,
        )

        # B-factor = 0.0 en modelo idealizado (sin pLDDT simulado)
        bf = 0.0
        lines.append(_format_pdb_atom(serial, "N", res_name, "A", res_seq, n_pt[0], n_pt[1], n_pt[2], bf, "N"))
        serial += 1
        lines.append(_format_pdb_atom(serial, "CA", res_name, "A", res_seq, ca[0], ca[1], ca[2], bf, "C"))
        serial += 1
        lines.append(_format_pdb_atom(serial, "C", res_name, "A", res_seq, c_pt[0], c_pt[1], c_pt[2], bf, "C"))
        serial += 1
        lines.append(_format_pdb_atom(serial, "O", res_name, "A", res_seq, o_pt[0], o_pt[1], o_pt[2], bf, "O"))
        serial += 1

        # Añadir CB para todo residuo distinto de Glicina (o invertido ligeramente si es D-aa)
        if aa != "G":
            cb_dist = _SIDECHAIN_RADIAL_OFFSET_A.get(aa, 1.54)
            is_d_aa = str(nnaas.get(res_seq, "")).startswith("d") and len(str(nnaas.get(res_seq, ""))) == 2
            z_bias = -0.35 if is_d_aa else 0.15
            cb_local = ca_local + cb_dist * radial + np.array([0.0, 0.0, z_bias], dtype=float)
            cb = _apply_proline_kink(cb_local, kink_angle, kink_origin)
            lines.append(_format_pdb_atom(serial, "CB", res_name, "A", res_seq, cb[0], cb[1], cb[2], bf, "C"))
            serial += 1

    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def fetch_esmfold_pdb(
    sequence: str,
    cache_dir: Path = DEFAULT_3D_CACHE_DIR,
    timeout_s: float = 25.0,
    allow_network: bool = True,
) -> Tuple[Optional[str], str, Optional[Path]]:
    """
    Consulta la API pública de ESMFold (`api.esmatlas.com`) con caché local en disco.
    Devuelve `(pdb_text, status_message, cache_file_path)`.
    """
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
        except Exception:
            logger.debug("Corrupt or unreadable ESMFold cache file %s", cache_file, exc_info=True)

    if not allow_network or not HAS_HTTPX:
        msg = "Red deshabilitada o httpx no instalado."
        return None, msg, None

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


class LocalESMFoldEngine:
    """
    Motor local de plegamiento de novo `facebook/esmfold_v1` vía HuggingFace `transformers`
    (`EsmForProteinFolding`) acelerado en GPU CUDA (fp16 en backbone ESM + trunk fp32 con
    chunking para operar holgadamente en 11 GB VRAM) o respaldo CPU, con caché en disco.
    """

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
        """Prioriza el directorio local `safetensors` si existe para carga segura y rápida."""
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
                # Convertir backbone ESM a fp16 en CPU ANTES de mover a VRAM para evitar picos >10 GB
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
        """
        Pliega una secuencia peptídica localmente con `facebook/esmfold_v1` y guarda el PDB
        en `cache_dir` para reutilización instantánea en futuras consultas.
        """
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
            except Exception:
                logger.debug("Corrupt or unreadable local ESMFold cache %s", cache_file, exc_info=True)

        if not self._ensure_loaded():
            return None, f"No se pudo cargar ESMFold local ({self._load_error})", None

        try:
            tokenized = self._tokenizer(
                [seq], return_tensors="pt", add_special_tokens=False
            )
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
                except Exception:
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


def parse_pdb_residues(pdb_text: str) -> List[Dict[str, Any]]:
    """
    Parsea registros `ATOM` de un PDB estándar (primer modelo / primera cadena si hay varias)
    y extrae por residuo: posición, código 1-letra, coordenadas `CA`, centroide de cadena lateral
    (todos los átomos pesados no-backbone o `CA` para Gly) y `bfactor` (`pLDDT`).
    """
    if not pdb_text:
        return []

    residues_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    ordered_keys: List[Tuple[str, int]] = []
    first_chain: Optional[str] = None

    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL") and ordered_keys:
            break
        if not line.startswith("ATOM"):
            continue
        if len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip().upper()
        chain_id = line[21:22].strip() or "A"
        if first_chain is None:
            first_chain = chain_id
        elif chain_id != first_chain:
            continue
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError:
            continue
        bfactor = 0.0
        if len(line) >= 66:
            try:
                bfactor = float(line[60:66].strip())
            except ValueError:
                bfactor = 0.0

        key = (chain_id, res_seq)
        if key not in residues_map:
            aa1 = AA3_TO_AA1.get(res_name, "X")
            residues_map[key] = {
                "chain": chain_id,
                "res_seq": res_seq,
                "res_name": res_name,
                "aa": aa1,
                "ca": None,
                "sidechain_atoms": [],
                "all_atoms": [],
                "ca_bfactor": None,
                "bfactors": [],
            }
            ordered_keys.append(key)

        coord = np.array([x, y, z], dtype=float)
        entry = residues_map[key]
        entry["all_atoms"].append(coord)
        entry["bfactors"].append(bfactor)
        if atom_name == "CA":
            entry["ca"] = coord
            entry["ca_bfactor"] = bfactor
        elif atom_name not in ("N", "C", "O", "OXT") and not atom_name.startswith("H"):
            entry["sidechain_atoms"].append(coord)

    parsed: List[Dict[str, Any]] = []
    for idx, key in enumerate(ordered_keys):
        e = residues_map[key]
        ca = e["ca"] if e["ca"] is not None else np.mean(e["all_atoms"], axis=0)
        sc_centroid = (
            np.mean(e["sidechain_atoms"], axis=0)
            if e["sidechain_atoms"]
            else ca.copy()
        )
        bf = e["ca_bfactor"] if e["ca_bfactor"] is not None else float(np.mean(e["bfactors"]))
        aa = e["aa"]
        parsed.append(
            {
                "position": idx + 1,
                "res_seq": e["res_seq"],
                "aa": aa,
                "res_name": e["res_name"],
                "ca": np.asarray(ca, dtype=float),
                "centroid": np.asarray(sc_centroid, dtype=float),
                "bfactor": float(bf),
                "hydrophobicity": float(EISENBERG_SCALE.get(aa, 0.0)),
            }
        )
    return parsed


def _compute_geometric_helix_content(ca_coords: np.ndarray) -> float:
    """
    Estima el porcentaje de residuos en conformación de hélice alfa real directamente a partir
    de coordenadas `CA` sin requerir binario externo DSSP:
    En una hélice alfa estándar, `d(CA_i, CA_{i+3}) ≈ 5.1 Å` (rango `[4.4, 5.9] Å`) y
    `d(CA_i, CA_{i+4}) ≈ 6.2 Å` (rango `[5.3, 6.9] Å`).
    """
    n = len(ca_coords)
    if n < 5:
        return 0.0

    helical_flags = np.zeros(n, dtype=bool)
    for i in range(n - 3):
        d13 = float(np.linalg.norm(ca_coords[i + 3] - ca_coords[i]))
        d14_ok = True
        if i + 4 < n:
            d14 = float(np.linalg.norm(ca_coords[i + 4] - ca_coords[i]))
            d14_ok = 5.2 <= d14 <= 7.0
        if 4.3 <= d13 <= 5.95 and d14_ok:
            helical_flags[i : min(n, i + 4)] = True

    return round(float(np.mean(helical_flags) * 100.0), 1)


def analyze_pdb_structure(
    pdb_text: str,
    sequence: str = "",
    peptide_id: str = "",
    peptide_name: str = "Peptide",
    source_backend: str = "Uploaded_PDB",
    is_fallback: bool = False,
    non_natural_positions: Optional[Dict[int, str]] = None,
    cache_path: Optional[str] = None,
) -> Structure3DReport:
    """
    Calcula los descriptores geométricos 3D reales (`3D-HM`, `Rg`, `d_EE`, `% hélice 3D`,
    `pLDDT`, razón anfipática 3D) a partir de una cadena PDB.
    """
    residues = parse_pdb_residues(pdb_text)
    if not residues:
        return Structure3DReport(
            peptide_id=peptide_id,
            peptide_name=peptide_name,
            sequence=_clean_seq(sequence),
            source_backend=source_backend,
            is_fallback=is_fallback,
            pdb_text=pdb_text,
            warnings=["No se encontraron registros ATOM válidos en el PDB."],
            cache_path=cache_path,
        )

    ca_coords = np.array([r["ca"] for r in residues], dtype=float)
    centroids = np.array([r["centroid"] for r in residues], dtype=float)
    hydro = np.array([r["hydrophobicity"] for r in residues], dtype=float)
    bfactors = np.array([r["bfactor"] for r in residues], dtype=float)

    n_res = len(residues)
    parsed_seq = "".join(r["aa"] for r in residues if r["aa"] != "X") or _clean_seq(sequence)

    # Radio de giro (Rg) y distancia extremo-a-extremo (d_EE)
    ca_center = np.mean(ca_coords, axis=0)
    rg = float(math.sqrt(float(np.mean(np.sum((ca_coords - ca_center) ** 2, axis=1)))))
    d_ee = float(np.linalg.norm(ca_coords[-1] - ca_coords[0])) if n_res >= 2 else 0.0

    # Eje principal (PC1) del esqueleto CA para calcular vectores radiales perpendiculares
    # (o vector radial desde el centro de masa si la cadena es globular/corta)
    centered_ca = ca_coords - ca_center
    axis_vec = None
    if n_res >= 4:
        try:
            _, svals, vt = np.linalg.svd(centered_ca, full_matrices=False)
            if svals[0] > 1.3 * (svals[1] + 1e-6):
                axis_vec = vt[0] / float(np.linalg.norm(vt[0]))
        except Exception:
            logger.debug("SVD principal-axis estimation failed; using radial centroid vectors", exc_info=True)
            axis_vec = None

    mu_vec = np.zeros(3, dtype=float)
    unit_radials = np.zeros((n_res, 3), dtype=float)
    for i in range(n_res):
        rel = centroids[i] - ca_center
        if axis_vec is not None:
            # Componente perpendicular al eje principal (captura la anfipaticidad radial real en 3D)
            proj = float(np.dot(rel, axis_vec)) * axis_vec
            rad = rel - proj
            if float(np.linalg.norm(rad)) < 1e-4:
                rad = centroids[i] - ca_coords[i]
        else:
            rad = rel
        norm_r = float(np.linalg.norm(rad))
        if norm_r > 1e-6:
            u = rad / norm_r
            unit_radials[i] = u
            mu_vec += hydro[i] * u

    mu_vec = mu_vec / float(n_res)
    hm_3d = float(np.linalg.norm(mu_vec))

    # Razón anfipática 3D: contraste de hidrofobicidad media entre hemisferio +mu_3D y -mu_3D
    amph_ratio = 0.0
    if hm_3d > 1e-6:
        mu_dir = mu_vec / hm_3d
        dots = unit_radials @ mu_dir
        pos_h = hydro[dots >= 0.0]
        neg_h = hydro[dots < 0.0]
        if pos_h.size > 0 and neg_h.size > 0:
            amph_ratio = float(np.mean(pos_h) - np.mean(neg_h))

    helix_3d_pct = _compute_geometric_helix_content(ca_coords)

    # Interpretar B-factors como pLDDT solo en modelos predictivos reales (no en fallback con 0.0)
    mean_plddt: Optional[float] = None
    if not is_fallback and float(np.max(bfactors)) > 0.0:
        raw_mean = float(np.mean(bfactors))
        # ESMFold a veces reporta pLDDT en [0, 1] y AlphaFold/PEP-FOLD4 en [0, 100]
        mean_plddt = round(raw_mean * 100.0 if raw_mean <= 1.05 else raw_mean, 1)

    warnings: List[str] = []
    if is_fallback:
        warnings.append(
            "Modelo geométrico idealizado de hélice alfa (respaldo offline; no es predicción de novo ESMFold/PEP-FOLD4)."
        )
    if non_natural_positions:
        warnings.append(
            f"Contiene {len(non_natural_positions)} posición(es) no canónica(s)/D-aa: ESMFold/PDB canónico solo modela L-aminoácidos estándar."
        )
    if mean_plddt is not None and mean_plddt < 65.0:
        warnings.append(f"Confianza estructural moderada/baja (pLDDT medio = {mean_plddt:.1f} < 65).")

    res_details = [
        {
            "position": r["position"],
            "res_seq": r["res_seq"],
            "aa": r["aa"],
            "x": round(float(r["ca"][0]), 3),
            "y": round(float(r["ca"][1]), 3),
            "z": round(float(r["ca"][2]), 3),
            "cx": round(float(r["centroid"][0]), 3),
            "cy": round(float(r["centroid"][1]), 3),
            "cz": round(float(r["centroid"][2]), 3),
            "hydrophobicity": round(float(r["hydrophobicity"]), 3),
            "raw_bfactor": round(float(r["bfactor"]), 4),
            "plddt": round(
                float(r["bfactor"] * 100.0 if (not is_fallback and 0.0 < r["bfactor"] <= 1.05) else r["bfactor"]),
                1,
            ),
        }
        for r in residues
    ]

    return Structure3DReport(
        peptide_id=peptide_id,
        peptide_name=peptide_name,
        sequence=parsed_seq,
        source_backend=source_backend,
        is_fallback=is_fallback,
        pdb_text=pdb_text,
        n_residues=n_res,
        mean_plddt=mean_plddt,
        hydrophobic_moment_3d=round(hm_3d, 3),
        mu_3d_vector=(round(float(mu_vec[0]), 4), round(float(mu_vec[1]), 4), round(float(mu_vec[2]), 4)),
        radius_of_gyration_a=round(rg, 2),
        end_to_end_distance_a=round(d_ee, 2),
        helix_content_3d_pct=helix_3d_pct,
        amphipathic_3d_ratio=round(amph_ratio, 3),
        warnings=warnings,
        cache_path=cache_path,
        residue_details=res_details,
    )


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
    """
    Ejecuta validación estructural 3D bajo demanda para un `PeptideRecord`:
      - `uploaded_pdb_text`: analiza directamente un `.pdb` subido por el usuario (PEP-FOLD4 / AF3).
      - `backend="esmfold_local"`: ejecuta `facebook/esmfold_v1` localmente en GPU CUDA/CPU
        (con caché en disco), y si falla degrada a ESMFold API (si `allow_network=True`) o al
        constructor idealizado 3D.
      - `backend="esmfold"` o `"auto"`: intenta ESMFold local si `local_engine` o
        `allow_local_esmfold=True`, luego `ESMFold API` (con caché local), y degrada
        explícitamente al constructor idealizado 3D si fallan.
      - `backend="idealized"`: genera el modelo geométrico idealizado 3D local sin red.
    """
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
        pdb_text, status_msg, cpath = fetch_esmfold_pdb(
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

    if req in ("auto", "esmfold", "esmfold_local"):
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
        joined_err = " | ".join(failure_notes) if failure_notes else "sin respuesta"
        rep.warnings.insert(0, f"ESMFold no disponible ({joined_err}); se activó respaldo 3D idealizado.")
        return rep

    fallback_pdb = build_idealized_alpha_helix_pdb(
        record.canonical_sequence, non_natural_positions=nnaas
    )
    return analyze_pdb_structure(
        pdb_text=fallback_pdb,
        sequence=record.canonical_sequence,
        peptide_id=record.id,
        peptide_name=record.name,
        source_backend="Idealized_AlphaHelix_3D_Fallback",
        is_fallback=True,
        non_natural_positions=nnaas,
    )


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


def build_3dmol_viewer_html(
    report: Structure3DReport,
    color_scheme: str = "hydrophobicity",
    width: int = 720,
    height: int = 440,
) -> str:
    """
    Genera el HTML interactivo de `py3Dmol` para renderizar en `streamlit.components.v1.html`,
    coloreado por hidrofobicidad de Eisenberg (cara apolar vs. polar) o pLDDT, e incluye
    la flecha del vector Momento Hidrofóbico 3D (`3D-HM`).
    """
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
                    "colorscheme": {
                        "prop": "b",
                        "gradient": "roygb",
                        "min": b_min,
                        "max": b_max,
                    }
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
                col = "#2563EB"  # Catiónico (azul)
            elif aa in ("D", "E"):
                col = "#DC2626"  # Aniónico (rojo)
            elif h_val >= 0.65:
                col = "#F59E0B"  # Apolar hidrofóbico (ámbar/dorado)
            elif h_val >= 0.0:
                col = "#FCD34D"  # Moderadamente hidrofóbico
            else:
                col = "#10B981"  # Polar neutro (esmeralda)
            view.setStyle(
                {"resi": int(res.get("res_seq", res["position"]))},
                {"cartoon": {"color": col}, "stick": {"radius": 0.16, "color": col}},
            )

    # Flecha 3D del vector momento hidrofóbico (desde centro de masa CA hacia la cara apolar)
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
    """
    Visualizador 3D nativo en Plotly (100% offline, sin CDN externo) que muestra la traza
    del esqueleto `CA`, centroides de cadenas laterales coloreados por hidrofobicidad o pLDDT
    y el vector 3D del Momento Hidrofóbico (`3D-HM`).
    """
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

    # Traza del esqueleto CA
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

    # Centroides de cadena lateral coloreados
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

    # Vector 3D-HM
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
