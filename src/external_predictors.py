"""
Orquestador de predictores bioinformáticos reales instalados en entornos sidecar aislados
(`.predictors/`) para el Módulo 2 (src/external_predictors.py).

Cada herramienta publicada con versión histórica incompatible de scikit-learn u ONNX
se ejecuta en lotes (batch) mediante subprocesos aislados sobre su entorno virtual propio
sin contaminar el `.venv` principal de la aplicación.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.acp_mtl_predictor import is_mtl_acp_installed

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_PREDICTORS_ROOT = PROJECT_ROOT / ".predictors"
PREDICTORS_ROOT = _DEFAULT_PREDICTORS_ROOT
RUNNERS_DIR = Path(__file__).resolve().parent / "predictor_runners"

_STD_AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]")

# Caché en memoria por (conector, secuencia_canonica) para evitar re-invocar subprocesos
_PREDICTOR_CACHE: Dict[Tuple[str, str], Any] = {}

CONNECTOR_ORDER: Tuple[str, ...] = (
    "anticp2",
    "mtl_acp",
    "mlacp2",
    "xdeep_acpep",
    "acp_bc",
    "ennaact",
    "pyampa",
    "macrel",
    "ampeppy",
    "campr4",
    "dbaasp_pga",
    "toxinpred3",
    "hemopi2",
)

CONNECTOR_METADATA: Dict[str, Dict[str, Any]] = {
    "anticp2": {
        "name": "AntiCP 2.0",
        "upstream_repo": "raghavagps/anticp2 (PyPI anticp2)",
        "runtime_env": "CLI sistema (requiere Python <=3.7 / sklearn 0.21.3)",
        "has_external_adapter": True,
        "description": "AntiCP 2.0 (ACP: Extra-Trees sobre AAC/DPC + motivos MERCI)",
    },
    "mtl_acp": {
        "name": "MTL-Peptide ESM2-650M",
        "upstream_repo": "tuankg1028/MTL-Peptide-Classifier (MIT, HuggingFace)",
        "runtime_env": "GPU/CPU nativa (.venv PyTorch + ESM-2 650M)",
        "has_external_adapter": True,
        "description": "MTL-Peptide (ACP moderno: ESM-2 650M congelado + Transformer 4L + CNN)",
    },
    "mlacp2": {
        "name": "MLACP 2.0",
        "upstream_repo": "balalab-skku.org/mlacp2 (Web Server)",
        "runtime_env": "Solo Web Server oficial",
        "has_external_adapter": False,
        "description": "MLACP 2.0 (ACP: Meta-modelo de ensamble RF + SVM + CNN)",
    },
    "xdeep_acpep": {
        "name": "xDeep-AcPEP",
        "upstream_repo": "chen709847237/xDeep-AcPEP (Web Server / Py 3.6)",
        "runtime_env": "Solo Web Server / entorno legacy",
        "has_external_adapter": False,
        "description": "xDeep-AcPEP (ACP: CNN Multitarea e IC50 en 6 tejidos tumorales)",
    },
    "acp_bc": {
        "name": "ACP-BC",
        "upstream_repo": "shunmengfan/ACP-BC (Sin paquete/pesos públicos)",
        "runtime_env": "Sin distribución instalable",
        "has_external_adapter": False,
        "description": "ACP-BC (ACP: Fusión de canales Bi-LSTM + BERT + Química)",
    },
    "ennaact": {
        "name": "ENNAACT / ACPP",
        "upstream_repo": "Timmons & Hewage (Web Server / sin CLI)",
        "runtime_env": "Solo Web Server",
        "has_external_adapter": False,
        "description": "ENNAACT / ACPP (ACP: Clasificador neuronal anfipático/CTD)",
    },
    "pyampa": {
        "name": "PyAMPA",
        "upstream_repo": "SysBioUAB/PyAMPA (GitHub)",
        "runtime_env": "Sidecar .predictors/sk122 (sklearn 1.2.2)",
        "has_external_adapter": True,
        "description": "PyAMPA + Cavaco (AMP: RF 2-mers, CPP, 11 Cepas & Vida Media)",
    },
    "macrel": {
        "name": "Macrel 1.6.1",
        "upstream_repo": "BigDataBiology/macrel (PyPI macrel==1.6.1)",
        "runtime_env": "Sidecar .predictors/macrel (ONNX)",
        "has_external_adapter": True,
        "description": "Macrel (AMP: Random Forest ONNX sobre 22 descriptores baja tasa FP)",
    },
    "ampeppy": {
        "name": "amPEPpy 1.1.0",
        "upstream_repo": "tlawrence3/amPEPpy (GitHub + amPEP.model)",
        "runtime_env": "Sidecar .predictors/sk131 (sklearn 1.3.1)",
        "has_external_adapter": True,
        "description": "amPEPpy (AMP: Random Forest sobre descriptores CTD)",
    },
    "campr4": {
        "name": "CAMPr4",
        "upstream_repo": "camp.bicnirrh.res.in (Web Server)",
        "runtime_env": "Solo Web Server oficial",
        "has_external_adapter": False,
        "description": "CAMPr4 (AMP: Consenso multivariable RF + SVM + ANN)",
    },
    "dbaasp_pga": {
        "name": "DBAASP-PGA",
        "upstream_repo": "dbaasp.org (Web Server predictivo)",
        "runtime_env": "Solo Web Server oficial",
        "has_external_adapter": False,
        "description": "DBAASP-PGA (AMP: Algoritmo biofísico de propensión antibacteriana)",
    },
    "toxinpred3": {
        "name": "ToxinPred 3.0",
        "upstream_repo": "raghavagps/toxinpred3 (PyPI toxinpred3==1.4)",
        "runtime_env": "Sidecar .predictors/sk122 (sklearn 1.2.2)",
        "has_external_adapter": True,
        "description": "ToxinPred 3.0 (Toxicidad: Extra-Trees AAC/DPC)",
    },
    "hemopi2": {
        "name": "HemoPI 2.0",
        "upstream_repo": "raghavagps/hemopi2 (PyPI hemopi2==1.3)",
        "runtime_env": "Sidecar .predictors/sk131 (sklearn 1.3.1)",
        "has_external_adapter": True,
        "description": "HemoPI 2.0 (Hemólisis: Clasificación RF y Regresión HC50 µM)",
    },
}


def clear_external_predictor_cache() -> None:
    """Limpia la caché en memoria de predicciones de modelos externos."""
    _PREDICTOR_CACHE.clear()


def _sidecar_python(env_name: str, root: Optional[Path] = None) -> Optional[Path]:
    base = root or PREDICTORS_ROOT
    for cand in (base / env_name / "Scripts" / "python.exe", base / env_name / "bin" / "python"):
        if cand.exists():
            return cand
    return None


def _sidecar_exe(env_name: str, exe_name: str, root: Optional[Path] = None) -> Optional[Path]:
    base = root or PREDICTORS_ROOT
    for cand in (
        base / env_name / "Scripts" / f"{exe_name}.exe",
        base / env_name / "Scripts" / exe_name,
        base / env_name / "bin" / exe_name,
    ):
        if cand.exists():
            return cand
    return None


def _hemopi2_models_exist(root: Optional[Path] = None) -> bool:
    base = root or PREDICTORS_ROOT
    sp_roots = (
        base / "sk131" / "Lib" / "site-packages" / "hemopi2" / "Model",
        *(base / "sk131" / "lib").glob("python*/site-packages/hemopi2/Model"),
    )
    for model_dir in sp_roots:
        if (model_dir / "hemopi2_ml_clf.sav").exists() and (model_dir / "HemoPI2_reg.sav").exists():
            return True
    return False


def _detect_macrel(base: Path, resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    if _sidecar_exe("macrel", "macrel", base) or resolver("macrel"):
        return True, "Modelo Oficial Local (Macrel 1.6.1 ONNX)"
    return False, "Heurística QSAR Local (CLI/Sidecar no instalado)"


def _detect_ampeppy(base: Path, resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    exe = _sidecar_exe("sk131", "ampep", base) or resolver("ampep")
    model_path = base / "repos" / "amPEPpy" / "pretrained_models" / "amPEP.model"
    if exe and model_path.exists():
        return True, "Modelo Oficial Local (amPEPpy 1.1.0 RF-CTD)"
    return False, "Heurística QSAR Local (CLI/Sidecar no instalado)"


def _detect_pyampa(base: Path, _resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    py_exe = _sidecar_python("sk122", base)
    repo_dir = base / "repos" / "PyAMPA"
    runner = RUNNERS_DIR / "run_pyampa.py"
    if py_exe and (repo_dir / "AMPValidate.pkl").exists() and (repo_dir / "activities_model.pkl").exists() and runner.exists():
        return True, "Modelo Oficial Local (PyAMPA 5-RF + 11 Cepas)"
    return False, "Heurística QSAR Local (Sidecar PyAMPA no instalado)"


def _detect_toxinpred3(base: Path, resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    py_exe = _sidecar_python("sk122", base)
    tp_exe = _sidecar_exe("sk122", "toxinpred3", base)
    if py_exe and tp_exe and (RUNNERS_DIR / "run_toxinpred3.py").exists():
        return True, "Modelo Oficial Local (ToxinPred 3.0 Extra-Trees)"
    if resolver("toxinpred3"):
        return True, "CLI Externo (toxinpred3)"
    return False, "Heurística QSAR Local (CLI/Sidecar no instalado)"


def _detect_hemopi2(base: Path, _resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    if _sidecar_python("sk131", base) and _hemopi2_models_exist(base) and (RUNNERS_DIR / "run_hemopi2.py").exists():
        return True, "Modelo Oficial Local (HemoPI 2.0 Clf + Reg HC50)"
    return False, "Heurística QSAR Local (Sidecar HemoPI2 no instalado)"


def _detect_anticp2(_base: Path, resolver: Callable[[str], Optional[str]]) -> Tuple[bool, str]:
    if resolver("anticp2"):
        return True, "CLI Externo (anticp2)"
    return False, "Heurística QSAR Local (CLI no instalado)"


def _detect_mtl_acp(base: Path, root: Optional[Path]) -> Tuple[bool, str]:
    override_dir = (base / "mtl_peptide_classifier") if (root is not None or base != _DEFAULT_PREDICTORS_ROOT) else None
    if is_mtl_acp_installed(override_dir):
        return True, "Modelo Oficial Local (MTL-Peptide ESM2-650M)"
    return False, "Heurística QSAR Local (Pesos MTL-ESM2 no descargados)"


_CONNECTOR_DETECTORS: Dict[str, Callable[[Path, Callable[[str], Optional[str]]], Tuple[bool, str]]] = {
    "macrel": _detect_macrel,
    "ampeppy": _detect_ampeppy,
    "pyampa": _detect_pyampa,
    "toxinpred3": _detect_toxinpred3,
    "hemopi2": _detect_hemopi2,
    "anticp2": _detect_anticp2,
}


def _detect_connector_installed(
    key: str,
    root: Optional[Path] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[bool, str]:
    base = root or PREDICTORS_ROOT
    resolver = which_fn or shutil.which
    if key == "mtl_acp":
        return _detect_mtl_acp(base, root)
    detector = _CONNECTOR_DETECTORS.get(key)
    if detector is not None:
        return detector(base, resolver)
    return False, "Heurística QSAR Local (Sin adaptador local — Solo Web)"


def get_external_predictors_status(
    root: Optional[Path] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Devuelve el estado real de instalación y backend activo de los 12 conectores."""
    status: Dict[str, Dict[str, Any]] = {}
    for key in CONNECTOR_ORDER:
        meta = CONNECTOR_METADATA[key]
        installed, backend = _detect_connector_installed(key, root=root, which_fn=which_fn)
        status[key] = {
            "name": meta["name"],
            "has_external_adapter": bool(meta["has_external_adapter"]),
            "external_installed": bool(installed),
            "active_backend": backend,
            "is_heuristic_only": not bool(installed),
            "upstream_repo": meta["upstream_repo"],
            "runtime_env": meta["runtime_env"],
            "description": meta["description"],
        }
    return status


def _prepare_unique_sequences(sequences: Sequence[str]) -> List[Tuple[str, str]]:
    """Devuelve lista de pares `(raw_upper, clean_20aa)` deduplicados con mínimo 5 aa."""
    seen: set[str] = set()
    items: List[Tuple[str, str]] = []
    for raw in sequences:
        key = str(raw or "").strip().upper()
        if not key or key in seen:
            continue
        clean = _STD_AA_RE.sub("", key)
        if len(clean) >= 5:
            seen.add(key)
            items.append((key, clean))
    return items


def _clean_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


def run_macrel_batch(
    sequences: Sequence[str],
    timeout_sec: int = 90,
    use_cache: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, Dict[str, float]]:
    """Ejecuta `macrel peptides` sobre secuencias únicas y devuelve `{seq: {'amp_prob', 'hemo_prob'}}`."""
    base = root or PREDICTORS_ROOT
    items = _prepare_unique_sequences(sequences)
    if not items:
        return {}

    out: Dict[str, Dict[str, float]] = {}
    pending: List[Tuple[str, str]] = []
    for key, clean in items:
        c_key = ("macrel", clean)
        if use_cache and c_key in _PREDICTOR_CACHE:
            out[key] = dict(_PREDICTOR_CACHE[c_key])
        else:
            pending.append((key, clean))

    which_macrel = shutil.which("macrel")
    exe = _sidecar_exe("macrel", "macrel", base) or (Path(which_macrel) if which_macrel else None)
    if not pending or exe is None:
        return out

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_path = td_p / "input.fa"
            out_dir = td_p / "macrel_out"
            tag_to_keys: Dict[str, Tuple[str, str]] = {}
            fa_lines: List[str] = []
            for idx, (raw_key, clean) in enumerate(pending):
                tag = f"seq_{idx}"
                tag_to_keys[tag] = (raw_key, clean)
                fa_lines.append(f">{tag}\n{clean}")
            fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            subprocess.run(  # noqa: S603  # validated local sidecar executable, shell=False
                [str(exe), "peptides", "--fasta", str(fa_path), "--output", str(out_dir)],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_clean_subprocess_env(),
            )
            pred_gz = out_dir / "macrel.out.prediction.gz"
            if pred_gz.exists():
                with gzip.open(pred_gz, "rt", encoding="utf-8") as gz:
                    lines = [ln for ln in gz if ln.strip() and not ln.startswith("#")]
                for row in csv.DictReader(lines, delimiter="\t"):
                    tag = str(row.get("Access", "")).strip()
                    if tag in tag_to_keys:
                        raw_key, clean = tag_to_keys[tag]
                        amp_p = float(np.clip(float(row["AMP_probability"]), 0.01, 0.99))
                        hemo_p = float(np.clip(float(row["Hemolytic_probability"]), 0.01, 0.99))
                        payload = {"amp_prob": round(amp_p, 4), "hemo_prob": round(hemo_p, 4)}
                        out[raw_key] = payload
                        _PREDICTOR_CACHE[("macrel", clean)] = dict(payload)
    except Exception:
        logger.debug("Macrel sidecar batch failed; falling back gracefully", exc_info=True)
        return out
    return out


def run_ampeppy_batch(
    sequences: Sequence[str],
    timeout_sec: int = 90,
    use_cache: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, float]:
    """Ejecuta `ampep predict` usando el modelo RF CTD oficial de tlawrence3/amPEPpy."""
    base = root or PREDICTORS_ROOT
    items = _prepare_unique_sequences(sequences)
    if not items:
        return {}

    out: Dict[str, float] = {}
    pending: List[Tuple[str, str]] = []
    for key, clean in items:
        c_key = ("ampeppy", clean)
        if use_cache and c_key in _PREDICTOR_CACHE:
            out[key] = float(_PREDICTOR_CACHE[c_key])
        else:
            pending.append((key, clean))

    which_ampep = shutil.which("ampep")
    exe = _sidecar_exe("sk131", "ampep", base) or (Path(which_ampep) if which_ampep else None)
    model_path = base / "repos" / "amPEPpy" / "pretrained_models" / "amPEP.model"
    if not pending or exe is None or not model_path.exists():
        return out

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_path = td_p / "input.fa"
            tsv_path = td_p / "ampep_out.tsv"
            tag_to_keys: Dict[str, Tuple[str, str]] = {}
            fa_lines: List[str] = []
            for idx, (raw_key, clean) in enumerate(pending):
                tag = f"seq_{idx}"
                tag_to_keys[tag] = (raw_key, clean)
                fa_lines.append(f">{tag}\n{clean}")
            fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            subprocess.run(  # noqa: S603  # validated local sidecar executable, shell=False
                [str(exe), "predict", "-m", str(model_path), "-i", str(fa_path), "-o", str(tsv_path)],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_clean_subprocess_env(),
            )
            if tsv_path.exists():
                with tsv_path.open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh, delimiter="\t"):
                        tag = str(row.get("seq_id", "")).strip()
                        raw_p = row.get("probability_AMP", "")
                        if tag in tag_to_keys and str(raw_p).strip() != "":
                            raw_key, clean = tag_to_keys[tag]
                            prob = round(float(np.clip(float(raw_p), 0.01, 0.99)), 4)
                            out[raw_key] = prob
                            _PREDICTOR_CACHE[("ampeppy", clean)] = prob
    except Exception:
        logger.debug("amPEPpy sidecar batch failed; falling back gracefully", exc_info=True)
        return out
    return out


def run_toxinpred3_sidecar_batch(
    sequences: Sequence[str],
    timeout_sec: int = 90,
    use_cache: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, float]:
    """Ejecuta ToxinPred 3.0 en el sidecar `.predictors/sk122` mediante `run_toxinpred3.py`."""
    base = root or PREDICTORS_ROOT
    items = _prepare_unique_sequences(sequences)
    if not items:
        return {}

    out: Dict[str, float] = {}
    pending: List[Tuple[str, str]] = []
    for key, clean in items:
        c_key = ("toxinpred3", clean)
        if use_cache and c_key in _PREDICTOR_CACHE:
            out[key] = float(_PREDICTOR_CACHE[c_key])
        else:
            pending.append((key, clean))

    py_exe = _sidecar_python("sk122", base)
    tp_exe = _sidecar_exe("sk122", "toxinpred3", base)
    runner = RUNNERS_DIR / "run_toxinpred3.py"
    if not pending or py_exe is None or tp_exe is None or not runner.exists():
        return out

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_path = td_p / "input.fa"
            json_path = td_p / "output.json"
            clean_to_keys: Dict[str, List[str]] = {}
            fa_lines: List[str] = []
            for idx, (raw_key, clean) in enumerate(pending):
                clean_to_keys.setdefault(clean, []).append(raw_key)
                if len(clean_to_keys[clean]) == 1:
                    fa_lines.append(f">tp_{idx}\n{clean}")
            fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            subprocess.run(  # noqa: S603  # validated local sidecar runner, shell=False
                [str(py_exe), str(runner), "--input", str(fa_path), "--output", str(json_path)],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_clean_subprocess_env(),
            )
            if json_path.exists():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                for clean, vals in payload.items():
                    prob = float(np.clip(float(vals["tox_prob"]), 0.01, 0.99))
                    _PREDICTOR_CACHE[("toxinpred3", clean)] = prob
                    for raw_key in clean_to_keys.get(clean, [clean]):
                        out[raw_key] = prob
    except Exception:
        logger.debug("ToxinPred3 sidecar batch failed; falling back gracefully", exc_info=True)
        return out
    return out


def run_hemopi2_batch(
    sequences: Sequence[str],
    timeout_sec: int = 120,
    use_cache: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, Dict[str, float]]:
    """Ejecuta HemoPI 2.0 (clasificación + regresión HC50 µM) en `.predictors/sk131`."""
    base = root or PREDICTORS_ROOT
    items = _prepare_unique_sequences(sequences)
    if not items:
        return {}

    out: Dict[str, Dict[str, float]] = {}
    pending: List[Tuple[str, str]] = []
    for key, clean in items:
        c_key = ("hemopi2", clean)
        if use_cache and c_key in _PREDICTOR_CACHE:
            out[key] = dict(_PREDICTOR_CACHE[c_key])
        else:
            pending.append((key, clean))

    py_exe = _sidecar_python("sk131", base)
    runner = RUNNERS_DIR / "run_hemopi2.py"
    if not pending or py_exe is None or not _hemopi2_models_exist(base) or not runner.exists():
        return out

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_path = td_p / "input.fa"
            json_path = td_p / "output.json"
            clean_to_keys: Dict[str, List[str]] = {}
            fa_lines: List[str] = []
            for idx, (raw_key, clean) in enumerate(pending):
                clean_to_keys.setdefault(clean, []).append(raw_key)
                if len(clean_to_keys[clean]) == 1:
                    fa_lines.append(f">hp_{idx}\n{clean}")
            fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            subprocess.run(  # noqa: S603  # validated local sidecar runner, shell=False
                [str(py_exe), str(runner), "--input", str(fa_path), "--output", str(json_path)],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_clean_subprocess_env(),
            )
            if json_path.exists():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                for clean, vals in payload.items():
                    entry = {
                        "hemo_prob": round(float(np.clip(float(vals["hemo_prob"]), 0.01, 0.99)), 4),
                        "hc50_um": round(float(np.clip(float(vals["hc50_um"]), 0.5, 2000.0)), 3),
                    }
                    _PREDICTOR_CACHE[("hemopi2", clean)] = dict(entry)
                    for raw_key in clean_to_keys.get(clean, [clean]):
                        out[raw_key] = dict(entry)
    except Exception:
        logger.debug("HemoPI2 sidecar batch failed; falling back gracefully", exc_info=True)
        return out
    return out


def mic_um_to_strain_activity(mic_um: float) -> float:
    """Convierte MIC predicha en uM (menor = más activo) a puntaje normalizado en [0.05, 0.99]."""
    val = 1.0 / (1.0 + (max(0.05, float(mic_um)) / 8.0) ** 1.4)
    return round(float(np.clip(val, 0.05, 0.99)), 3)


def run_pyampa_batch(
    sequences: Sequence[str],
    timeout_sec: int = 90,
    use_cache: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Ejecuta PyAMPA (5 modelos RF + 11 cepas bacterianas) en `.predictors/sk122`."""
    base = root or PREDICTORS_ROOT
    items = _prepare_unique_sequences(sequences)
    if not items:
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    pending: List[Tuple[str, str]] = []
    for key, clean in items:
        c_key = ("pyampa", clean)
        if use_cache and c_key in _PREDICTOR_CACHE:
            out[key] = dict(_PREDICTOR_CACHE[c_key])
        else:
            pending.append((key, clean))

    py_exe = _sidecar_python("sk122", base)
    repo_dir = base / "repos" / "PyAMPA"
    runner = RUNNERS_DIR / "run_pyampa.py"
    if not pending or py_exe is None or not (repo_dir / "AMPValidate.pkl").exists() or not runner.exists():
        return out

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_path = td_p / "input.fa"
            json_path = td_p / "output.json"
            clean_to_keys: Dict[str, List[str]] = {}
            fa_lines: List[str] = []
            for idx, (raw_key, clean) in enumerate(pending):
                clean_to_keys.setdefault(clean, []).append(raw_key)
                if len(clean_to_keys[clean]) == 1:
                    fa_lines.append(f">pa_{idx}\n{clean}")
            fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            subprocess.run(  # noqa: S603  # validated local sidecar runner, shell=False
                [
                    str(py_exe),
                    str(runner),
                    "--input",
                    str(fa_path),
                    "--output",
                    str(json_path),
                    "--repo",
                    str(repo_dir),
                ],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_clean_subprocess_env(),
            )
            if json_path.exists():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                for clean, vals in payload.items():
                    strain_mic = {str(k): float(v) for k, v in vals.get("strain_mic", {}).items()}
                    strain_act = {k: mic_um_to_strain_activity(v) for k, v in strain_mic.items()}
                    entry = {
                        "amp_prob": round(float(np.clip(float(vals["amp_prob"]), 0.01, 0.99)), 4),
                        "cpp_prob": round(float(np.clip(float(vals["cpp_prob"]), 0.01, 0.99)), 4),
                        "hemo_prob": round(float(np.clip(float(vals["hemo_prob"]), 0.01, 0.99)), 4),
                        "tox_prob": round(float(np.clip(float(vals["tox_prob"]), 0.01, 0.99)), 4),
                        "strain_mic": strain_mic,
                        "strain_activities": strain_act,
                    }
                    _PREDICTOR_CACHE[("pyampa", clean)] = dict(entry)
                    for raw_key in clean_to_keys.get(clean, [clean]):
                        out[raw_key] = dict(entry)
    except Exception:
        logger.debug("PyAMPA sidecar batch failed; falling back gracefully", exc_info=True)
        return out
    return out
