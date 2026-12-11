"""
Instalador idempotente de entornos virtuales sidecar aislados (.predictors/)
para ejecutar localmente predictores bioinformáticos publicados con versiones
de scikit-learn / ONNX incompatibles con el .venv principal.

Uso:
    python scripts/setup_predictors.py
    python scripts/setup_predictors.py --verify-only
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import venv
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTORS_ROOT = PROJECT_ROOT / ".predictors"
REPOS_ROOT = PREDICTORS_ROOT / "repos"


def _venv_python(env_dir: Path) -> Path:
    """Devuelve la ruta al ejecutable Python dentro de un venv Windows o POSIX."""
    win_py = env_dir / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    posix_py = env_dir / "bin" / "python"
    if posix_py.exists():
        return posix_py
    return win_py


def _run(cmd: Sequence[str], cwd: Path | None = None) -> None:
    print(f"[setup_predictors] $ {' '.join(cmd)}", flush=True)
    subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)  # noqa: S603  # setup installer script


def _ensure_venv(env_dir: Path) -> Path:
    py_exe = _venv_python(env_dir)
    if not py_exe.exists():
        print(f"[setup_predictors] Creando venv sidecar: {env_dir}", flush=True)
        venv.create(str(env_dir), with_pip=True, clear=False)
        py_exe = _venv_python(env_dir)
        _run([str(py_exe), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    return py_exe


def _ensure_git_clone(url: str, dest: Path) -> Path:
    if (dest / ".git").exists():
        print(f"[setup_predictors] Repo ya presente: {dest}", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--depth", "1", url, str(dest)])
    return dest


def setup_all(verify_only: bool = False) -> None:
    PREDICTORS_ROOT.mkdir(parents=True, exist_ok=True)
    REPOS_ROOT.mkdir(parents=True, exist_ok=True)

    macrel_env = PREDICTORS_ROOT / "macrel"
    sk122_env = PREDICTORS_ROOT / "sk122"
    sk131_env = PREDICTORS_ROOT / "sk131"
    ampeppy_repo = REPOS_ROOT / "amPEPpy"
    pyampa_repo = REPOS_ROOT / "PyAMPA"

    if not verify_only:
        # 1. Macrel (ONNX + Pyrodigal)
        py_macrel = _ensure_venv(macrel_env)
        _run([str(py_macrel), "-m", "pip", "install", "macrel==1.6.1", "onnxruntime!=1.26.*"])

        # 2. Entorno scikit-learn 1.2.2 (ToxinPred 3.0 + PyAMPA)
        py_122 = _ensure_venv(sk122_env)
        _run([
            str(py_122),
            "-m",
            "pip",
            "install",
            "numpy==1.26.4",
            "pandas==2.2.3",
            "scikit-learn==1.2.2",
            "joblib",
            "biopython",
        ])
        _run([str(py_122), "-m", "pip", "install", "--no-deps", "toxinpred3==1.4"])
        _ensure_git_clone("https://github.com/SysBioUAB/PyAMPA.git", pyampa_repo)

        # 3. Entorno scikit-learn 1.3.1 (HemoPI 2.0 + amPEPpy)
        py_131 = _ensure_venv(sk131_env)
        _run([
            str(py_131),
            "-m",
            "pip",
            "install",
            "numpy==1.26.4",
            "pandas==2.2.3",
            "scikit-learn==1.3.1",
            "joblib",
            "biopython",
            "tqdm",
        ])
        _run([str(py_131), "-m", "pip", "install", "--no-deps", "hemopi2==1.3"])
        _ensure_git_clone("https://github.com/tlawrence3/amPEPpy.git", ampeppy_repo)
        _run([str(py_131), "-m", "pip", "install", "--no-deps", str(ampeppy_repo)])

    print("\n=== Verificación de archivos y ejecutables sidecar ===")
    checks = {
        "macrel_exe": macrel_env / "Scripts" / "macrel.exe",
        "sk122_python": _venv_python(sk122_env),
        "toxinpred3_exe": sk122_env / "Scripts" / "toxinpred3.exe",
        "pyampa_repo": pyampa_repo / "AMPValidate.pkl",
        "sk131_python": _venv_python(sk131_env),
        "ampep_exe": sk131_env / "Scripts" / "ampep.exe",
        "ampep_model": ampeppy_repo / "pretrained_models" / "amPEP.model",
    }
    for name, path in checks.items():
        print(f"  {name:16s}: {'OK' if path.exists() else 'MISSING'} -> {path}")

    if shutil.which("git") is None:
        print("WARN: git no está en PATH")


def main() -> int:
    parser = argparse.ArgumentParser(description="Configura entornos sidecar para predictores locales.")
    parser.add_argument("--verify-only", action="store_true", help="Solo verifica rutas existentes.")
    args = parser.parse_args()
    setup_all(verify_only=args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
