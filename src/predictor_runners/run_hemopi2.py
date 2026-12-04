"""
Runner headless para HemoPI 2.0 (raghavagps/hemopi2) en entorno sidecar sk131.

Ejecuta los extractores de características oficiales de `hemopi2`
(`composition_calculate.py` y `composition_calculate_hemopi2_2.py`) y evalúa
`hemopi2_ml_clf.sav` (clasificación hemolítica) y `HemoPI2_reg.sav`
(regresión cuantitativa HC50 en uM).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import re
import runpy
import site
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _locate_hemopi2_model_dir() -> Path:
    for sp in site.getsitepackages():
        cand = Path(sp) / "hemopi2" / "Model"
        if (cand / "hemopi2_ml_clf.sav").exists() and (cand / "HemoPI2_reg.sav").exists():
            return cand
    raise FileNotFoundError("Paquete hemopi2 o archivos .sav no encontrados en site-packages.")


def _read_fasta(path: Path) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    cur_id: str | None = None
    buf: List[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                items.append((cur_id, "".join(buf)))
            cur_id = line[1:].strip().split()[0]
            buf = []
        else:
            buf.append(line)
    if cur_id is not None:
        items.append((cur_id, "".join(buf)))
    return items


def _run_official_feature_script(script_path: Path, seq_file: Path, work_dir: Path, out_csv: Path) -> None:
    """Ejecuta el extractor oficial tolerando bloqueos de handles temporales en Windows."""
    orig_remove = os.remove
    orig_argv = list(sys.argv)

    def _safe_remove(target: Any, *args: Any, **kwargs: Any) -> None:
        try:
            orig_remove(target, *args, **kwargs)
        except PermissionError:
            gc.collect()
            try:
                orig_remove(target, *args, **kwargs)
            except PermissionError:
                pass
        except FileNotFoundError:
            pass

    os.remove = _safe_remove  # type: ignore[assignment]
    try:
        sys.argv = [str(script_path), str(seq_file), str(work_dir), str(out_csv)]
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = orig_argv
        os.remove = orig_remove  # type: ignore[assignment]


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner HemoPI 2.0 batch")
    parser.add_argument("--input", required=True, help="Archivo FASTA de entrada")
    parser.add_argument("--output", required=True, help="Archivo JSON de salida")
    args = parser.parse_args()

    model_dir = _locate_hemopi2_model_dir()
    records = _read_fasta(Path(args.input))

    valid_items: List[Tuple[str, str]] = []
    for _, raw_seq in records:
        clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", raw_seq.upper())
        # Regla oficial de hemopi2 lenchk(): trunca >40 aa a los primeros 40 residuos
        if len(clean) >= 5:
            valid_items.append((raw_seq.strip().upper(), clean[:40]))

    results: Dict[str, Dict[str, float]] = {}
    if valid_items:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_p = Path(td)
            clf_dir = td_p / "clf"
            reg_dir = td_p / "reg"
            clf_dir.mkdir(parents=True, exist_ok=True)
            reg_dir.mkdir(parents=True, exist_ok=True)

            seq_lines = "\n".join(clean for _, clean in valid_items) + "\n"
            seq_file_clf = clf_dir / "out_len"
            seq_file_reg = reg_dir / "out_len"
            seq_file_clf.write_text(seq_lines, encoding="utf-8")
            seq_file_reg.write_text(seq_lines, encoding="utf-8")

            clf_csv = clf_dir / "features_clf.csv"
            reg_csv = reg_dir / "features_reg.csv"

            _run_official_feature_script(model_dir / "composition_calculate.py", seq_file_clf, clf_dir, clf_csv)
            _run_official_feature_script(
                model_dir / "composition_calculate_hemopi2_2.py", seq_file_reg, reg_dir, reg_csv
            )

            with (model_dir / "hemopi2_ml_clf.sav").open("rb") as fh:
                clf_model = pickle.load(fh)
            with (model_dir / "HemoPI2_reg.sav").open("rb") as fh:
                reg_model = pickle.load(fh)

            X_clf = pd.read_csv(clf_csv)
            X_reg = pd.read_csv(reg_csv)

            hemo_probs = clf_model.predict_proba(X_clf)[:, 1]
            # Fórmula oficial hemopi2_regression.py: HC50 = exp(-y_pred)
            hc50_preds = np.exp(-np.asarray(reg_model.predict(X_reg), dtype=float))

            for idx, (raw_key, _) in enumerate(valid_items):
                h_prob = float(np.clip(float(hemo_probs[idx]), 0.01, 0.99))
                hc50 = float(np.clip(float(hc50_preds[idx]), 0.5, 2000.0))
                results[raw_key] = {
                    "hemo_prob": round(h_prob, 4),
                    "hc50_um": round(hc50, 3),
                }

    Path(args.output).write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
