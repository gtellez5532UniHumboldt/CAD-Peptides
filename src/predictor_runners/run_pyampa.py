"""
Runner headless para PyAMPA (SysBioUAB/PyAMPA) en entorno sidecar sk122.

Replica exactamente la inferencia publicada en `PyAMPA/main.py` usando sus modelos
entrenados (`AMPValidate.pkl`, `activities_model.pkl`, `cpp_model.pkl`,
`hemolysis_model.pkl`, `tox_model.pkl`) y sus vectorizadores oficiales.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from _common import read_fasta

warnings.filterwarnings("ignore")


def _load_contained_pickle(root_dir: Path, filename: str) -> Any:
    resolved_root = Path(root_dir).resolve()
    target = (resolved_root / filename).resolve()
    if not target.is_relative_to(resolved_root) or not target.is_file():
        raise FileNotFoundError(f"Artefacto PyAMPA inválido o fuera de directorio permitido: {target}")
    with target.open("rb") as fh:
        return pickle.load(fh)


def _split_sequence(seq: str) -> str:
    return " ".join(seq[i : i + 2] for i in range(len(seq) - 1))


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner PyAMPA batch")
    parser.add_argument("--input", required=True, help="Archivo FASTA de entrada")
    parser.add_argument("--output", required=True, help="Archivo JSON de salida")
    parser.add_argument("--repo", required=True, help="Ruta al repo clonado SysBioUAB/PyAMPA")
    args = parser.parse_args()

    repo_dir = Path(args.repo)
    records = read_fasta(Path(args.input))

    valid_items: List[Tuple[str, str]] = []
    for _, raw_seq in records:
        clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", raw_seq.upper())
        if len(clean) >= 2:
            valid_items.append((raw_seq.strip().upper(), clean))

    results: Dict[str, Dict[str, Any]] = {}
    if valid_items:
        amp_model = _load_contained_pickle(repo_dir, "AMPValidate.pkl")
        amp_vec = _load_contained_pickle(repo_dir, "amp_validate_vectorizer.pkl")
        act_model = _load_contained_pickle(repo_dir, "activities_model.pkl")
        act_vec = _load_contained_pickle(repo_dir, "activities_vectorizer.pkl")
        label_enc = _load_contained_pickle(repo_dir, "label_encoder.pkl")
        hemo_model = _load_contained_pickle(repo_dir, "hemolysis_model.pkl")
        hemo_vec = _load_contained_pickle(repo_dir, "hemolysis_vectorizer.pkl")
        cpp_model = _load_contained_pickle(repo_dir, "cpp_model.pkl")
        cpp_vec = _load_contained_pickle(repo_dir, "cpp_vectorizer.pkl")
        tox_model = _load_contained_pickle(repo_dir, "tox_model.pkl")
        tox_vec = _load_contained_pickle(repo_dir, "tox_vectorizer.pkl")

        clean_seqs = [c for _, c in valid_items]
        split_seqs = [_split_sequence(s) for s in clean_seqs]

        amp_probs = amp_model.predict_proba(amp_vec.transform(split_seqs))[:, 1]
        hemo_probs = hemo_model.predict_proba(hemo_vec.transform(split_seqs))[:, 1]
        cpp_probs = cpp_model.predict_proba(cpp_vec.transform(split_seqs))[:, 1]
        tox_probs = tox_model.predict_proba(tox_vec.transform(split_seqs))[:, 1]

        # Predicción multicepa según main.py: agrega 'X' C-terminal y predice exp(log_MIC)
        amid_splits = [_split_sequence(s + "X") for s in clean_seqs]
        X_act = act_vec.transform(amid_splits)
        counts_df = pd.DataFrame(X_act.toarray(), columns=act_vec.get_feature_names_out())

        classes = [str(c) for c in label_enc.classes_]
        strain_mic_matrix: Dict[str, np.ndarray] = {}
        for b_idx, strain_name in enumerate(classes):
            counts_df["bacterium"] = b_idx
            log_pred = np.asarray(act_model.predict(counts_df), dtype=float)
            strain_mic_matrix[strain_name] = np.exp(log_pred)

        for idx, (raw_key, _) in enumerate(valid_items):
            strain_mics = {
                strain_name: round(float(strain_mic_matrix[strain_name][idx]), 3)
                for strain_name in classes
            }
            results[raw_key] = {
                "amp_prob": round(float(np.clip(float(amp_probs[idx]), 0.01, 0.99)), 4),
                "cpp_prob": round(float(np.clip(float(cpp_probs[idx]), 0.01, 0.99)), 4),
                "hemo_prob": round(float(np.clip(float(hemo_probs[idx]), 0.01, 0.99)), 4),
                "tox_prob": round(float(np.clip(float(tox_probs[idx]), 0.01, 0.99)), 4),
                "strain_mic": strain_mics,
            }

    Path(args.output).write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
