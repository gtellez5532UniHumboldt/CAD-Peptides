"""
Gestor de benchmarks curados de péptidos anticancerígenos (ACP) para entrenamiento
enriquecido y evaluación externa independiente (src/acp_benchmarks.py).

Fuentes curadas (licencias abiertas de investigación / MIT):
  - mACPpred 2.0 (nhattruongpham/mACPpred2): `Training.fasta` (2,352 péptidos) e
    `Independent.fasta` (3,370 péptidos — reservado exclusivamente como holdout).
  - AntiCP 2.0 (raghavagps/anticp2): `pos_train_main`, `neg_train_main` (AMPs no-ACP),
    `pos_train_alternate` y `neg_train_alternate` (péptidos generales no-ACP).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARKS_DIR = PROJECT_ROOT / "data" / "benchmarks"

_STD_AA_ONLY_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

BENCHMARK_SOURCES: Dict[str, str] = {
    "macppred2_train.fasta": "https://raw.githubusercontent.com/nhattruongpham/mACPpred2/main/data/Training.fasta",
    "macppred2_independent.fasta": "https://raw.githubusercontent.com/nhattruongpham/mACPpred2/main/data/Independent.fasta",
    "anticp2_pos_train_main.txt": "https://raw.githubusercontent.com/raghavagps/anticp2/master/datasets/pos_train_main",
    "anticp2_neg_train_main.txt": "https://raw.githubusercontent.com/raghavagps/anticp2/master/datasets/neg_train_main",
    "anticp2_pos_train_alternate.txt": "https://raw.githubusercontent.com/raghavagps/anticp2/master/datasets/pos_train_alternate",
    "anticp2_neg_train_alternate.txt": "https://raw.githubusercontent.com/raghavagps/anticp2/master/datasets/neg_train_alternate",
}

BENCHMARK_COLUMNS: Tuple[str, ...] = ("sequence", "is_acp", "is_amp", "is_tox", "hc50_um", "source")


def download_acp_benchmarks(
    dest_dir: Optional[Path] = None,
    timeout_sec: float = 30.0,
    force: bool = False,
) -> Dict[str, Path]:
    """Descarga los datasets curados de mACPpred2 y AntiCP2 a `data/benchmarks/`."""
    out_dir = Path(dest_dir) if dest_dir else DEFAULT_BENCHMARKS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for fname, url in BENCHMARK_SOURCES.items():
            target = out_dir / fname
            if target.exists() and target.stat().st_size > 0 and not force:
                paths[fname] = target
                continue
            resp = client.get(url)
            resp.raise_for_status()
            target.write_text(resp.text, encoding="utf-8")
            paths[fname] = target
    return paths


def _is_valid_benchmark_seq(seq: str) -> bool:
    return 5 <= len(seq) <= 60 and bool(_STD_AA_ONLY_RE.match(seq))


def _parse_fasta_labeled(path: Path, source_tag: str) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    records: List[Dict[str, object]] = []
    cur_header: Optional[str] = None
    buf: List[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_header is not None:
                seq = "".join(buf).upper()
                if _is_valid_benchmark_seq(seq):
                    is_acp = 1 if cur_header.lower().startswith("positive") else 0
                    records.append(
                        {
                            "sequence": seq,
                            "is_acp": is_acp,
                            "is_amp": None,
                            "is_tox": None,
                            "hc50_um": None,
                            "source": source_tag,
                        }
                    )
            cur_header = line[1:].strip()
            buf = []
        else:
            buf.append(line)
    if cur_header is not None:
        seq = "".join(buf).upper()
        if _is_valid_benchmark_seq(seq):
            is_acp = 1 if cur_header.lower().startswith("positive") else 0
            records.append(
                {
                    "sequence": seq,
                    "is_acp": is_acp,
                    "is_amp": None,
                    "is_tox": None,
                    "hc50_um": None,
                    "source": source_tag,
                }
            )
    return records


def _parse_line_seqs(
    path: Path,
    is_acp: int,
    is_amp: Optional[int],
    source_tag: str,
) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        seq = raw.strip().upper()
        if not seq or seq.startswith(">"):
            continue
        if _is_valid_benchmark_seq(seq):
            rows.append(
                {
                    "sequence": seq,
                    "is_acp": is_acp,
                    "is_amp": is_amp,
                    "is_tox": None,
                    "hc50_um": None,
                    "source": source_tag,
                }
            )
    return rows


def load_acp_benchmark_dataframes(
    dest_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga `(train_df, holdout_df)` desde `data/benchmarks/` preservando etiquetas
    exactas por cabeza (`None` en cabezas no etiquetadas) y eliminando del holdout
    cualquier secuencia presente en `train_df`.
    """
    base = Path(dest_dir) if dest_dir else DEFAULT_BENCHMARKS_DIR
    if not base.exists():
        empty = pd.DataFrame(columns=list(BENCHMARK_COLUMNS))
        return empty, empty.copy()

    train_candidates: List[Dict[str, object]] = []
    train_candidates.extend(_parse_fasta_labeled(base / "macppred2_train.fasta", "mACPpred2_Train"))
    train_candidates.extend(_parse_line_seqs(base / "anticp2_pos_train_main.txt", 1, None, "AntiCP2_Main_Pos"))
    # AntiCP2 Main Negatives = AMPs validados no anticancerígenos -> is_acp=0, is_amp=1
    train_candidates.extend(_parse_line_seqs(base / "anticp2_neg_train_main.txt", 0, 1, "AntiCP2_Main_Neg_AMP"))
    train_candidates.extend(_parse_line_seqs(base / "anticp2_pos_train_alternate.txt", 1, None, "AntiCP2_Alt_Pos"))
    train_candidates.extend(_parse_line_seqs(base / "anticp2_neg_train_alternate.txt", 0, 0, "AntiCP2_Alt_Neg"))

    dedup_train: Dict[str, Dict[str, object]] = {}
    for row in train_candidates:
        seq = str(row["sequence"])
        if seq not in dedup_train:
            dedup_train[seq] = row
        else:
            # Conservar is_amp si alguna fuente lo aporta (p. ej. AntiCP2 Main Neg)
            if dedup_train[seq]["is_amp"] is None and row["is_amp"] is not None:
                dedup_train[seq]["is_amp"] = row["is_amp"]

    train_df = pd.DataFrame(list(dedup_train.values()), columns=list(BENCHMARK_COLUMNS))
    train_seqs = set(dedup_train.keys())

    holdout_raw = _parse_fasta_labeled(base / "macppred2_independent.fasta", "mACPpred2_Independent")
    dedup_holdout: Dict[str, Dict[str, object]] = {}
    for row in holdout_raw:
        seq = str(row["sequence"])
        if seq in train_seqs or seq in dedup_holdout:
            continue
        dedup_holdout[seq] = row
    holdout_df = pd.DataFrame(list(dedup_holdout.values()), columns=list(BENCHMARK_COLUMNS))
    return train_df, holdout_df
