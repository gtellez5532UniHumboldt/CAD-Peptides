"""
Runner headless para ToxinPred 3.0 (raghavagps/toxinpred3) en entorno sidecar.

Ejecuta el modo Python AAC+DPC (`-m 1 -d 2`) sobre un lote FASTA y devuelve JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner ToxinPred 3.0 batch")
    parser.add_argument("--input", required=True, help="Archivo FASTA de entrada")
    parser.add_argument("--output", required=True, help="Archivo JSON de salida")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    records = _read_fasta(in_path)

    py_dir = Path(sys.executable).resolve().parent
    cli_exe = next(
        (p for p in (py_dir / "toxinpred3.exe", py_dir / "toxinpred3") if p.exists()),
        None,
    )
    if cli_exe is None:
        raise FileNotFoundError(f"No se encontró binario toxinpred3 en {py_dir}")

    valid_records: List[Tuple[str, str]] = []
    id_to_raw: Dict[str, str] = {}
    for idx, (sid, seq) in enumerate(records):
        clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.upper())
        if len(clean) >= 2:
            tag = f"tp_{idx}"
            valid_records.append((tag, clean))
            id_to_raw[tag] = seq.strip().upper()

    results: Dict[str, Dict[str, float]] = {}
    if valid_records:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_tmp = td_p / "input.fa"
            csv_tmp = td_p / "output.csv"
            fa_tmp.write_text(
                "\n".join(f">{tag}\n{clean}" for tag, clean in valid_records) + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [str(cli_exe), "-i", str(fa_tmp), "-o", str(csv_tmp), "-m", "1", "-d", "2"],
                cwd=str(td_p),
                check=True,
                capture_output=True,
                text=True,
            )
            if csv_tmp.exists():
                with csv_tmp.open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        sid = str(row.get("ID", "")).strip()
                        raw_val = row.get("ML Score", row.get("ML_Score", row.get("Score", "")))
                        if sid in id_to_raw and str(raw_val).strip() != "":
                            prob = max(0.01, min(0.99, float(raw_val)))
                            results[id_to_raw[sid]] = {"tox_prob": round(prob, 4)}

    out_path.write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
