"""
Utilidades comunes para los runners headless de predictores sidecar.

Este módulo se importa directamente con `from _common import read_fasta` desde los
scripts ejecutados en entornos aislados (.predictors/*/Scripts/python.exe), donde
`sys.path[0]` apunta al directorio `src/predictor_runners/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    """Lee un archivo FASTA y devuelve una lista de pares `(seq_id, sequence)`."""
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
