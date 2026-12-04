"""
Constantes canónicas compartidas en toda la tubería bioinformática de CAD-Peptides.
"""

from __future__ import annotations

from typing import Dict, Tuple

STANDARD_AAS: Tuple[str, ...] = (
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
)

CLEAN_AA_SET: frozenset[str] = frozenset(STANDARD_AAS)

AA_TO_IDX: Dict[str, int] = {aa: i for i, aa in enumerate(STANDARD_AAS)}
