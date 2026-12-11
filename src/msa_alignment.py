"""
Alineamiento Global Múltiple (Estilo Clustal Omega) y Visualización RasMol (src/msa_alignment.py).

Implementa de forma 100% desacoplada de la interfaz gráfica:
1. Motor nativo progresivo global estilo Clustal (Apache-2.0 puro, 100% offline, Windows-nativo):
   - Matriz de distancias globales por pares mediante Biopython `PairwiseAligner` + `BLOSUM62`.
   - Árbol guía jerárquico `UPGMA` con ordenamiento óptimo de hojas (`scipy.cluster.hierarchy`).
   - Alineamiento progresivo perfil-perfil exacto con DP de Gotoh (penalizaciones afines de gap).
   - Refinamiento iterativo ligero (realineamiento secuencia-contra-perfil para corregir artefactos
     tempranos del árbol guía).
2. Conector opcional a binario local de Clustal Omega (`clustalo` en `PATH`) con degradación
   elegante hacia el motor nativo cuando no está instalado.
3. Métricas estándar Clustal:
   - Símbolos de consenso exactos (`*`, `:`, `.`, espacio) según grupos Gonnet PAM250.
   - Secuencia consenso, conservación por columna (entropía de Shannon invertida ponderada por gaps)
     y Matriz de Identidad por Pares (`PIM` — Percent Identity Matrix).
4. Visualización con la paleta canónica **RasMol (`amino`)** en HTML/CSS autocontenido offline
   (modo Completo y modo Diferencial respecto a secuencia de referencia, con badges por generación
   `Gen_#` / base de datos y marcaje sutil de modificaciones químicas D-aa/NNAAs), más gráficos
   interactivos en Plotly (Heatmap PIM y Perfil de Conservación) y exportación `.aln` / `.fasta` / `.csv`.
"""

from __future__ import annotations

import html
import logging
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, to_tree
from scipy.spatial.distance import squareform

from src.constants import AA_TO_IDX, STANDARD_AAS

logger = logging.getLogger(__name__)

GAP_IDX: int = 20

# Grupos oficiales de similitud Clustal (Gonnet PAM 250)
CLUSTAL_STRONG_GROUPS: Tuple[frozenset[str], ...] = tuple(
    frozenset(g)
    for g in ("STA", "NEQK", "NHQK", "NDEQ", "QHRK", "MILV", "MILF", "HY", "FYW")
)
CLUSTAL_WEAK_GROUPS: Tuple[frozenset[str], ...] = tuple(
    frozenset(g)
    for g in (
        "CSA",
        "ATV",
        "SAG",
        "STNK",
        "STPA",
        "SGND",
        "SNDEQK",
        "NDEQHK",
        "NEQHRK",
        "FVLIM",
        "HFY",
    )
)

# Esquema canónico de colores RasMol (amino — Roger Sayle / Jalview / PyMOL)
# Cada entrada: (hex_fondo, hex_texto_contraste, etiqueta_grupo)
RASMOL_AA_COLORS: Dict[str, Tuple[str, str, str]] = {
    "D": ("#E60A0A", "#FFFFFF", "Ácido (D, E)"),
    "E": ("#E60A0A", "#FFFFFF", "Ácido (D, E)"),
    "C": ("#E6E600", "#0F172A", "Azufre (C, M)"),
    "M": ("#E6E600", "#0F172A", "Azufre (C, M)"),
    "K": ("#145AFF", "#FFFFFF", "Básico (K, R)"),
    "R": ("#145AFF", "#FFFFFF", "Básico (K, R)"),
    "S": ("#FA9600", "#0F172A", "Hidroxilo Polar (S, T)"),
    "T": ("#FA9600", "#0F172A", "Hidroxilo Polar (S, T)"),
    "F": ("#3232AA", "#FFFFFF", "Aromático (F, Y)"),
    "Y": ("#3232AA", "#FFFFFF", "Aromático (F, Y)"),
    "N": ("#00DCDC", "#0F172A", "Amida Polar (N, Q)"),
    "Q": ("#00DCDC", "#0F172A", "Amida Polar (N, Q)"),
    "G": ("#EBEBEB", "#0F172A", "Glicina (G)"),
    "L": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "V": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "I": ("#0F820F", "#FFFFFF", "Alifático (L, V, I)"),
    "A": ("#C8C8C8", "#0F172A", "Alanina (A)"),
    "W": ("#B45AB4", "#FFFFFF", "Triptófano (W)"),
    "H": ("#8282D2", "#FFFFFF", "Histidina (H)"),
    "P": ("#DC9682", "#0F172A", "Prolina (P)"),
    "-": ("#1E293B", "#64748B", "Gap (-)"),
}

RASMOL_LEGEND_ITEMS: Tuple[Tuple[str, str, str], ...] = (
    ("D, E", "#E60A0A", "#FFFFFF"),
    ("K, R", "#145AFF", "#FFFFFF"),
    ("H", "#8282D2", "#FFFFFF"),
    ("L, V, I", "#0F820F", "#FFFFFF"),
    ("F, Y", "#3232AA", "#FFFFFF"),
    ("W", "#B45AB4", "#FFFFFF"),
    ("S, T", "#FA9600", "#0F172A"),
    ("N, Q", "#00DCDC", "#0F172A"),
    ("C, M", "#E6E600", "#0F172A"),
    ("A", "#C8C8C8", "#0F172A"),
    ("G", "#EBEBEB", "#0F172A"),
    ("P", "#DC9682", "#0F172A"),
)

MSA_BACKENDS: Dict[str, str] = {
    "progressive_blosum62": "Progresivo Global Nativo BLOSUM62 + UPGMA (100% Offline — Recomendado)",
    "clustalo_cli": "Clustal Omega Local (CLI `clustalo` en PATH — Respaldo automático al motor nativo)",
}


def _load_blosum62_20x20() -> np.ndarray:
    """Carga la matriz BLOSUM62 oficial de Biopython indexada exactamente en `STANDARD_AAS`."""
    raw = substitution_matrices.load("BLOSUM62")
    mat = np.zeros((20, 20), dtype=np.float64)
    for i, a in enumerate(STANDARD_AAS):
        for j, b in enumerate(STANDARD_AAS):
            mat[i, j] = float(raw[a, b])
    return mat


_BLOSUM62_20: np.ndarray = _load_blosum62_20x20()


@dataclass
class MSASequenceInput:
    """Entrada individual para el alineamiento global múltiple."""

    id: str
    name: str
    sequence: str
    group_label: str = "Gen_0"  # Ej. 'Gen_0', 'Gen_1', 'DBAASP', 'APD3', 'DRAMP'
    origin_type: str = "pool"  # 'pool' | 'database'
    non_natural_positions: Dict[int, str] = field(default_factory=dict)  # 1-based -> código NNAA/D-aa


@dataclass
class MSAResult:
    """Resultado estructurado de un alineamiento global múltiple estilo Clustal."""

    entries: List[MSASequenceInput]
    aligned_sequences: List[str]
    alignment_length: int
    consensus_sequence: str
    clustal_symbols: str
    column_conservation: List[float]
    column_gap_fraction: List[float]
    identity_matrix: np.ndarray  # (N, N) en porcentaje [0..100]
    leaf_order: List[int]
    backend_used: str
    clustal_aln_text: str
    aligned_fasta_text: str
    runtime_ms: float
    mean_pairwise_identity_pct: float
    n_fully_conserved_cols: int
    n_strongly_similar_cols: int
    n_weakly_similar_cols: int


def detect_clustalo_binary() -> Optional[str]:
    """Detecta si el ejecutable local `clustalo` / `clustalo.exe` está disponible en `PATH`."""
    return shutil.which("clustalo") or shutil.which("clustalo.exe")


def _clean_canonical_sequence(seq: str) -> str:
    """Normaliza a los 20 aminoácidos canónicos (reemplazando símbolos no estándar por 'A')."""
    cleaned = "".join(ch for ch in (seq or "").strip().upper() if ch.isalpha())
    return "".join(ch if ch in AA_TO_IDX else "A" for ch in cleaned)


def _pairwise_global_identity(seq_a: str, seq_b: str, aligner: PairwiseAligner) -> float:
    """Calcula la identidad fraccional global [0, 1] entre dos secuencias usando Needleman-Wunsch BLOSUM62."""
    if not seq_a or not seq_b:
        return 0.0
    if seq_a == seq_b:
        return 1.0
    aln = aligner.align(seq_a, seq_b)[0]
    # Recorrer bloques alineados para contar coincidencias exactas y longitud alineada
    aligned_a, aligned_b = aln.aligned
    matches = 0
    for (s1, e1), (s2, e2) in zip(aligned_a, aligned_b, strict=False):
        for ca, cb in zip(seq_a[s1:e1], seq_b[s2:e2], strict=False):
            if ca == cb:
                matches += 1
    aln_len = max(len(seq_a), len(seq_b), int(aln.shape[1]) if hasattr(aln, "shape") else len(seq_a))
    return float(matches) / float(max(aln_len, 1))


def _profile_composition_matrix(aligned_seqs: Sequence[str]) -> np.ndarray:
    """
    Convierte un perfil de M secuencias alineadas de longitud L en una matriz de frecuencias
    `(L, 21)`, donde 0..19 corresponden a `STANDARD_AAS` y 20 corresponde a gaps `'-'`.
    """
    n_seqs = len(aligned_seqs)
    if n_seqs == 0:
        return np.zeros((0, 21), dtype=np.float64)
    aln_len = len(aligned_seqs[0])
    comp = np.zeros((aln_len, 21), dtype=np.float64)
    inv_n = 1.0 / float(n_seqs)
    for seq in aligned_seqs:
        for col, ch in enumerate(seq):
            idx = AA_TO_IDX.get(ch, GAP_IDX)
            comp[col, idx] += inv_n
    return comp


def _align_two_profiles_gotoh(
    prof_a: List[str],
    prof_b: List[str],
    gap_open: float = -10.0,
    gap_extend: float = -1.0,
    internal_gap_pen: float = -1.0,
) -> Tuple[List[str], List[str]]:
    """
    Alineamiento global exacto perfil-perfil con programación dinámica de Gotoh
    (penalización afín de gaps) sobre puntuación promedio de pares BLOSUM62.
    """
    if not prof_a or not prof_b:
        return prof_a, prof_b

    la = len(prof_a[0])
    lb = len(prof_b[0])
    if la == 0:
        return ["-" * lb for _ in prof_a], list(prof_b)
    if lb == 0:
        return list(prof_a), ["-" * la for _ in prof_b]

    comp_a = _profile_composition_matrix(prof_a)  # (la, 21)
    comp_b = _profile_composition_matrix(prof_b)  # (lb, 21)

    # Matriz de puntuación de emparejamiento columna-columna (la, lb) en 1 operación vectorizada
    aa_a = comp_a[:, :20]
    aa_b = comp_b[:, :20]
    gap_a = comp_a[:, 20:21]
    gap_b = comp_b[:, 20:21]
    res_a = 1.0 - gap_a
    res_b = 1.0 - gap_b

    score_mat = (aa_a @ _BLOSUM62_20 @ aa_b.T) + internal_gap_pen * (
        (gap_a @ res_b.T) + (res_a @ gap_b.T)
    )

    # Penalización de inserción de columna de gaps ponderada por fracción no-gap del perfil
    col_open_a = gap_open * (1.0 - comp_a[:, 20])
    col_ext_a = gap_extend * (1.0 - comp_a[:, 20])
    col_open_b = gap_open * (1.0 - comp_b[:, 20])
    col_ext_b = gap_extend * (1.0 - comp_b[:, 20])

    neg_inf = -1e12
    M = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)
    Ix = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)  # Gap en B (avanza i en A)
    Iy = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)  # Gap en A (avanza j en B)

    # Punteros de traza: 0=M, 1=Ix, 2=Iy
    ptr_M = np.zeros((la + 1, lb + 1), dtype=np.int8)
    ptr_Ix = np.zeros((la + 1, lb + 1), dtype=np.int8)
    ptr_Iy = np.zeros((la + 1, lb + 1), dtype=np.int8)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        Ix[i, 0] = (col_open_a[i - 1] if i == 1 else Ix[i - 1, 0]) + col_ext_a[i - 1]
        ptr_Ix[i, 0] = 1
    for j in range(1, lb + 1):
        Iy[0, j] = (col_open_b[j - 1] if j == 1 else Iy[0, j - 1]) + col_ext_b[j - 1]
        ptr_Iy[0, j] = 2

    for i in range(1, la + 1):
        sc_row = score_mat[i - 1]
        oa = float(col_open_a[i - 1])
        ea = float(col_ext_a[i - 1])
        for j in range(1, lb + 1):
            ob = float(col_open_b[j - 1])
            eb = float(col_ext_b[j - 1])

            # Estado M (match/mismatch columna i-1 con j-1)
            v0 = M[i - 1, j - 1]
            v1 = Ix[i - 1, j - 1]
            v2 = Iy[i - 1, j - 1]
            if v0 >= v1 and v0 >= v2:
                M[i, j] = v0 + sc_row[j - 1]
                ptr_M[i, j] = 0
            elif v1 >= v2:
                M[i, j] = v1 + sc_row[j - 1]
                ptr_M[i, j] = 1
            else:
                M[i, j] = v2 + sc_row[j - 1]
                ptr_M[i, j] = 2

            # Estado Ix (gap en B, consume columna i-1 de A)
            x_from_m = M[i - 1, j] + oa + ea
            x_from_x = Ix[i - 1, j] + ea
            x_from_y = Iy[i - 1, j] + oa + ea
            if x_from_m >= x_from_x and x_from_m >= x_from_y:
                Ix[i, j] = x_from_m
                ptr_Ix[i, j] = 0
            elif x_from_x >= x_from_y:
                Ix[i, j] = x_from_x
                ptr_Ix[i, j] = 1
            else:
                Ix[i, j] = x_from_y
                ptr_Ix[i, j] = 2

            # Estado Iy (gap en A, consume columna j-1 de B)
            y_from_m = M[i, j - 1] + ob + eb
            y_from_y = Iy[i, j - 1] + eb
            y_from_x = Ix[i, j - 1] + ob + eb
            if y_from_m >= y_from_y and y_from_m >= y_from_x:
                Iy[i, j] = y_from_m
                ptr_Iy[i, j] = 0
            elif y_from_y >= y_from_x:
                Iy[i, j] = y_from_y
                ptr_Iy[i, j] = 2
            else:
                Iy[i, j] = y_from_x
                ptr_Iy[i, j] = 1

    # Elegir mejor estado terminal en (la, lb)
    end_vals = (M[la, lb], Ix[la, lb], Iy[la, lb])
    state = int(np.argmax(end_vals))

    ops: List[int] = []  # 0=match, 1=gap_in_B (consume A), 2=gap_in_A (consume B)
    i, j = la, lb
    while i > 0 or j > 0:
        if state == 0 and i > 0 and j > 0:
            prev = int(ptr_M[i, j])
            ops.append(0)
            i -= 1
            j -= 1
            state = prev
        elif state == 1 and i > 0:
            prev = int(ptr_Ix[i, j])
            ops.append(1)
            i -= 1
            state = prev
        elif state == 2 and j > 0:
            prev = int(ptr_Iy[i, j])
            ops.append(2)
            j -= 1
            state = prev
        elif i > 0:
            ops.append(1)
            i -= 1
            state = 1
        else:
            ops.append(2)
            j -= 1
            state = 2

    ops.reverse()

    out_a = [[] for _ in prof_a]
    out_b = [[] for _ in prof_b]
    ia = 0
    ib = 0
    for op in ops:
        if op == 0:
            for k, s in enumerate(prof_a):
                out_a[k].append(s[ia])
            for k, s in enumerate(prof_b):
                out_b[k].append(s[ib])
            ia += 1
            ib += 1
        elif op == 1:
            for k, s in enumerate(prof_a):
                out_a[k].append(s[ia])
            for k in range(len(prof_b)):
                out_b[k].append("-")
            ia += 1
        else:
            for k in range(len(prof_a)):
                out_a[k].append("-")
            for k, s in enumerate(prof_b):
                out_b[k].append(s[ib])
            ib += 1

    return ["".join(chars) for chars in out_a], ["".join(chars) for chars in out_b]


def _strip_all_gap_columns(seqs: List[str]) -> List[str]:
    if not seqs:
        return seqs
    keep = [c for c in range(len(seqs[0])) if any(s[c] != "-" for s in seqs)]
    return ["".join(s[c] for c in keep) for s in seqs]


def _sum_of_pairs_score(aligned_seqs: Sequence[str], gap_pen: float = -2.0) -> float:
    """Calcula el puntaje total Sum-of-Pairs BLOSUM62 para validar mejoras en refinamiento iterativo."""
    if len(aligned_seqs) < 2:
        return 0.0
    comp = _profile_composition_matrix(aligned_seqs)
    n = float(len(aligned_seqs))
    counts_aa = comp[:, :20] * n  # (L, 20)
    counts_gap = comp[:, 20] * n  # (L,)
    # Suma de pares de residuos: 0.5 * sum_c (cnt_c^T * M * cnt_c - sum_a cnt_{c,a} * M_{a,a})
    diag_m = np.diag(_BLOSUM62_20)
    quad = np.einsum("la,ab,lb->l", counts_aa, _BLOSUM62_20, counts_aa)
    self_term = counts_aa @ diag_m
    sp_aa = 0.5 * float(np.sum(quad - self_term))
    sp_gap = gap_pen * float(np.sum(counts_gap * (n - counts_gap)))
    return sp_aa + sp_gap


def _align_progressive_blosum62(
    sequences: Sequence[str],
    refine_iterations: int = 1,
) -> Tuple[List[str], List[int]]:
    """
    Alineamiento global múltiple progresivo (BLOSUM62 + árbol guía UPGMA + Gotoh perfil-perfil
    + refinamiento iterativo opcional). Retorna `(aligned_in_input_order, optimal_leaf_order)`.
    """
    n = len(sequences)
    if n == 0:
        return [], []
    if n == 1:
        return [sequences[0]], [0]

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    # 1. Matriz de distancias globales por pares
    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ident = _pairwise_global_identity(sequences[i], sequences[j], aligner)
            d = max(0.0, 1.0 - ident)
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    # 2. Árbol guía UPGMA + ordenamiento óptimo de hojas
    if n == 2:
        a_aln, b_aln = _align_two_profiles_gotoh([sequences[0]], [sequences[1]])
        return [a_aln[0], b_aln[0]], [0, 1]

    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    try:
        Z_opt = optimal_leaf_ordering(Z, condensed)
    except Exception:
        Z_opt = Z
    root_node, _ = to_tree(Z_opt, rd=True)
    leaf_order = [int(idx) for idx in root_node.pre_order(lambda x: x.id)]

    # 3. Alineamiento progresivo siguiendo el árbol guía de abajo hacia arriba
    def _align_subtree(node: Any) -> Tuple[List[int], List[str]]:
        if node.is_leaf():
            idx = int(node.id)
            return [idx], [sequences[idx]]
        left_ids, left_prof = _align_subtree(node.get_left())
        right_ids, right_prof = _align_subtree(node.get_right())
        aln_left, aln_right = _align_two_profiles_gotoh(left_prof, right_prof)
        return left_ids + right_ids, aln_left + aln_right

    ordered_ids, ordered_aligned = _align_subtree(root_node)
    aligned = [""] * n
    for orig_idx, aln_s in zip(ordered_ids, ordered_aligned, strict=False):
        aligned[orig_idx] = aln_s

    # 4. Refinamiento iterativo ligero (secuencia contra perfil del resto)
    if refine_iterations > 0 and n >= 3:
        best_score = _sum_of_pairs_score(aligned)
        for _ in range(refine_iterations):
            improved_round = False
            for k in leaf_order:
                single_seq = aligned[k].replace("-", "")
                others = _strip_all_gap_columns([aligned[i] for i in range(n) if i != k])
                new_single, new_others = _align_two_profiles_gotoh([single_seq], others)
                candidate = [""] * n
                candidate[k] = new_single[0]
                oi = 0
                for i in range(n):
                    if i != k:
                        candidate[i] = new_others[oi]
                        oi += 1
                cand_score = _sum_of_pairs_score(candidate)
                if cand_score > best_score + 1e-6:
                    aligned = candidate
                    best_score = cand_score
                    improved_round = True
            if not improved_round:
                break

    return _strip_all_gap_columns(aligned), leaf_order


def _run_clustalo_cli(
    sequences: Sequence[str],
    clustalo_path: str,
    timeout_sec: int = 30,
) -> Optional[List[str]]:
    """Ejecuta el binario local `clustalo` sobre un archivo temporal FASTA y devuelve secuencias alineadas."""
    if len(sequences) < 2:
        return list(sequences)
    try:
        with tempfile.TemporaryDirectory(prefix="cad_peptides_msa_") as tmpdir:
            in_fa = Path(tmpdir) / "input.fasta"
            out_fa = Path(tmpdir) / "aligned.fasta"
            fasta_lines = [f">seq_{i}\n{s}" for i, s in enumerate(sequences)]
            in_fa.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

            proc = subprocess.run(  # noqa: S603  # validated local clustalo binary, shell=False
                [clustalo_path, "-i", str(in_fa), "-o", str(out_fa), "--outfmt=fa", "--force", "--auto"],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_fa.exists():
                return None

            parsed: Dict[int, List[str]] = {}
            curr_idx: Optional[int] = None
            for line in out_fa.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">seq_"):
                    curr_idx = int(line[5:].split()[0])
                    parsed[curr_idx] = []
                elif curr_idx is not None:
                    parsed[curr_idx].append(line.upper())

            if len(parsed) != len(sequences):
                return None
            return ["".join(parsed[i]) for i in range(len(sequences))]
    except Exception:
        return None


def compute_clustal_conservation(
    aligned_seqs: Sequence[str],
) -> Tuple[str, str, List[float], List[float]]:
    """
    Calcula por columna del alineamiento:
      - `consensus_sequence`: residuo mayoritario (o `'-'` si la mayoría son gaps).
      - `clustal_symbols`: símbolo exacto Clustal (`*`, `:`, `.`, `' '`).
      - `column_conservation`: conservación normalizada `[0, 1]` = `(1 - gap_frac) * (1 - H / log2(20))`.
      - `column_gap_fraction`: fracción de gaps por columna `[0, 1]`.
    """
    if not aligned_seqs:
        return "", "", [], []

    n = len(aligned_seqs)
    aln_len = len(aligned_seqs[0])
    max_ent = math.log2(20.0)

    cons_chars: List[str] = []
    sym_chars: List[str] = []
    cons_scores: List[float] = []
    gap_fracs: List[float] = []

    for col in range(aln_len):
        col_chars = [s[col] for s in aligned_seqs]
        non_gaps = [c for c in col_chars if c != "-"]
        n_gaps = n - len(non_gaps)
        g_frac = float(n_gaps) / float(n)
        gap_fracs.append(round(g_frac, 4))

        if not non_gaps:
            cons_chars.append("-")
            sym_chars.append(" ")
            cons_scores.append(0.0)
            continue

        # Contar frecuencias sobre residuos no-gap
        counts: Dict[str, int] = {}
        for aa in non_gaps:
            counts[aa] = counts.get(aa, 0) + 1
        top_aa = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        cons_chars.append(top_aa if g_frac < 0.5 else "-")

        unique_aas = frozenset(counts.keys())
        # Símbolos Clustal oficiales (solo si no hay gaps en la columna)
        if n_gaps == 0:
            if len(unique_aas) == 1:
                sym = "*"
            elif any(unique_aas.issubset(grp) for grp in CLUSTAL_STRONG_GROUPS):
                sym = ":"
            elif any(unique_aas.issubset(grp) for grp in CLUSTAL_WEAK_GROUPS):
                sym = "."
            else:
                sym = " "
        else:
            sym = " "
        sym_chars.append(sym)

        # Entropía de Shannon invertida ponderada por ocupación (1 - g_frac)
        total_ng = float(len(non_gaps))
        entropy = 0.0
        for cnt in counts.values():
            p = float(cnt) / total_ng
            entropy -= p * math.log2(max(p, 1e-12))
        score = (1.0 - g_frac) * max(0.0, 1.0 - entropy / max_ent)
        cons_scores.append(round(float(np.clip(score, 0.0, 1.0)), 4))

    return "".join(cons_chars), "".join(sym_chars), cons_scores, gap_fracs


def compute_percent_identity_matrix(aligned_seqs: Sequence[str]) -> np.ndarray:
    """Calcula la Matriz de Identidad por Pares (`PIM`, % en [0..100]) a partir del alineamiento múltiple."""
    n = len(aligned_seqs)
    pim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        pim[i, i] = 100.0
        si = aligned_seqs[i]
        for j in range(i + 1, n):
            sj = aligned_seqs[j]
            matches = 0
            compared = 0
            for ca, cb in zip(si, sj, strict=False):
                if ca == "-" and cb == "-":
                    continue
                compared += 1
                if ca == cb:
                    matches += 1
            pct = (100.0 * matches / compared) if compared > 0 else 0.0
            pim[i, j] = round(pct, 2)
            pim[j, i] = round(pct, 2)
    return pim


def format_clustal_aln(
    entries: Sequence[MSASequenceInput],
    aligned_seqs: Sequence[str],
    clustal_symbols: str,
    backend_label: str = "CAD-Peptides BLOSUM62",
    block_width: int = 60,
) -> str:
    """Genera texto estándar en formato CLUSTAL W / Clustal Omega (`.aln`) en bloques de 60 columnas."""
    lines: List[str] = [f"CLUSTAL multiple sequence alignment ({backend_label})", ""]
    if not entries or not aligned_seqs:
        return "\n".join(lines)

    labels = [
        f"{e.name.replace(' ', '_')[:20]}|{e.group_label.replace(' ', '_')[:10]}"
        for e in entries
    ]
    pad_w = max(16, max(len(lbl) for lbl in labels) + 2)
    aln_len = len(aligned_seqs[0])
    cum_counts = [0] * len(entries)

    for start in range(0, aln_len, block_width):
        end = min(aln_len, start + block_width)
        for idx, (lbl, seq) in enumerate(zip(labels, aligned_seqs, strict=False)):
            chunk = seq[start:end]
            cum_counts[idx] += sum(1 for c in chunk if c != "-")
            lines.append(f"{lbl.ljust(pad_w)}{chunk}  {cum_counts[idx]}")
        lines.append(f"{' ' * pad_w}{clustal_symbols[start:end]}")
        lines.append("")

    return "\n".join(lines)


def format_aligned_fasta(
    entries: Sequence[MSASequenceInput],
    aligned_seqs: Sequence[str],
) -> str:
    """Exporta el alineamiento múltiple en formato Aligned FASTA (`.fasta`)."""
    blocks: List[str] = []
    for e, seq in zip(entries, aligned_seqs, strict=False):
        header = f">{e.name} | {e.group_label} | {e.origin_type}"
        blocks.append(f"{header}\n{seq}")
    return "\n".join(blocks) + ("\n" if blocks else "")


def run_global_msa(
    entries: Sequence[MSASequenceInput],
    backend: str = "progressive_blosum62",
    order_by_guide_tree: bool = True,
    refine_iterations: int = 1,
) -> MSAResult:
    """
    Ejecuta el alineamiento global múltiple sobre las secuencias provistas (Pool + Bases de Datos).
    - `backend='progressive_blosum62'`: motor progresivo global BLOSUM62 + UPGMA (100% offline).
    - `backend='clustalo_cli'`: usa binario local `clustalo` si está en `PATH`; si no, degrada al motor nativo.
    """
    t0 = time.perf_counter()
    clean_entries: List[MSASequenceInput] = []
    clean_seqs: List[str] = []
    for item in entries:
        cseq = _clean_canonical_sequence(item.sequence)
        if not cseq:
            continue
        clean_entries.append(
            MSASequenceInput(
                id=item.id,
                name=item.name,
                sequence=cseq,
                group_label=item.group_label,
                origin_type=item.origin_type,
                non_natural_positions=dict(item.non_natural_positions or {}),
            )
        )
        clean_seqs.append(cseq)

    n = len(clean_entries)
    if n == 0:
        return MSAResult(
            entries=[],
            aligned_sequences=[],
            alignment_length=0,
            consensus_sequence="",
            clustal_symbols="",
            column_conservation=[],
            column_gap_fraction=[],
            identity_matrix=np.zeros((0, 0), dtype=np.float64),
            leaf_order=[],
            backend_used="Empty",
            clustal_aln_text="",
            aligned_fasta_text="",
            runtime_ms=0.0,
            mean_pairwise_identity_pct=0.0,
            n_fully_conserved_cols=0,
            n_strongly_similar_cols=0,
            n_weakly_similar_cols=0,
        )

    req = (backend or "progressive_blosum62").strip().lower()
    aligned_raw: Optional[List[str]] = None
    backend_used = "Progresivo Global Nativo BLOSUM62 + UPGMA (Offline)"
    leaf_order = list(range(n))

    if req == "clustalo_cli":
        clustalo_bin = detect_clustalo_binary()
        if clustalo_bin:
            aligned_raw = _run_clustalo_cli(clean_seqs, clustalo_bin)
            if aligned_raw is not None:
                backend_used = f"Clustal Omega CLI Local ({Path(clustalo_bin).name})"
        if aligned_raw is None:
            backend_used = "Progresivo Global Nativo BLOSUM62 + UPGMA (Fallback: clustalo no instalado)"

    if aligned_raw is None:
        aligned_raw, leaf_order = _align_progressive_blosum62(
            clean_seqs, refine_iterations=refine_iterations
        )
    elif n >= 3 and order_by_guide_tree:
        # Ordenar también resultados de clustalo por similitud UPGMA para visualizaciones agrupadas
        pim_tmp = compute_percent_identity_matrix(aligned_raw)
        d_tmp = np.clip(1.0 - pim_tmp / 100.0, 0.0, 1.0)
        np.fill_diagonal(d_tmp, 0.0)
        cond = squareform(d_tmp, checks=False)
        Z = linkage(cond, method="average")
        try:
            Z = optimal_leaf_ordering(Z, cond)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            logger.debug("optimal_leaf_ordering fallback skipped: %s", exc)
        root, _ = to_tree(Z, rd=True)
        leaf_order = [int(i) for i in root.pre_order(lambda x: x.id)]

    if order_by_guide_tree and len(leaf_order) == n:
        ordered_entries = [clean_entries[i] for i in leaf_order]
        ordered_aligned = [aligned_raw[i] for i in leaf_order]
    else:
        ordered_entries = clean_entries
        ordered_aligned = aligned_raw
        leaf_order = list(range(n))

    consensus_seq, clustal_syms, col_cons, col_gaps = compute_clustal_conservation(ordered_aligned)
    pim = compute_percent_identity_matrix(ordered_aligned)

    if n >= 2:
        triu_vals = pim[np.triu_indices(n, k=1)]
        mean_id = round(float(np.mean(triu_vals)), 2) if len(triu_vals) > 0 else 100.0
    else:
        mean_id = 100.0

    aln_text = format_clustal_aln(ordered_entries, ordered_aligned, clustal_syms, backend_label=backend_used)
    fa_text = format_aligned_fasta(ordered_entries, ordered_aligned)
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return MSAResult(
        entries=ordered_entries,
        aligned_sequences=ordered_aligned,
        alignment_length=len(ordered_aligned[0]) if ordered_aligned else 0,
        consensus_sequence=consensus_seq,
        clustal_symbols=clustal_syms,
        column_conservation=col_cons,
        column_gap_fraction=col_gaps,
        identity_matrix=pim,
        leaf_order=leaf_order,
        backend_used=backend_used,
        clustal_aln_text=aln_text,
        aligned_fasta_text=fa_text,
        runtime_ms=runtime_ms,
        mean_pairwise_identity_pct=mean_id,
        n_fully_conserved_cols=clustal_syms.count("*"),
        n_strongly_similar_cols=clustal_syms.count(":"),
        n_weakly_similar_cols=clustal_syms.count("."),
    )


def _badge_style_for_group(origin_type: str, group_label: str) -> Tuple[str, str]:
    """Asigna color distintivo de badge para distinguir generaciones del Pool vs. bases de datos."""
    if origin_type == "pool":
        palette_pool = {
            "Gen_0": ("#0284C7", "#FFFFFF"),
            "Gen_1": ("#059669", "#FFFFFF"),
            "Gen_2": ("#7C3AED", "#FFFFFF"),
            "Gen_3": ("#D97706", "#FFFFFF"),
        }
        return palette_pool.get(group_label, ("#0D9488", "#FFFFFF"))
    palette_db = {
        "DBAASP": ("#334155", "#E2E8F0"),
        "DRAMP": ("#475569", "#F8FAFC"),
        "APD3": ("#3F3F46", "#F4F4F5"),
        "CancerPPD": ("#581C87", "#F3E8FF"),
        "CAMPr4": ("#1E3A8A", "#DBEAFE"),
    }
    return palette_db.get(group_label, ("#334155", "#E2E8F0"))


def render_rasmol_alignment_html(
    result: MSAResult,
    mode: str = "full",
    reference_idx: int = 0,
    show_legend: bool = True,
) -> str:
    """
    Genera un visor HTML/CSS autocontenido 100% offline del alineamiento múltiple con la paleta
    canónica **RasMol (`amino`)**:
      - `mode='full'`: colorea todos los residuos según RasMol.
      - `mode='diff'`: resalta en color RasMol los residuos que difieren respecto a la secuencia de
        referencia (`reference_idx`) y atenúa los residuos idénticos para inspección rápida de mutaciones.
      - Incluye regla de posiciones, badges de generación/DB, marcaje dorado de D-aa/NNAAs,
        fila de consenso Clustal (`*`, `:`, `.`), secuencia consenso, barras de conservación y leyenda.
    """
    if not result.entries or not result.aligned_sequences:
        return "<div style='color:#94A3B8;font-family:sans-serif;'>Sin secuencias alineadas.</div>"

    n = len(result.entries)
    aln_len = result.alignment_length
    ref_i = max(0, min(n - 1, int(reference_idx)))
    ref_seq = result.aligned_sequences[ref_i]
    diff_mode = (mode or "full").strip().lower() == "diff"

    # Construir regla superior de coordenadas (cada 5 columnas)
    ruler_cells: List[str] = []
    for c in range(1, aln_len + 1):
        if c == 1 or c % 5 == 0:
            ruler_cells.append(f"<span class='rc rc-num'>{c}</span>")
        else:
            ruler_cells.append("<span class='rc'>·</span>")

    rows_html: List[str] = []
    for idx, (entry, aln_seq) in enumerate(zip(result.entries, result.aligned_sequences, strict=False)):
        bg_badge, fg_badge = _badge_style_for_group(entry.origin_type, entry.group_label)
        id_vs_ref = float(result.identity_matrix[idx, ref_i])
        safe_name = html.escape(entry.name)
        safe_grp = html.escape(entry.group_label)
        ref_marker = "★ " if (diff_mode and idx == ref_i) else ""

        cells: List[str] = []
        ungapped_pos = 0
        for col_i, ch in enumerate(aln_seq):
            if ch != "-":
                ungapped_pos += 1
            bg, fg, grp_name = RASMOL_AA_COLORS.get(ch, ("#334155", "#FFFFFF", "Otro"))
            mod_code = entry.non_natural_positions.get(ungapped_pos) if ch != "-" else None
            cons_pct = round(100.0 * result.column_conservation[col_i], 1)
            mod_note = f" | Modificación química: [{mod_code}]" if mod_code else ""
            title = html.escape(
                f"{entry.name} | Col {col_i + 1} (Res {ungapped_pos if ch != '-' else '-'}): "
                f"{ch} — {grp_name} | Cons: {cons_pct}%{mod_note}"
            )

            cls_extra = " mod-aa" if mod_code else ""
            if diff_mode and idx != ref_i and ch == ref_seq[col_i] and ch != "-":
                # Atenuar coincidencias exactas en modo diferencial
                cell_style = "background:#1E293B;color:#94A3B8;"
                disp = "·"
            else:
                cell_style = f"background:{bg};color:{fg};"
                disp = html.escape(ch)

            cells.append(
                f"<span class='aa{cls_extra}' style='{cell_style}' title='{title}'>{disp}</span>"
            )

        rows_html.append(
            "<tr>"
            f"<td class='lbl'>"
            f"<span class='badge' style='background:{bg_badge};color:{fg_badge};'>{safe_grp}</span>"
            f"<span class='seqname' title='{safe_name}'>{ref_marker}{safe_name}</span>"
            f"<span class='idpct'>{id_vs_ref:5.1f}%</span>"
            "</td>"
            f"<td class='seqcell'>{''.join(cells)}</td>"
            "</tr>"
        )

    # Fila de símbolos Clustal (* : .)
    sym_cells: List[str] = []
    for col_i, sym in enumerate(result.clustal_symbols):
        if sym == "*":
            s_color = "#10B981"
        elif sym == ":":
            s_color = "#38BDF8"
        elif sym == ".":
            s_color = "#F59E0B"
        else:
            s_color = "#475569"
        sym_cells.append(
            f"<span class='sym' style='color:{s_color};' title='Col {col_i + 1}: {html.escape(sym or 'Variable')}'>"
            f"{html.escape(sym) if sym != ' ' else '&nbsp;'}</span>"
        )

    # Fila de secuencia consenso coloreada RasMol
    cons_cells: List[str] = []
    for col_i, ch in enumerate(result.consensus_sequence):
        bg, fg, grp_name = RASMOL_AA_COLORS.get(ch, ("#1E293B", "#64748B", "Gap"))
        cons_cells.append(
            f"<span class='aa' style='background:{bg};color:{fg};opacity:0.92;' "
            f"title='Consenso Col {col_i + 1}: {ch} ({grp_name})'>{html.escape(ch)}</span>"
        )

    # Fila de barras verticales de conservación Shannon por columna
    bar_cells: List[str] = []
    for col_i, cval in enumerate(result.column_conservation):
        h_px = max(2, int(round(cval * 24)))
        b_col = "#10B981" if cval >= 0.85 else ("#38BDF8" if cval >= 0.55 else "#64748B")
        bar_cells.append(
            f"<span class='cbar-wrap' title='Col {col_i + 1} Conservación: {cval * 100:.1f}%'>"
            f"<span class='cbar' style='height:{h_px}px;background:{b_col};'></span></span>"
        )

    legend_html = ""
    if show_legend:
        chips = "".join(
            f"<span class='lchip' style='background:{bg};color:{fg};'>{aa_lbl}</span>"
            for aa_lbl, bg, fg in RASMOL_LEGEND_ITEMS
        )
        legend_html = (
            "<div class='legend'>"
            "<span class='ltitle'>Colores RasMol (amino):</span>"
            f"{chips}"
            "<span class='lsep'>|</span>"
            "<span class='lsym'><b style='color:#10B981;'>*</b> Idéntico 100%</span>"
            "<span class='lsym'><b style='color:#38BDF8;'>:</b> Fuertemente conservado</span>"
            "<span class='lsym'><b style='color:#F59E0B;'>.</b> Débilmente conservado</span>"
            "<span class='lsym'><b style='border-bottom:2px solid #FACC15;padding:0 3px;'>X</b> Mod. D-aa / NNAA</span>"
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<style>
  body {{
    margin: 0;
    padding: 8px 10px;
    background: #0F172A;
    color: #E2E8F0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .msa-wrap {{
    overflow-x: auto;
    border: 1px solid #334155;
    border-radius: 8px;
    background: #0B1220;
    padding: 8px 10px;
  }}
  table.msa-tbl {{
    border-collapse: collapse;
    white-space: nowrap;
  }}
  td.lbl {{
    position: sticky;
    left: 0;
    z-index: 2;
    background: #0B1220;
    padding: 2px 10px 2px 2px;
    border-right: 1px solid #334155;
    font-size: 12px;
    vertical-align: middle;
  }}
  .badge {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
    margin-right: 6px;
    min-width: 54px;
    text-align: center;
  }}
  .seqname {{
    display: inline-block;
    max-width: 155px;
    overflow: hidden;
    text-overflow: ellipsis;
    vertical-align: bottom;
    color: #F1F5F9;
    font-weight: 600;
    margin-right: 6px;
  }}
  .idpct {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    color: #94A3B8;
  }}
  td.seqcell {{
    padding: 1px 4px;
    font-family: "JetBrains Mono", Consolas, "Courier New", monospace;
    font-size: 13px;
    line-height: 1;
  }}
  .aa {{
    display: inline-block;
    width: 21px;
    height: 22px;
    line-height: 22px;
    text-align: center;
    font-weight: 700;
    border-radius: 2px;
    margin-right: 1px;
    box-sizing: border-box;
  }}
  .mod-aa {{
    border-bottom: 3px solid #FACC15 !important;
    box-shadow: inset 0 0 0 1px rgba(250, 204, 21, 0.75);
  }}
  .rc {{
    display: inline-block;
    width: 21px;
    text-align: center;
    font-size: 10px;
    color: #64748B;
    margin-right: 1px;
  }}
  .rc-num {{
    color: #CBD5E1;
    font-weight: 700;
  }}
  .sym {{
    display: inline-block;
    width: 21px;
    height: 18px;
    line-height: 18px;
    text-align: center;
    font-weight: 800;
    font-size: 14px;
    margin-right: 1px;
  }}
  .cbar-wrap {{
    display: inline-flex;
    align-items: flex-end;
    justify-content: center;
    width: 21px;
    height: 26px;
    margin-right: 1px;
  }}
  .cbar {{
    display: inline-block;
    width: 14px;
    border-radius: 2px 2px 0 0;
  }}
  .sep-row td {{
    border-top: 1px solid #334155;
    padding-top: 4px;
  }}
  .legend {{
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    color: #CBD5E1;
  }}
  .ltitle {{
    font-weight: 700;
    margin-right: 4px;
  }}
  .lchip {{
    display: inline-block;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 700;
    font-size: 10.5px;
  }}
  .lsep {{
    color: #475569;
    margin: 0 4px;
  }}
  .lsym {{
    margin-right: 6px;
  }}
</style>
</head>
<body>
  <div class="msa-wrap">
    <table class="msa-tbl">
      <tr>
        <td class="lbl" style="color:#94A3B8;font-weight:700;">Origen / Secuencia (%Id ref)</td>
        <td class="seqcell">{''.join(ruler_cells)}</td>
      </tr>
      {''.join(rows_html)}
      <tr class="sep-row">
        <td class="lbl" style="color:#94A3B8;font-weight:700;">Consenso Clustal (* : .)</td>
        <td class="seqcell">{''.join(sym_cells)}</td>
      </tr>
      <tr>
        <td class="lbl" style="color:#E2E8F0;font-weight:700;">Secuencia Consenso</td>
        <td class="seqcell">{''.join(cons_cells)}</td>
      </tr>
      <tr>
        <td class="lbl" style="color:#94A3B8;font-weight:600;">Conservación (Shannon)</td>
        <td class="seqcell">{''.join(bar_cells)}</td>
      </tr>
    </table>
  </div>
  {legend_html}
</body>
</html>"""


def plot_msa_identity_matrix(result: MSAResult) -> go.Figure:
    """Genera el Heatmap interactivo Plotly de la Matriz de Identidad por Pares (`PIM`, %)."""
    fig = go.Figure()
    if not result.entries or result.identity_matrix.size == 0:
        return fig

    labels = [f"{e.name} [{e.group_label}]" for e in result.entries]
    pim = result.identity_matrix

    fig.add_trace(
        go.Heatmap(
            z=pim[::-1],
            x=labels,
            y=labels[::-1],
            zmin=0.0,
            zmax=100.0,
            colorscale="YlGnBu",
            text=[[f"{v:.0f}%" for v in row] for row in pim[::-1]],
            texttemplate="%{text}" if len(labels) <= 16 else None,
            textfont=dict(size=10),
            hovertemplate="<b>%{y}</b> vs. <b>%{x}</b><br>Identidad global: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Identidad (%)"),
        )
    )
    fig.update_layout(
        title=dict(
            text="Matriz de Identidad Global por Pares (PIM — Ordenada por Árbol Guía UPGMA)",
            x=0.5,
            font=dict(size=13),
        ),
        template="plotly_dark",
        height=max(390, min(680, 26 * len(labels) + 160)),
        margin=dict(l=40, r=30, t=65, b=60),
    )
    return fig


def plot_msa_conservation_profile(result: MSAResult) -> go.Figure:
    """Grafica el perfil de conservación por columna (Entropía de Shannon invertida + símbolos Clustal)."""
    fig = go.Figure()
    if not result.column_conservation:
        return fig

    cols = list(range(1, result.alignment_length + 1))
    scores_pct = [round(100.0 * v, 1) for v in result.column_conservation]
    colors = [
        "#10B981" if sym == "*" else ("#38BDF8" if sym == ":" else ("#F59E0B" if sym == "." else "#64748B"))
        for sym in result.clustal_symbols
    ]
    hover = [
        f"Columna {c} | Consenso: <b>{result.consensus_sequence[c - 1]}</b> "
        f"({result.clustal_symbols[c - 1] if result.clustal_symbols[c - 1] != ' ' else 'Variable'})<br>"
        f"Conservación Shannon: {scores_pct[c - 1]:.1f}%<br>"
        f"Gaps: {result.column_gap_fraction[c - 1] * 100:.1f}%"
        for c in cols
    ]

    fig.add_trace(
        go.Bar(
            x=cols,
            y=scores_pct,
            marker_color=colors,
            text=[result.consensus_sequence[c - 1] for c in cols],
            textposition="outside",
            textfont=dict(size=10),
            hovertext=hover,
            hoverinfo="text",
            name="Conservación (%)",
        )
    )
    fig.update_layout(
        title=dict(
            text="Perfil de Conservación por Columna (Verde=* | Azul=: | Ámbar=. | Gris=Variable)",
            x=0.5,
            font=dict(size=13),
        ),
        xaxis_title="Posición en el Alineamiento Global",
        yaxis=dict(title="Conservación Shannon (%)", range=[0, 114]),
        template="plotly_dark",
        height=390,
        margin=dict(l=45, r=25, t=65, b=45),
    )
    return fig
