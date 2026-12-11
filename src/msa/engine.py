"""Motor progresivo global estilo Clustal (BLOSUM62 + UPGMA + Gotoh perfil-perfil)."""

from __future__ import annotations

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
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, to_tree
from scipy.spatial.distance import squareform

from src.constants import AA_TO_IDX, STANDARD_AAS

logger = logging.getLogger(__name__)

GAP_IDX: int = 20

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
    group_label: str = "Gen_0"
    origin_type: str = "pool"
    non_natural_positions: Dict[int, str] = field(default_factory=dict)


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
    identity_matrix: np.ndarray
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
    aligned_a, aligned_b = aln.aligned
    matches = 0
    for (s1, e1), (s2, e2) in zip(aligned_a, aligned_b, strict=False):
        for ca, cb in zip(seq_a[s1:e1], seq_b[s2:e2], strict=False):
            if ca == cb:
                matches += 1
    aln_len = max(len(seq_a), len(seq_b), int(aln.shape[1]) if hasattr(aln, "shape") else len(seq_a))
    return float(matches) / float(max(aln_len, 1))


def _profile_composition_matrix(aligned_seqs: Sequence[str]) -> np.ndarray:
    """Convierte M secuencias alineadas de longitud L en matriz de frecuencias `(L, 21)`."""
    n_seqs = len(aligned_seqs)
    if n_seqs == 0:
        return np.zeros((0, 21), dtype=np.float64)
    aln_len = len(aligned_seqs[0])
    comp = np.zeros((aln_len, 21), dtype=np.float64)
    inv_n = 1.0 / float(n_seqs)
    for seq in aligned_seqs:
        for col, ch in enumerate(seq):
            comp[col, AA_TO_IDX.get(ch, GAP_IDX)] += inv_n
    return comp


def _best_transition(vals: Tuple[float, float, float], ptrs: Tuple[int, int, int]) -> Tuple[float, int]:
    """Selecciona la transición máxima entre 3 estados predecesores."""
    v0, v1, v2 = vals
    if v0 >= v1 and v0 >= v2:
        return v0, ptrs[0]
    if v1 >= v2:
        return v1, ptrs[1]
    return v2, ptrs[2]


def _fill_gotoh_dp_matrices(
    score_mat: np.ndarray,
    col_open_a: np.ndarray,
    col_ext_a: np.ndarray,
    col_open_b: np.ndarray,
    col_ext_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    la, lb = score_mat.shape
    neg_inf = -1e12
    m_mat = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)
    ix_mat = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)
    iy_mat = np.full((la + 1, lb + 1), neg_inf, dtype=np.float64)
    ptr_m = np.zeros((la + 1, lb + 1), dtype=np.int8)
    ptr_ix = np.zeros((la + 1, lb + 1), dtype=np.int8)
    ptr_iy = np.zeros((la + 1, lb + 1), dtype=np.int8)

    m_mat[0, 0] = 0.0
    for i in range(1, la + 1):
        ix_mat[i, 0] = (col_open_a[i - 1] if i == 1 else ix_mat[i - 1, 0]) + col_ext_a[i - 1]
        ptr_ix[i, 0] = 1
    for j in range(1, lb + 1):
        iy_mat[0, j] = (col_open_b[j - 1] if j == 1 else iy_mat[0, j - 1]) + col_ext_b[j - 1]
        ptr_iy[0, j] = 2

    for i in range(1, la + 1):
        sc_row = score_mat[i - 1]
        oa, ea = float(col_open_a[i - 1]), float(col_ext_a[i - 1])
        for j in range(1, lb + 1):
            ob, eb = float(col_open_b[j - 1]), float(col_ext_b[j - 1])
            best_m, pm = _best_transition(
                (m_mat[i - 1, j - 1], ix_mat[i - 1, j - 1], iy_mat[i - 1, j - 1]),
                (0, 1, 2),
            )
            m_mat[i, j] = best_m + sc_row[j - 1]
            ptr_m[i, j] = pm

            ix_mat[i, j], ptr_ix[i, j] = _best_transition(
                (m_mat[i - 1, j] + oa + ea, ix_mat[i - 1, j] + ea, iy_mat[i - 1, j] + oa + ea),
                (0, 1, 2),
            )
            iy_mat[i, j], ptr_iy[i, j] = _best_transition(
                (m_mat[i, j - 1] + ob + eb, iy_mat[i, j - 1] + eb, ix_mat[i, j - 1] + ob + eb),
                (0, 2, 1),
            )
    return m_mat, ix_mat, iy_mat, ptr_m, ptr_ix, ptr_iy


def _traceback_gotoh_ops(
    la: int,
    lb: int,
    m_mat: np.ndarray,
    ix_mat: np.ndarray,
    iy_mat: np.ndarray,
    ptr_m: np.ndarray,
    ptr_ix: np.ndarray,
    ptr_iy: np.ndarray,
) -> List[int]:
    state = int(np.argmax((m_mat[la, lb], ix_mat[la, lb], iy_mat[la, lb])))
    ops: List[int] = []
    i, j = la, lb
    while i > 0 or j > 0:
        if state == 0 and i > 0 and j > 0:
            state = int(ptr_m[i, j])
            ops.append(0)
            i -= 1
            j -= 1
        elif (state == 1 and i > 0) or (j == 0 and i > 0):
            state = int(ptr_ix[i, j]) if state == 1 else 1
            ops.append(1)
            i -= 1
        else:
            state = int(ptr_iy[i, j]) if state == 2 else 2
            ops.append(2)
            j -= 1
    ops.reverse()
    return ops


def _emit_aligned_profiles(prof_a: List[str], prof_b: List[str], ops: List[int]) -> Tuple[List[str], List[str]]:
    out_a: List[List[str]] = [[] for _ in prof_a]
    out_b: List[List[str]] = [[] for _ in prof_b]
    ia = ib = 0
    for op in ops:
        for k in range(len(prof_a)):
            out_a[k].append("-" if op == 2 else prof_a[k][ia])
        for k in range(len(prof_b)):
            out_b[k].append("-" if op == 1 else prof_b[k][ib])
        if op != 2:
            ia += 1
        if op != 1:
            ib += 1
    return ["".join(chars) for chars in out_a], ["".join(chars) for chars in out_b]


def _align_two_profiles_gotoh(
    prof_a: List[str],
    prof_b: List[str],
    gap_open: float = -10.0,
    gap_extend: float = -1.0,
    internal_gap_pen: float = -1.0,
) -> Tuple[List[str], List[str]]:
    """Alineamiento global exacto perfil-perfil con DP de Gotoh y puntuación BLOSUM62."""
    if not prof_a or not prof_b:
        return prof_a, prof_b
    la, lb = len(prof_a[0]), len(prof_b[0])
    if la == 0:
        return ["-" * lb for _ in prof_a], list(prof_b)
    if lb == 0:
        return list(prof_a), ["-" * la for _ in prof_b]

    comp_a = _profile_composition_matrix(prof_a)
    comp_b = _profile_composition_matrix(prof_b)
    aa_a, aa_b = comp_a[:, :20], comp_b[:, :20]
    gap_a, gap_b = comp_a[:, 20:21], comp_b[:, 20:21]
    score_mat = (aa_a @ _BLOSUM62_20 @ aa_b.T) + internal_gap_pen * (
        (gap_a @ (1.0 - gap_b).T) + ((1.0 - gap_a) @ gap_b.T)
    )
    occ_a, occ_b = 1.0 - comp_a[:, 20], 1.0 - comp_b[:, 20]
    m_mat, ix_mat, iy_mat, ptr_m, ptr_ix, ptr_iy = _fill_gotoh_dp_matrices(
        score_mat,
        gap_open * occ_a,
        gap_extend * occ_a,
        gap_open * occ_b,
        gap_extend * occ_b,
    )
    ops = _traceback_gotoh_ops(la, lb, m_mat, ix_mat, iy_mat, ptr_m, ptr_ix, ptr_iy)
    return _emit_aligned_profiles(prof_a, prof_b, ops)


def _strip_all_gap_columns(seqs: List[str]) -> List[str]:
    if not seqs:
        return seqs
    keep = [c for c in range(len(seqs[0])) if any(s[c] != "-" for s in seqs)]
    return ["".join(s[c] for c in keep) for s in seqs]


def _sum_of_pairs_score(aligned_seqs: Sequence[str], gap_pen: float = -2.0) -> float:
    """Calcula el puntaje total Sum-of-Pairs BLOSUM62 para validar refinamiento iterativo."""
    if len(aligned_seqs) < 2:
        return 0.0
    comp = _profile_composition_matrix(aligned_seqs)
    n = float(len(aligned_seqs))
    counts_aa = comp[:, :20] * n
    counts_gap = comp[:, 20] * n
    quad = np.einsum("la,ab,lb->l", counts_aa, _BLOSUM62_20, counts_aa)
    sp_aa = 0.5 * float(np.sum(quad - (counts_aa @ np.diag(_BLOSUM62_20))))
    sp_gap = gap_pen * float(np.sum(counts_gap * (n - counts_gap)))
    return sp_aa + sp_gap


def _build_pairwise_distance_matrix(sequences: Sequence[str]) -> np.ndarray:
    n = len(sequences)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = max(0.0, 1.0 - _pairwise_global_identity(sequences[i], sequences[j], aligner))
            dist_mat[i, j] = d
            dist_mat[j, i] = d
    return dist_mat


def _refine_msa_iteratively(
    aligned: List[str],
    leaf_order: List[int],
    refine_iterations: int,
) -> List[str]:
    n = len(aligned)
    if refine_iterations <= 0 or n < 3:
        return aligned
    best_score = _sum_of_pairs_score(aligned)
    for _ in range(refine_iterations):
        improved = False
        for k in leaf_order:
            single_seq = aligned[k].replace("-", "")
            other_idx = [i for i in range(n) if i != k]
            others = _strip_all_gap_columns([aligned[i] for i in other_idx])
            new_single, new_others = _align_two_profiles_gotoh([single_seq], others)
            candidate = list(aligned)
            candidate[k] = new_single[0]
            for pos_i, orig_i in enumerate(other_idx):
                candidate[orig_i] = new_others[pos_i]
            cand_score = _sum_of_pairs_score(candidate)
            if cand_score > best_score + 1e-6:
                aligned = candidate
                best_score = cand_score
                improved = True
        if not improved:
            break
    return aligned


def _align_progressive_blosum62(
    sequences: Sequence[str],
    refine_iterations: int = 1,
) -> Tuple[List[str], List[int]]:
    """Alineamiento global múltiple progresivo (BLOSUM62 + árbol guía UPGMA + Gotoh)."""
    n = len(sequences)
    if n == 0:
        return [], []
    if n == 1:
        return [sequences[0]], [0]
    if n == 2:
        a_aln, b_aln = _align_two_profiles_gotoh([sequences[0]], [sequences[1]])
        return [a_aln[0], b_aln[0]], [0, 1]

    condensed = squareform(_build_pairwise_distance_matrix(sequences), checks=False)
    z_mat = linkage(condensed, method="average")
    try:
        z_opt = optimal_leaf_ordering(z_mat, condensed)
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        logger.debug("optimal_leaf_ordering fallback in progressive MSA: %s", exc)
        z_opt = z_mat
    root_node, _ = to_tree(z_opt, rd=True)
    leaf_order = [int(idx) for idx in root_node.pre_order(lambda x: x.id)]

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
    aligned = _refine_msa_iteratively(aligned, leaf_order, refine_iterations)
    return _strip_all_gap_columns(aligned), leaf_order


def _run_clustalo_cli(
    sequences: Sequence[str],
    clustalo_path: str,
    timeout_sec: int = 30,
) -> Optional[List[str]]:
    """Ejecuta el binario local `clustalo` sobre un archivo temporal FASTA."""
    if len(sequences) < 2:
        return list(sequences)
    try:
        with tempfile.TemporaryDirectory(prefix="cad_peptides_msa_") as tmpdir:
            in_fa = Path(tmpdir) / "input.fasta"
            out_fa = Path(tmpdir) / "aligned.fasta"
            in_fa.write_text("\n".join(f">seq_{i}\n{s}" for i, s in enumerate(sequences)) + "\n", encoding="utf-8")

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
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("clustalo CLI fallback to progressive BLOSUM62: %s", exc)
        return None


def compute_clustal_conservation(
    aligned_seqs: Sequence[str],
) -> Tuple[str, str, List[float], List[float]]:
    """Calcula consenso, símbolos Clustal (`*`, `:`, `.`), conservación y fracción de gaps."""
    if not aligned_seqs:
        return "", "", [], []

    n, aln_len = len(aligned_seqs), len(aligned_seqs[0])
    max_ent = math.log2(20.0)
    cons_chars: List[str] = []
    sym_chars: List[str] = []
    cons_scores: List[float] = []
    gap_fracs: List[float] = []

    for col in range(aln_len):
        non_gaps = [s[col] for s in aligned_seqs if s[col] != "-"]
        n_gaps = n - len(non_gaps)
        g_frac = float(n_gaps) / float(n)
        gap_fracs.append(round(g_frac, 4))

        if not non_gaps:
            cons_chars.append("-")
            sym_chars.append(" ")
            cons_scores.append(0.0)
            continue

        counts: Dict[str, int] = {}
        for aa in non_gaps:
            counts[aa] = counts.get(aa, 0) + 1
        top_aa = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        cons_chars.append(top_aa if g_frac < 0.5 else "-")

        unique_aas = frozenset(counts.keys())
        sym = " "
        if n_gaps == 0:
            if len(unique_aas) == 1:
                sym = "*"
            elif any(unique_aas.issubset(grp) for grp in CLUSTAL_STRONG_GROUPS):
                sym = ":"
            elif any(unique_aas.issubset(grp) for grp in CLUSTAL_WEAK_GROUPS):
                sym = "."
        sym_chars.append(sym)

        total_ng = float(len(non_gaps))
        entropy = -sum((cnt / total_ng) * math.log2(max(cnt / total_ng, 1e-12)) for cnt in counts.values())
        score = (1.0 - g_frac) * max(0.0, 1.0 - entropy / max_ent)
        cons_scores.append(round(float(np.clip(score, 0.0, 1.0)), 4))

    return "".join(cons_chars), "".join(sym_chars), cons_scores, gap_fracs


def compute_percent_identity_matrix(aligned_seqs: Sequence[str]) -> np.ndarray:
    """Calcula la Matriz de Identidad por Pares (`PIM`, % en [0..100])."""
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
            pct = round((100.0 * matches / compared) if compared > 0 else 0.0, 2)
            pim[i, j] = pct
            pim[j, i] = pct
    return pim


def format_clustal_aln(
    entries: Sequence[MSASequenceInput],
    aligned_seqs: Sequence[str],
    clustal_symbols: str,
    backend_label: str = "CAD-Peptides BLOSUM62",
    block_width: int = 60,
) -> str:
    """Genera texto estándar en formato CLUSTAL W / Clustal Omega (`.aln`)."""
    lines: List[str] = [f"CLUSTAL multiple sequence alignment ({backend_label})", ""]
    if not entries or not aligned_seqs:
        return "\n".join(lines)

    labels = [f"{e.name.replace(' ', '_')[:20]}|{e.group_label.replace(' ', '_')[:10]}" for e in entries]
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
    blocks = [f">{e.name} | {e.group_label} | {e.origin_type}\n{seq}" for e, seq in zip(entries, aligned_seqs, strict=False)]
    return "\n".join(blocks) + ("\n" if blocks else "")


def run_global_msa(
    entries: Sequence[MSASequenceInput],
    backend: str = "progressive_blosum62",
    order_by_guide_tree: bool = True,
    refine_iterations: int = 1,
) -> MSAResult:
    """Ejecuta alineamiento global múltiple sobre Pool + Bases de Datos."""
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
        pim_tmp = compute_percent_identity_matrix(aligned_raw)
        d_tmp = np.clip(1.0 - pim_tmp / 100.0, 0.0, 1.0)
        np.fill_diagonal(d_tmp, 0.0)
        cond = squareform(d_tmp, checks=False)
        z_mat = linkage(cond, method="average")
        try:
            z_mat = optimal_leaf_ordering(z_mat, cond)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            logger.debug("optimal_leaf_ordering fallback skipped: %s", exc)
        root, _ = to_tree(z_mat, rd=True)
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
    mean_id = round(float(np.mean(pim[np.triu_indices(n, k=1)])), 2) if n >= 2 else 100.0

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
        clustal_aln_text=format_clustal_aln(ordered_entries, ordered_aligned, clustal_syms, backend_label=backend_used),
        aligned_fasta_text=format_aligned_fasta(ordered_entries, ordered_aligned),
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        mean_pairwise_identity_pct=mean_id,
        n_fully_conserved_cols=clustal_syms.count("*"),
        n_strongly_similar_cols=clustal_syms.count(":"),
        n_weakly_similar_cols=clustal_syms.count("."),
    )
