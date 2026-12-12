"""
Alfabeto químico, constantes de modos del Panel 4, utilidades Pareto/NSGA-II y archivo MAP-Elites.
"""

from __future__ import annotations

import logging
import math
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.constants import AA_TO_IDX, STANDARD_AAS
from src.descriptors_mod1 import PLOTTABLE_DESCRIPTOR_LABELS, enrich_peptide_record
from src.ingest_panel0 import (
    format_modified_sequence,
    load_monomer_dictionary,
    parse_modified_sequence_string,
)
from src.models import (
    FilterConfig,
    MutantCandidate,
    PeptideRecord,
)

logger = logging.getLogger(__name__)

# Intentar importar pymoo opcional (operadores discretos, batch Problem, HV, SMS-EMOA, NSGA-III)
try:
    from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore
    from pymoo.algorithms.moo.nsga3 import NSGA3  # type: ignore
    from pymoo.algorithms.moo.sms import SMSEMOA  # type: ignore
    from pymoo.core.callback import Callback  # type: ignore
    from pymoo.core.crossover import Crossover  # type: ignore
    from pymoo.core.duplicate import ElementwiseDuplicateElimination  # type: ignore
    from pymoo.core.mutation import Mutation  # type: ignore
    from pymoo.core.problem import Problem  # type: ignore
    from pymoo.core.sampling import Sampling  # type: ignore
    from pymoo.indicators.hv import HV  # type: ignore
    from pymoo.operators.selection.tournament import TournamentSelection  # type: ignore
    from pymoo.optimize import minimize as pymoo_minimize  # type: ignore
    from pymoo.util.ref_dirs import get_reference_directions  # type: ignore

    HAS_PYMOO = True
except Exception:
    NSGA2 = NSGA3 = SMSEMOA = None  # type: ignore
    Callback = Crossover = ElementwiseDuplicateElimination = None  # type: ignore
    Mutation = Problem = Sampling = HV = TournamentSelection = None  # type: ignore
    pymoo_minimize = get_reference_directions = None  # type: ignore
    HAS_PYMOO = False


ALL_CANONICAL_AAS: Tuple[str, ...] = STANDARD_AAS

MOTOR_B_ALGORITHMS: Dict[str, str] = {
    "sms_emoa": "SMS-EMOA (Hipervolumen Exacto — Recomendado)",
    "nsga2": "NSGA-II (Fast Non-Dominated Sorting + Crowding Distance)",
    "nsga3": "NSGA-III (Direcciones de Referencia Das-Dennis — Óptimo 4-Obj)",
}

OBJECTIVE_MODES: Dict[str, str] = {
    "infill_3obj": "Infill 3-Obj (Diana XY + Hamming + Deseabilidad)",
    "infill_4obj": "Infill 4-Obj Desacoplado (Diana XY + Hamming + Potencia vs. Seguridad)",
    "pareto_free_3obj": "Frente Libre 3-Obj sin Diana XY (Potencia vs. Seguridad vs. Hamming)",
}

CHEMICAL_ALPHABET_MODES: Dict[str, str] = {
    "canonical": "Canónico (20 L-aa — Recombinante / SPPS estándar)",
    "d_aa": "Diastereomérico SPPS (20 L-aa + D-aa: dK, dR, dL, dF, dV, dA)",
    "d_aa_and_nnaa": "Peptidomimético SPPS (20 L-aa + D-aa + NNAAs: Orn, Dab, Aib, Nle)",
}

INTENTION_MODES: Dict[str, str] = {
    "increase_cationicity_polar": (
        "1. Incrementar Cationicidad en Cara Polar (Mutar hacia K/R solo donde Δφ_polar <= límite, preservando μH)"
    ),
    "maximize_amphipathicity_muh": (
        "2. Maximizar Anfipaticidad Helicoidal (μH) (Corregir residuos desfasados en cara polar y apolar)"
    ),
    "modulate_apolar_hydrophobicity": (
        "3. Modular Hidrofobicidad Apolar / Reducir Hemólisis (Ajustar cara apolar para elevar HC50 > 120 µM)"
    ),
    "extend_half_life_cavaco": (
        "4. Mejorar Vida Media Proteolítica (t1/2 Cavaco) (Sustituir Trp lábil / optimizar % apolar y Tyr)"
    ),
    "diastereomeric_d_scan_apolar": (
        "5. Escaneo Diastereomérico (D-aa en Cara Apolar) (Insertar 1–3 D-enantiómeros para elevar HC50 y resistencia a proteasas)"
    ),
    "esm2_evolutionary_guided": (
        "6. Guía Evolutiva Zero-Shot ESM-2 (LLR) (Sustituciones evolutivamente plausibles con mayor Log-Likelihood Ratio)"
    ),
}


def compute_mutations_list(parent_seq: str, mutant_seq: str) -> Tuple[List[str], List[int]]:
    """
    Calcula la lista de mutaciones en formato estándar (ej. ['A5K', 'V12R'])
    y las posiciones 1-based modificadas entre dos secuencias de igual longitud.
    """
    muts: List[str] = []
    positions: List[int] = []
    for idx, (a, b) in enumerate(zip(parent_seq, mutant_seq, strict=False), start=1):
        if a != b:
            muts.append(f"{a}{idx}{b}")
            positions.append(idx)
    return muts, positions


def _build_mutant_record(
    parent_record: PeptideRecord,
    mutant_seq: str,
    engine_origin: str,
    name_suffix: str,
    notes: str,
    monomer_dict: Optional[Dict[str, Any]] = None,
    filter_cfg: Optional[FilterConfig] = None,
    non_natural_positions_override: Optional[Dict[int, str]] = None,
) -> PeptideRecord:
    """
    Construye y evalúa completamente (Módulo 1 + Desarrollabilidad + Módulo 2) un PeptideRecord mutante
    preservando modificaciones terminales y NNAAs/D-aa en posiciones no mutadas y asignando Gen_N+1.
    """
    if monomer_dict is None:
        monomer_dict = load_monomer_dictionary()

    parent_seq = parent_record.canonical_sequence
    if non_natural_positions_override is not None:
        eff_nnaas = dict(non_natural_positions_override)
    else:
        eff_nnaas = {
            pos: mod
            for pos, mod in (parent_record.chem_info.non_natural_positions or {}).items()
            if 1 <= pos <= len(mutant_seq)
            and (pos <= len(parent_seq) and mutant_seq[pos - 1] == parent_seq[pos - 1])
        }

    n_term = parent_record.chem_info.n_term_mod
    c_term = parent_record.chem_info.c_term_mod
    raw_seq = format_modified_sequence(
        mutant_seq,
        n_term_mod=n_term,
        c_term_mod=c_term,
        non_natural_positions=eff_nnaas,
    )
    fmt_in = "MOD_INLINE" if (n_term or c_term or eff_nnaas) else "FASTA"

    can_seq, c_info = parse_modified_sequence_string(
        raw_seq, input_format=fmt_in, monomer_dict=monomer_dict
    )
    rec = PeptideRecord(
        id=f"mut_{uuid.uuid4().hex[:8]}",
        name=f"{parent_record.name}_{name_suffix}",
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        parent_id=parent_record.id,
        generation=parent_record.generation + 1,
        origin_module=engine_origin,
        locked_positions=list(parent_record.locked_positions),
        chem_info=c_info,
        notes=notes,
    )
    enrich_peptide_record(rec, monomer_dict=monomer_dict, filter_cfg=filter_cfg)
    return rec


def _compute_crowding_distance(objectives: np.ndarray, front_indices: List[int]) -> Dict[int, float]:
    """Calcula la distancia de apilamiento (Crowding Distance) de NSGA-II para un frente dado."""
    n_f = len(front_indices)
    if n_f == 0:
        return {}
    if n_f <= 2:
        return {idx: 10.0 for idx in front_indices}

    distances = {idx: 0.0 for idx in front_indices}
    n_obj = objectives.shape[1]

    for m in range(n_obj):
        sorted_f = sorted(front_indices, key=lambda idx: float(objectives[idx, m]))
        f_min = float(objectives[sorted_f[0], m])
        f_max = float(objectives[sorted_f[-1], m])
        distances[sorted_f[0]] = 10.0
        distances[sorted_f[-1]] = 10.0

        denom = f_max - f_min
        if denom > 1e-9:
            for k in range(1, n_f - 1):
                prev_val = float(objectives[sorted_f[k - 1], m])
                next_val = float(objectives[sorted_f[k + 1], m])
                distances[sorted_f[k]] += (next_val - prev_val) / denom

    return distances


def _constrained_dominates(objectives: np.ndarray, cv: np.ndarray, i: int, j: int) -> bool:
    cvi, cvj = float(cv[i]), float(cv[j])
    if cvi <= 0.0 and cvj > 0.0:
        return True
    if cvi > 0.0 and cvj <= 0.0:
        return False
    if cvi > 0.0 and cvj > 0.0:
        return cvi < cvj
    return bool(np.all(objectives[i] <= objectives[j]) and np.any(objectives[i] < objectives[j]))


def _peel_pareto_fronts(
    dominated_by: List[List[int]],
    domination_count: np.ndarray,
    first_front: List[int],
) -> List[List[int]]:
    fronts: List[List[int]] = [first_front]
    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return [f for f in fronts if f]


def _constrained_non_dominated_sort(objectives: np.ndarray, cv: np.ndarray) -> List[List[int]]:
    """
    Fast Non-Dominated Sorting con dominancia restringida de Deb (2002):
    - Toda solución factible (`cv <= 0`) domina estrictamente a una infactible (`cv > 0`).
    - Entre dos soluciones infactibles domina la de menor violación acumulada `cv`.
    - Entre dos soluciones factibles aplica dominancia de Pareto estándar sobre `objectives`.
    """
    n_pop = objectives.shape[0]
    if n_pop == 0:
        return []
    dominated_by: List[List[int]] = [[] for _ in range(n_pop)]
    domination_count = np.zeros(n_pop, dtype=int)
    first_front: List[int] = []

    for p in range(n_pop):
        for q in range(n_pop):
            if p == q:
                continue
            if _constrained_dominates(objectives, cv, p, q):
                dominated_by[p].append(q)
            elif _constrained_dominates(objectives, cv, q, p):
                domination_count[p] += 1
        if domination_count[p] == 0:
            first_front.append(p)

    return _peel_pareto_fronts(dominated_by, domination_count, first_front)


def _build_discrete_alphabet(
    chemical_alphabet_mode: str,
    monomer_dict: Dict[str, Any],
) -> List[Tuple[str, Optional[str]]]:
    """
    Construye el alfabeto discreto de tokens genéticos `(canonical_aa, mod_code)` para Motor B:
      - Índices 0..19: los 20 L-aminoácidos canónicos `(aa, None)`.
      - Modo `'d_aa'`: añade D-enantiómeros frecuentes `(aa, 'dX')`.
      - Modo `'d_aa_and_nnaa'`: añade además NNAAs validados en `custom_monomers.json` (`Orn`, `Dab`, `Aib`, `Nle`).
    """
    tokens: List[Tuple[str, Optional[str]]] = [(aa, None) for aa in ALL_CANONICAL_AAS]
    mode = (chemical_alphabet_mode or "canonical").strip().lower()
    if mode == "canonical":
        return tokens

    nnaa_catalog = monomer_dict.get("non_natural_monomers", {}) or {}
    if mode in ("d_aa", "d_aa_and_nnaa"):
        for d_code in ("dK", "dR", "dL", "dF", "dV", "dA"):
            info = nnaa_catalog.get(d_code)
            can_aa = str(info.get("canonical_aa", d_code[1:])).upper() if isinstance(info, dict) else d_code[1:]
            if can_aa in AA_TO_IDX:
                tokens.append((can_aa, d_code))
    if mode == "d_aa_and_nnaa":
        for nnaa_code in ("Orn", "Dab", "Aib", "Nle"):
            info = nnaa_catalog.get(nnaa_code)
            if isinstance(info, dict):
                can_aa = str(info.get("canonical_aa", "A")).upper()
                if can_aa in AA_TO_IDX:
                    tokens.append((can_aa, nnaa_code))
    return tokens


def _compute_biophysical_directions(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    objective_mode: str,
) -> Dict[str, float]:
    flat_seed = seed_record.to_flat_dict()
    dx = target_x - float(flat_seed.get(x_col, 0.0))
    dy = target_y - float(flat_seed.get(y_col, 0.0))

    def _dir_for(cols: Tuple[str, ...], deadband: float = 0.02) -> float:
        if objective_mode == "pareto_free_3obj":
            return 0.0
        val = 0.0
        if x_col in cols and abs(dx) > deadband:
            val += 1.0 if dx > 0 else -1.0
        if y_col in cols and abs(dy) > deadband:
            val += 1.0 if dy > 0 else -1.0
        return float(np.clip(val, -1.0, 1.0))

    dirs = {
        "charge": _dir_for(("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction"), 0.2),
        "tumor_ph": _dir_for(("net_charge_ph6_4", "delta_charge_tumor_ph"), 0.05),
        "hydro": _dir_for(("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg"), 0.01),
        "muh": _dir_for(("mu_h", "mu_h_global"), 0.01),
        "boman": _dir_for(("boman_index",), 0.05),
        "hl": _dir_for(("half_life_min", "t_half_modified_min"), 0.5),
        "arom": _dir_for(("aromaticity",), 0.01),
        "stab": _dir_for(("instability_index", "spps_difficulty_score"), 1.0),
    }
    if objective_mode == "pareto_free_3obj":
        dirs["muh"] = 0.6
        dirs["hl"] = 0.4
    return dirs


def _score_nc_modifications(
    aa: str,
    is_polar_face: bool,
    is_apolar_face: bool,
    is_d: bool,
    is_cat_nnaa: bool,
    is_helix_nnaa: bool,
) -> float:
    score = 0.0
    if is_d and is_apolar_face and aa in ("L", "F", "V", "A"):
        score += 0.45
    elif is_d and is_polar_face and aa in ("K", "R"):
        score += 0.30
    if is_cat_nnaa and is_polar_face:
        score += 0.35
    if is_helix_nnaa and is_apolar_face:
        score += 0.35
    if not is_polar_face and aa in ("K", "R", "D", "E", "Q", "N"):
        score -= 0.25
    return score


def _score_base_face_and_nc(
    aa: str,
    is_polar_face: bool,
    is_apolar_face: bool,
    is_d: bool,
    is_cat_nnaa: bool,
    is_helix_nnaa: bool,
) -> float:
    score = 0.0
    if is_polar_face:
        if aa in ("K", "R") or is_cat_nnaa:
            score += 0.55
        elif aa in ("H", "Q", "N", "S", "T"):
            score += 0.25
        elif aa in ("W", "F", "I", "L", "M"):
            score -= 0.45
    elif is_apolar_face:
        if aa in ("L", "I", "V", "A", "F") or is_helix_nnaa:
            score += 0.45
        elif aa in ("D", "E", "K", "R"):
            score -= 0.55

    if aa in ("C", "P"):
        score -= 0.40
    elif aa == "M":
        score -= 0.15

    return score + _score_nc_modifications(
        aa, is_polar_face, is_apolar_face, is_d, is_cat_nnaa, is_helix_nnaa
    )


def _score_charge_direction(
    aa: str,
    is_polar_face: bool,
    is_cat_nnaa: bool,
    d_charge: float,
    d_tumor_ph: float,
) -> float:
    score = 0.0
    if d_charge > 0 and is_polar_face:
        if aa in ("K", "R") or is_cat_nnaa:
            score += 1.25 * d_charge
        elif aa == "H":
            score += 0.45 * d_charge
        elif aa in ("D", "E"):
            score -= 1.20 * d_charge
    elif d_charge < 0 and is_polar_face:
        if aa in ("S", "T", "N", "Q", "A", "G", "E"):
            score += 0.90 * abs(d_charge)
        elif aa in ("K", "R") or is_cat_nnaa:
            score -= 0.90 * abs(d_charge)

    if d_tumor_ph > 0 and is_polar_face and aa == "H":
        score += 1.35 * d_tumor_ph
    return score


def _score_charge_hydro_muh(
    aa: str,
    mod_code: Optional[str],
    is_polar_face: bool,
    is_apolar_face: bool,
    is_cat_nnaa: bool,
    dirs: Dict[str, float],
) -> float:
    score = _score_charge_direction(aa, is_polar_face, is_cat_nnaa, dirs["charge"], dirs["tumor_ph"])
    d_hydro = dirs["hydro"]
    if d_hydro > 0 and not is_polar_face:
        if aa in ("L", "I", "V", "F", "M") or mod_code == "Nle":
            score += 1.15 * d_hydro
        elif aa in ("A", "V"):
            score += 0.55 * d_hydro
    elif d_hydro < 0:
        if aa in ("A", "G", "S", "T", "K", "H"):
            score += 0.90 * abs(d_hydro)
        elif aa in ("W", "F", "L", "I"):
            score -= 0.85 * abs(d_hydro)

    d_muh = dirs["muh"]
    if d_muh > 0 and (
        (is_polar_face and (aa in ("K", "R") or is_cat_nnaa))
        or (is_apolar_face and aa in ("L", "I", "F", "V", "A"))
    ):
        score += 0.95 * d_muh
    return score


def _score_boman_hl_arom_stab(
    aa: str,
    is_d: bool,
    is_cat_nnaa: bool,
    is_helix_nnaa: bool,
    dirs: Dict[str, float],
) -> float:
    score = 0.0
    if dirs["boman"] > 0 and aa in ("R", "K", "N", "Q", "D", "E"):
        score += 0.85 * dirs["boman"]
    elif dirs["boman"] < 0 and aa in ("L", "I", "V", "A", "F"):
        score += 0.85 * abs(dirs["boman"])

    d_hl = dirs["hl"]
    if d_hl > 0:
        if aa == "W":
            score -= 1.20 * d_hl
        elif aa == "Y" or is_d or is_cat_nnaa or is_helix_nnaa:
            score += 0.95 * d_hl
        elif aa in ("A", "L", "I", "V"):
            score += 0.45 * d_hl

    if dirs["arom"] != 0 and aa in ("F", "W", "Y"):
        score += (1.10 * dirs["arom"]) if dirs["arom"] > 0 else (-1.00 * abs(dirs["arom"]))
    if dirs["stab"] < 0 and aa in ("A", "L", "V", "I", "K", "G"):
        score += 0.50
    return score


def _compute_biophysical_preference_matrix(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    alphabet: Sequence[Tuple[str, Optional[str]]],
    objective_mode: str = "infill_3obj",
) -> np.ndarray:
    """
    Calcula una matriz de preferencia biofísica `(L, |A|)` sensible a la geometría de la hélice α
    (cara polar vs. apolar) y a la dirección `(ΔX, ΔY)` hacia la diana objetivo sobre cualquiera de
    los descriptores principales (carga pH 7.4/6.4, hidrofobicidad, μH, Boman, vida media Cavaco,
    aromaticidad, estabilidad e índice alifático), incluyendo soporte para D-aa y NNAAs.
    """
    n_res = len(seed_record.canonical_sequence)
    bio = np.zeros((n_res, len(alphabet)), dtype=np.float64)
    dirs = _compute_biophysical_directions(seed_record, x_col, y_col, target_x, target_y, objective_mode)

    for pt in seed_record.helical.wheel_points:
        pos0 = pt.index - 1
        if not (0 <= pos0 < n_res):
            continue
        is_polar_face = pt.delta_phi_polar_deg <= 85.0
        is_apolar_face = pt.delta_phi_apolar_deg <= 85.0
        for ti, (aa, mod_code) in enumerate(alphabet):
            is_d = bool(mod_code and mod_code.startswith("d") and len(mod_code) == 2)
            is_cat_nnaa = mod_code in ("Orn", "Dab", "Dap")
            is_helix_nnaa = mod_code in ("Aib", "Nle")
            bio[pos0, ti] = (
                _score_base_face_and_nc(aa, is_polar_face, is_apolar_face, is_d, is_cat_nnaa, is_helix_nnaa)
                + _score_charge_hydro_muh(aa, mod_code, is_polar_face, is_apolar_face, is_cat_nnaa, dirs)
                + _score_boman_hl_arom_stab(aa, is_d, is_cat_nnaa, is_helix_nnaa, dirs)
            )
    return bio


def _compute_potency_and_safety_scores(
    rec: PeptideRecord,
    filter_cfg: FilterConfig,
    ad_guarded: bool = False,
) -> Tuple[float, float]:
    """
    Desacopla los objetivos biológicos en dos puntuaciones ortogonales en `[0, 1]`:
      - `potency_score`: eficacia ACP/AMP ponderada por `targeting_mode` (usando LCB conformal 90% si `ad_guarded`).
      - `safety_score`: margen de seguridad (`HC50` + baja toxicidad/hemólisis + vida media + desarrollabilidad).
    """
    f = rec.functional
    use_conf = ad_guarded and (f.prediction_source == "PLM_Conformal_90%")

    acp_raw = f.acp_ci_low if (use_conf and f.acp_ci_low > 0.0) else f.acp_score
    amp_raw = f.amp_ci_low if (use_conf and f.amp_ci_low > 0.0) else (f.amp_ensemble_prob or f.amp_probability)
    hc50_raw = f.hc50_ci_low if (use_conf and f.hc50_ci_low > 0.0) else f.hc50_um
    tox_raw = (
        min(2.0, float(f.tox_ci_high) + float(f.hemolysis_prob))
        if (use_conf and f.tox_ci_high > 0.0)
        else float(f.tox_hemo_sum)
    )

    acp_norm = float(np.clip((acp_raw - 1.2) / 1.8, 0.0, 1.0))
    amp_norm = float(np.clip((amp_raw - 0.35) / 0.65, 0.0, 1.0))

    mode = getattr(filter_cfg, "targeting_mode", "MIXED_DUAL")
    if mode == "ACP_FOCUSED":
        potency = 0.85 * acp_norm + 0.15 * amp_norm
    elif mode == "AMP_FOCUSED":
        potency = 0.15 * acp_norm + 0.85 * amp_norm
    else:
        potency = 0.50 * acp_norm + 0.50 * amp_norm

    hc50_norm = float(np.clip((hc50_raw - 50.0) / 250.0, 0.0, 1.0))
    tox_norm = float(np.clip(1.0 - (tox_raw / 1.4), 0.0, 1.0))
    hl_val = max(float(f.half_life_min), 0.5)
    hl_norm = float(np.clip(math.log1p(hl_val) / math.log1p(60.0), 0.0, 1.0))
    dev_norm = float(np.clip(rec.developability.developability_score, 0.0, 1.0))
    safety = 0.40 * hc50_norm + 0.35 * tox_norm + 0.15 * hl_norm + 0.10 * dev_norm
    return round(float(potency), 4), round(float(safety), 4)


def _compute_normalized_hypervolume(
    obj_matrix: np.ndarray,
    cv_vec: np.ndarray,
    ref_point: np.ndarray,
) -> float:
    """
    Calcula el Hipervolumen normalizado `[0, 1]` de las soluciones factibles (`cv <= 0`)
    acotado por `ref_point`. Si no existen soluciones factibles, retorna `0.0`.
    """
    if obj_matrix.size == 0:
        return 0.0
    feas_mask = cv_vec <= 1e-12
    if not np.any(feas_mask):
        return 0.0
    feas_objs = np.minimum(obj_matrix[feas_mask], ref_point)
    strict = np.all(feas_objs < ref_point - 1e-9, axis=1)
    if not np.any(strict):
        return 0.0
    pts = feas_objs[strict]
    max_vol = float(np.prod(ref_point))
    if max_vol <= 1e-12:
        return 0.0
    if HAS_PYMOO and HV is not None:
        try:
            hv_val = float(HV(ref_point=ref_point)(pts))
            return round(float(np.clip(hv_val / max_vol, 0.0, 1.0)), 6)
        except (ValueError, TypeError, RuntimeError) as exc:
            logger.debug("pymoo HV fallback to Monte Carlo estimate: %s", exc)
    rng_mc = np.random.default_rng(12345)
    samples = rng_mc.uniform(0.0, ref_point, size=(4096, len(ref_point)))
    dominated = np.zeros(len(samples), dtype=bool)
    for p in pts:
        dominated |= np.all(p <= samples, axis=1)
    return round(float(np.mean(dominated)), 6)


def _identify_pareto_knee_points(
    candidates: Sequence[MutantCandidate],
    obj_by_key: Dict[str, np.ndarray],
    max_knees: int = 3,
) -> List[str]:
    """
    Identifica los puntos rodilla (*Pareto Knee Points*) del frente `Rank 1` mediante
    distancia escalarizada aumentada de Chebyshev (ASF) al punto utópico normalizado
    en `[0, 1]^M`, seleccionando candidatos no redundantes con compromiso balanceado.
    """
    rank1 = [c for c in candidates if c.pareto_rank == 1]
    if not rank1:
        return []
    feas_r1 = [
        c for c in rank1 if c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass
    ]
    pool = feas_r1 if feas_r1 else rank1
    mat = np.vstack([obj_by_key[c.record.raw_sequence] for c in pool])
    f_min = mat.min(axis=0)
    f_max = mat.max(axis=0)
    span = np.where((f_max - f_min) > 1e-9, f_max - f_min, 1.0)
    norm = (mat - f_min) / span

    asf_scores = norm.max(axis=1) + 0.15 * norm.sum(axis=1) + 0.25 * np.linalg.norm(norm, axis=1)
    order = np.argsort(asf_scores)

    knee_keys: List[str] = []
    chosen_vecs: List[np.ndarray] = []
    for idx in order:
        if len(knee_keys) >= max_knees:
            break
        v = norm[idx]
        if chosen_vecs and min(float(np.linalg.norm(v - cv)) for cv in chosen_vecs) < 0.08:
            continue
        chosen_vecs.append(v)
        pool[idx].is_knee_point = True
        knee_keys.append(pool[idx].record.raw_sequence)
    return knee_keys


def _build_map_elites_archive(
    candidates: Sequence[MutantCandidate],
    x_col: str,
    y_col: str,
    objective_mode: str,
    target_x: float,
    target_y: float,
    grid_size: int = 5,
) -> Dict[str, Any]:
    """
    Construye un archivo Calidad-Diversidad **MAP-Elites (MOQD)** de `grid_size x grid_size`
    sobre el espacio conductual 2D (`(x_col, y_col)` en modo infill o `(Potencia, Seguridad)`
    en modo libre), conservando el mejor candidato único por nicho para evitar colapso a clones.
    """
    if not candidates:
        return {
            "grid_size": grid_size,
            "x_label": x_col,
            "y_label": y_col,
            "x_centers": [],
            "y_centers": [],
            "score_grid": [],
            "text_grid": [],
            "hover_grid": [],
            "elites": [],
            "coverage_pct": 0.0,
            "qd_score": 0.0,
        }

    use_ps = objective_mode == "pareto_free_3obj"
    if use_ps:
        xs = np.array([c.potency_score for c in candidates], dtype=float)
        ys = np.array([c.safety_score for c in candidates], dtype=float)
        x_label = "Potencia Terapéutica [0–1]"
        y_label = "Seguridad / Estabilidad [0–1]"
        x_min, x_max = min(0.0, float(xs.min())), max(1.0, float(xs.max()))
        y_min, y_max = min(0.0, float(ys.min())), max(1.0, float(ys.max()))
    else:
        xs = np.array([float(c.record.to_flat_dict().get(x_col, 0.0)) for c in candidates], dtype=float)
        ys = np.array([float(c.record.to_flat_dict().get(y_col, 0.0)) for c in candidates], dtype=float)
        x_label = PLOTTABLE_DESCRIPTOR_LABELS.get(x_col, x_col)
        y_label = PLOTTABLE_DESCRIPTOR_LABELS.get(y_col, y_col)
        x_min = min(float(xs.min()), float(target_x))
        x_max = max(float(xs.max()), float(target_x))
        y_min = min(float(ys.min()), float(target_y))
        y_max = max(float(ys.max()), float(target_y))

    if abs(x_max - x_min) < 1e-6:
        x_min -= 0.5
        x_max += 0.5
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.1
        y_max += 0.1

    x_edges = np.linspace(x_min, x_max, grid_size + 1)
    y_edges = np.linspace(y_min, y_max, grid_size + 1)
    x_centers = [round(float(0.5 * (x_edges[i] + x_edges[i + 1])), 2) for i in range(grid_size)]
    y_centers = [round(float(0.5 * (y_edges[j] + y_edges[j + 1])), 2) for j in range(grid_size)]

    cell_best: Dict[Tuple[int, int], MutantCandidate] = {}

    def _elite_rank_key(cand: MutantCandidate) -> Tuple[int, int, float, float]:
        feas = int(cand.record.functional.passes_exclusion_filters and cand.record.developability.developability_pass)
        eff_d = cand.record.functional.conservative_desirability or cand.record.functional.desirability_score
        return (feas, int(cand.is_knee_point), float(eff_d), -float(cand.hamming_distance))

    for cand, xv, yv in zip(candidates, xs, ys, strict=False):
        bx = int(np.clip(np.searchsorted(x_edges, xv, side="right") - 1, 0, grid_size - 1))
        by = int(np.clip(np.searchsorted(y_edges, yv, side="right") - 1, 0, grid_size - 1))
        prev = cell_best.get((by, bx))
        if prev is None or _elite_rank_key(cand) > _elite_rank_key(prev):
            cell_best[(by, bx)] = cand

    score_grid = [[np.nan for _ in range(grid_size)] for _ in range(grid_size)]
    text_grid = [["" for _ in range(grid_size)] for _ in range(grid_size)]
    hover_grid = [["Celda vacía (sin mutantes explorados)" for _ in range(grid_size)] for _ in range(grid_size)]

    elites: List[MutantCandidate] = []
    qd_sum = 0.0
    for (by, bx), cand in cell_best.items():
        eff_d = float(cand.record.functional.conservative_desirability or cand.record.functional.desirability_score)
        score_grid[by][bx] = round(eff_d, 3)
        star = "🏆" if cand.is_knee_point else ("✅" if cand.record.functional.passes_exclusion_filters else "⚠")
        text_grid[by][bx] = f"{star} {eff_d:.2f}\n(dH={cand.hamming_distance})"
        hover_grid[by][bx] = (
            f"<b>{cand.record.name}</b><br>"
            f"Mutaciones: {', '.join(cand.mutations)}<br>"
            f"Deseabilidad: {eff_d:.3f} | Potencia: {cand.potency_score:.2f} | Seguridad: {cand.safety_score:.2f}<br>"
            f"HC50: {cand.record.functional.hc50_um:.1f} µM | Estado: {'VIABLE' if cand.record.functional.passes_exclusion_filters else 'EXCLUIDO'}"
        )
        elites.append(cand)
        qd_sum += eff_d

    elites.sort(key=_elite_rank_key, reverse=True)
    coverage_pct = round(100.0 * len(cell_best) / float(grid_size * grid_size), 1)
    return {
        "grid_size": grid_size,
        "x_label": x_label,
        "y_label": y_label,
        "x_centers": x_centers,
        "y_centers": y_centers,
        "score_grid": score_grid,
        "text_grid": text_grid,
        "hover_grid": hover_grid,
        "elites": elites,
        "coverage_pct": coverage_pct,
        "qd_score": round(qd_sum, 3),
    }


def _select_das_dennis_partitions(n_obj: int, pop_size: int) -> int:
    """Selecciona el mayor número de particiones Das-Dennis tal que `n_ref_dirs <= pop_size`."""
    best_p = 1
    for p in range(1, 12):
        n_dirs = math.comb(p + n_obj - 1, n_obj - 1)
        if n_dirs <= max(pop_size, n_obj + 1):
            best_p = p
        else:
            break
    return best_p
