"""Cálculo biofísico de descriptores 1D/2D y vector de momento hidrofóbico de Eisenberg."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.constants import STANDARD_AAS
from src.descriptors.scales import (
    _DIWV_MATRIX_RAW,
    _DIWV_ROWS,
    _NNAA_KD_DEFAULTS,
    AA_CATEGORY,
    AA_RESIDUE_MASS,
    AKASHI_ENERGY_COST,
    BOMAN_SCALE,
    CAVACO_NON_POLAR_RESIDUES,
    EISENBERG_SCALE,
    HELIX_PROPENSITY_SCALE,
    HYDROPHOBIC_RESIDUES,
    KYTE_DOOLITTLE_SCALE,
    PKA_EMBOSS,
    PKA_LEHNINGER,
    VIHINEN_FLEXIBILITY_SCALE,
    WATER_MASS,
)
from src.developability import compute_developability, detect_conformational_warnings
from src.models import (
    ChemicalModInfo,
    FilterConfig,
    HelicalVectorResult,
    PeptideRecord,
    PhysicochemicalDescriptors,
    ResidueWheelPoint,
)

logger = logging.getLogger(__name__)

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis as _BioProteinAnalysis

    HAS_BIOPYTHON = True
except ImportError:
    _BioProteinAnalysis = None
    HAS_BIOPYTHON = False

try:
    import pyagadir as _pyagadir

    HAS_PYAGADIR = True
except ImportError:
    _pyagadir = None
    HAS_PYAGADIR = False


def calculate_net_charge(
    sequence: str,
    ph: float = 7.4,
    pka_scale: Dict[str, float] = PKA_LEHNINGER,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> float:
    """
    Calcula la carga neta teórica exacta a un pH dado empleando Henderson-Hasselbalch.
    Considera modificaciones N-terminal (Ac/For/Myr), C-terminal (NH2/OMe) y los pKa
    de cadena lateral de monómeros no naturales (Orn, Dab, Dap, Cit, D-aa, etc.).
    """
    if not sequence:
        return 0.0

    nnaas = non_natural_positions or {}
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})

    q_pos = 0.0 if n_term_mod in {"Ac", "For", "Myr"} else 1.0 / (1.0 + 10.0 ** (ph - pka_scale["N_term"]))
    q_neg = 0.0 if c_term_mod in {"NH2", "OMe"} else 1.0 / (1.0 + 10.0 ** (pka_scale["C_term"] - ph))

    for i, aa in enumerate(sequence):
        pos_1 = i + 1
        mod_code = nnaas.get(pos_1)
        if mod_code and mod_code in nnaa_defs:
            m_def = nnaa_defs[mod_code]
            pka_sc = m_def.get("pka_sidechain")
            cat = m_def.get("category", "polar_neutral")
            if pka_sc is not None:
                pka_val = float(pka_sc)
                if cat == "basic":
                    q_pos += 1.0 / (1.0 + 10.0 ** (ph - pka_val))
                elif cat == "acidic":
                    q_neg += 1.0 / (1.0 + 10.0 ** (pka_val - ph))
            continue

        if aa in ("K", "R", "H"):
            q_pos += 1.0 / (1.0 + 10.0 ** (ph - pka_scale[aa]))
        elif aa in ("D", "E", "C", "Y"):
            q_neg += 1.0 / (1.0 + 10.0 ** (pka_scale[aa] - ph))

    return float(q_pos - q_neg)


def calculate_isoelectric_point(
    sequence: str,
    pka_scale: Dict[str, float] = PKA_EMBOSS,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> float:
    """Calcula el punto isoeléctrico (pI) por bisección numérica con la escala EMBOSS y NNAAs."""
    if not sequence:
        return 7.0
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        q = calculate_net_charge(
            sequence,
            ph=mid,
            pka_scale=pka_scale,
            n_term_mod=n_term_mod,
            c_term_mod=c_term_mod,
            non_natural_positions=non_natural_positions,
            monomer_dict=monomer_dict,
        )
        if q > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def calculate_instability_index(sequence: str) -> float:
    """Calcula el índice de inestabilidad de Guruprasad et al. (1990) (<40 predice estabilidad)."""
    length = len(sequence)
    if length < 2:
        return 0.0

    if HAS_BIOPYTHON and _BioProteinAnalysis is not None:
        try:
            clean_seq = "".join(aa for aa in sequence if aa in STANDARD_AAS)
            if len(clean_seq) >= 2:
                return float(_BioProteinAnalysis(clean_seq).instability_index())
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            logger.debug("Biopython instability_index fallback for %r: %s", sequence, exc)

    total = 0.0
    for i in range(length - 1):
        aa1, aa2 = sequence[i], sequence[i + 1]
        if aa1 in _DIWV_MATRIX_RAW and aa2 in _DIWV_ROWS:
            col_idx = _DIWV_ROWS.index(aa2)
            total += _DIWV_MATRIX_RAW[aa1][col_idx]
        else:
            total += 1.0
    return float((10.0 / length) * total)


def calculate_cavaco_half_life(sequence: str, pi_value: float) -> Tuple[float, float]:
    """Calcula la vida media peptídica analítica (t1/2 en minutos) mediante ecuación de Cavaco."""
    length = len(sequence)
    if length == 0:
        return 0.0, 0.0

    np_count = sum(1 for aa in sequence if aa in CAVACO_NON_POLAR_RESIDUES)
    np_pct = 100.0 * np_count / length
    w_flag = 1.0 if sequence.count("W") >= 1 else 0.0
    y_flag = 1.0 if sequence.count("Y") >= 2 else 0.0
    ip_flag = 1.0 if pi_value > 10.0 else 0.0

    ln_t_half = 2.226 + (0.053 * np_pct) - (1.515 * w_flag) + (1.290 * y_flag) - (1.052 * ip_flag)
    return float(math.exp(ln_t_half)), float(np_pct)


def estimate_helix_propensity(
    sequence: str,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> float:
    """Calcula % de propensión a hélice alfa vía `pyagadir` o heurística Chou-Fasman + NNAAs."""
    if not sequence:
        return 0.0

    nnaas = non_natural_positions or {}
    if HAS_PYAGADIR and _pyagadir is not None and not nnaas:
        try:
            ncap = "Ac" if n_term_mod == "Ac" else None
            ccap = "Am" if c_term_mod == "NH2" else None
            res = _pyagadir.predict(sequence, ncap=ncap, ccap=ccap)
            return float(res.get_percent_helix())
        except (ValueError, TypeError, KeyError, RuntimeError, AttributeError) as exc:
            logger.debug("pyagadir helix fallback for %r: %s", sequence, exc)

    scores = [HELIX_PROPENSITY_SCALE.get(aa, 1.0) for aa in sequence]
    n_aib = sum(1 for mod in nnaas.values() if mod == "Aib")
    chiral_n = sum(1 for aa in sequence if aa != "G")
    d_count = sum(1 for mod in nnaas.values() if str(mod).lower().startswith("d") and len(str(mod)) == 2)
    is_all_d = chiral_n > 0 and d_count >= chiral_n
    d_disruption = min(35.0, d_count * 10.5) if (d_count > 0 and not is_all_d) else 0.0

    mean_prop = float(np.mean(scores))
    internal_pro = sequence[2:-2].count("P") if len(sequence) > 4 else 0
    capping_bonus = (4.5 if n_term_mod == "Ac" else 0.0) + (5.5 if c_term_mod == "NH2" else 0.0)
    aib_bonus = min(20.0, n_aib * 8.0)

    raw_pct = (mean_prop - 0.65) * 115.0 - (internal_pro * 9.5) + capping_bonus + aib_bonus - d_disruption
    return float(np.clip(raw_pct, 5.0, 98.0))


def _angular_distance_deg(a_deg: float, b_deg: float) -> float:
    """Devuelve la distancia angular mínima en grados [0, 180] entre dos ángulos."""
    return float(abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0))


def compute_helical_vector(
    canonical_sequence: str,
    angle_step_deg: float = 100.0,
    locked_positions: Optional[Sequence[int]] = None,
    chem_info: Optional[ChemicalModInfo] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    window_size: int = 11,
) -> HelicalVectorResult:
    """Calcula el vector de momento hidrofóbico de Eisenberg para una hélice alfa (100°/residuo)."""
    length = len(canonical_sequence)
    if length == 0:
        return HelicalVectorResult(angle_step_deg=angle_step_deg, mu_h_window_size=window_size)

    locked_set = set(locked_positions or [])
    non_nat_map = (
        dict(non_natural_positions)
        if non_natural_positions is not None
        else (dict(chem_info.non_natural_positions) if chem_info else {})
    )
    tokens = (
        chem_info.residue_tokens
        if (chem_info and len(chem_info.residue_tokens) == length)
        else [
            f"[{non_nat_map[i + 1]}]" if (i + 1) in non_nat_map else aa
            for i, aa in enumerate(canonical_sequence)
        ]
    )
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})

    h_values: List[float] = []
    for i, aa in enumerate(canonical_sequence):
        pos_1 = i + 1
        if pos_1 in non_nat_map and non_nat_map[pos_1] in nnaa_defs:
            h_val = float(nnaa_defs[non_nat_map[pos_1]].get("eisenberg_hydrophobicity", EISENBERG_SCALE.get(aa, 0.0)))
        else:
            h_val = float(EISENBERG_SCALE.get(aa, 0.0))
        h_values.append(h_val)

    angles_deg = [(i * angle_step_deg) % 360.0 for i in range(length)]
    angles_rad = [math.radians(a) for a in angles_deg]

    mu_x_global = sum(h * math.cos(rad) for h, rad in zip(h_values, angles_rad, strict=False)) / length
    mu_y_global = sum(h * math.sin(rad) for h, rad in zip(h_values, angles_rad, strict=False)) / length
    mu_h_global = float(math.hypot(mu_x_global, mu_y_global))

    eff_window = int(window_size) if (window_size and window_size > 0 and length >= window_size) else 0
    if eff_window > 0:
        best_mag = -1.0
        for start in range(length - eff_window + 1):
            mx_w = sum(h_values[k] * math.cos(angles_rad[k]) for k in range(start, start + eff_window)) / eff_window
            my_w = sum(h_values[k] * math.sin(angles_rad[k]) for k in range(start, start + eff_window)) / eff_window
            best_mag = max(best_mag, math.hypot(mx_w, my_w))
        mu_h_mag = float(best_mag)
        phi_apolar_deg = float(math.degrees(math.atan2(mu_y_global, mu_x_global)) % 360.0)
        phi_polar_deg = float((phi_apolar_deg + 180.0) % 360.0)
        phi_apolar_rad = math.radians(phi_apolar_deg)
        mu_x = float(mu_h_mag * math.cos(phi_apolar_rad))
        mu_y = float(mu_h_mag * math.sin(phi_apolar_rad))
    else:
        mu_h_mag = mu_h_global
        phi_apolar_deg = float(math.degrees(math.atan2(mu_y_global, mu_x_global)) % 360.0)
        phi_polar_deg = float((phi_apolar_deg + 180.0) % 360.0)
        mu_x = float(mu_x_global)
        mu_y = float(mu_y_global)

    wheel_points: List[ResidueWheelPoint] = []
    for i, aa in enumerate(canonical_sequence):
        pos_1 = i + 1
        ang_deg = angles_deg[i]
        ang_rad = angles_rad[i]
        ring_layer = i // 18
        radius = 1.0 + 0.22 * ring_layer + 0.008 * (i % 18)
        is_mod = pos_1 in non_nat_map
        mod_code = non_nat_map.get(pos_1, "")
        mod_name = nnaa_defs.get(mod_code, {}).get("name", mod_code) if is_mod else ""
        cat = (
            nnaa_defs.get(mod_code, {}).get("category", AA_CATEGORY.get(aa, "polar_neutral"))
            if is_mod
            else AA_CATEGORY.get(aa, "polar_neutral")
        )
        wheel_points.append(
            ResidueWheelPoint(
                index=pos_1,
                token=tokens[i],
                canonical_aa=aa,
                angle_deg=float(ang_deg),
                angle_rad=float(ang_rad),
                x=float(radius * math.cos(ang_rad)),
                y=float(radius * math.sin(ang_rad)),
                hydrophobicity=h_values[i],
                category=cat,
                delta_phi_polar_deg=_angular_distance_deg(ang_deg, phi_polar_deg),
                delta_phi_apolar_deg=_angular_distance_deg(ang_deg, phi_apolar_deg),
                is_locked=(pos_1 in locked_set),
                is_modified=is_mod,
                modification_name=mod_name,
            )
        )

    helix_frac = sum(1 for aa in canonical_sequence if aa in "VIYFWL") / length
    turn_frac = sum(1 for aa in canonical_sequence if aa in "NPGS") / length
    sheet_frac = sum(1 for aa in canonical_sequence if aa in "EMAL") / length
    n_mod = chem_info.n_term_mod if chem_info else None
    c_mod = chem_info.c_term_mod if chem_info else None

    return HelicalVectorResult(
        angle_step_deg=angle_step_deg,
        mu_h=mu_h_mag,
        mu_h_global=mu_h_global,
        mu_h_window_size=eff_window,
        mu_x=mu_x,
        mu_y=mu_y,
        phi_apolar_deg=phi_apolar_deg,
        phi_polar_deg=phi_polar_deg,
        helix_propensity_pct=estimate_helix_propensity(
            canonical_sequence,
            n_term_mod=n_mod,
            c_term_mod=c_mod,
            non_natural_positions=non_nat_map,
        ),
        sec_struct_helix_frac=float(helix_frac),
        sec_struct_turn_frac=float(turn_frac),
        sec_struct_sheet_frac=float(sheet_frac),
        conformational_warnings=detect_conformational_warnings(canonical_sequence, non_natural_positions=non_nat_map),
        wheel_points=wheel_points,
    )


def _compute_modified_mw(
    seq: str,
    eff_n_term: Optional[str],
    eff_c_term: Optional[str],
    non_nat_map: Dict[int, str],
    term_defs: Dict[str, Any],
    nnaa_defs: Dict[str, Any],
) -> float:
    mw = sum(AA_RESIDUE_MASS.get(aa, 110.0) for aa in seq) + WATER_MASS
    if eff_n_term and eff_n_term in term_defs.get("n_term", {}):
        mw += float(term_defs["n_term"][eff_n_term].get("delta_mw", 0.0))
    if eff_c_term and eff_c_term in term_defs.get("c_term", {}):
        mw += float(term_defs["c_term"][eff_c_term].get("delta_mw", 0.0))
    for mod_code in non_nat_map.values():
        if mod_code in nnaa_defs:
            mw += float(nnaa_defs[mod_code].get("delta_mw_vs_canonical", 0.0))
    return float(mw)


def _compute_hydro_and_class_metrics(
    seq: str,
    non_nat_map: Dict[int, str],
    nnaa_defs: Dict[str, Any],
) -> Tuple[float, float, float, int, int, int]:
    length = len(seq)
    eis_vals: List[float] = []
    kd_vals: List[float] = []
    hydro_count = 0
    n_basic = 0
    n_acidic = 0
    n_polar = 0

    for i, aa in enumerate(seq):
        mod_code = non_nat_map.get(i + 1)
        if mod_code and mod_code in nnaa_defs:
            m_def = nnaa_defs[mod_code]
            eis_vals.append(float(m_def.get("eisenberg_hydrophobicity", EISENBERG_SCALE.get(aa, 0.0))))
            kd_vals.append(
                float(m_def.get("kyte_doolittle", _NNAA_KD_DEFAULTS.get(mod_code, KYTE_DOOLITTLE_SCALE.get(aa, 0.0))))
            )
            cat = m_def.get("category", AA_CATEGORY.get(aa, "polar_neutral"))
            hydro_count += int(cat == "hydrophobic")
            n_basic += int(cat == "basic")
            n_acidic += int(cat == "acidic")
            n_polar += int(cat not in ("hydrophobic", "basic", "acidic"))
        else:
            eis_vals.append(float(EISENBERG_SCALE.get(aa, 0.0)))
            kd_vals.append(float(KYTE_DOOLITTLE_SCALE.get(aa, 0.0)))
            hydro_count += int(aa in HYDROPHOBIC_RESIDUES)
            n_basic += int(aa in ("K", "R", "H"))
            n_acidic += int(aa in ("D", "E"))
            n_polar += int(aa in ("S", "T", "N", "Q", "Y", "C", "G"))

    return (
        float(sum(kd_vals) / length),
        float(sum(eis_vals) / length),
        float(hydro_count / length),
        n_basic,
        n_acidic,
        n_polar,
    )


def compute_descriptors(
    canonical_sequence: str,
    chem_info: Optional[ChemicalModInfo] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> PhysicochemicalDescriptors:
    """Calcula los descriptores fisicoquímicos 1D/2D del Módulo 1 propagando extremos y NNAAs."""
    seq = canonical_sequence.strip().upper()
    length = len(seq)
    if length == 0:
        return PhysicochemicalDescriptors()

    eff_n_term = n_term_mod if n_term_mod is not None else (chem_info.n_term_mod if chem_info else None)
    eff_c_term = c_term_mod if c_term_mod is not None else (chem_info.c_term_mod if chem_info else None)
    non_nat_map = (
        dict(non_natural_positions)
        if non_natural_positions is not None
        else (dict(chem_info.non_natural_positions) if chem_info else {})
    )

    term_defs = (monomer_dict or {}).get("terminal_modifications", {})
    nnaa_defs = (monomer_dict or {}).get("non_natural_monomers", {})
    mw = _compute_modified_mw(seq, eff_n_term, eff_c_term, non_nat_map, term_defs, nnaa_defs)

    q_ph7_4, q_ph7_0, q_ph6_4 = (
        calculate_net_charge(
            seq,
            ph=ph_val,
            pka_scale=PKA_LEHNINGER,
            n_term_mod=eff_n_term,
            c_term_mod=eff_c_term,
            non_natural_positions=non_nat_map,
            monomer_dict=monomer_dict,
        )
        for ph_val in (7.4, 7.0, 6.4)
    )
    pi_val = calculate_isoelectric_point(
        seq,
        pka_scale=PKA_EMBOSS,
        n_term_mod=eff_n_term,
        c_term_mod=eff_c_term,
        non_natural_positions=non_nat_map,
        monomer_dict=monomer_dict,
    )

    x_a = 100.0 * seq.count("A") / length
    x_v = 100.0 * seq.count("V") / length
    x_il = 100.0 * (seq.count("I") + seq.count("L")) / length
    aliphatic_index = float(x_a + 2.9 * x_v + 3.9 * x_il)

    gravy, hydro_eis, hydro_ratio, n_basic, n_acidic, n_polar = _compute_hydro_and_class_metrics(
        seq, non_nat_map, nnaa_defs
    )
    boman_index = float(sum(BOMAN_SCALE.get(aa, 0.0) for aa in seq) / length)
    instability_index = calculate_instability_index(seq)
    aromaticity = float(sum(seq.count(aa) for aa in ("F", "W", "Y")) / length)
    flexibility_avg = float(sum(VIHINEN_FLEXIBILITY_SCALE.get(aa, 1.0) for aa in seq) / length)

    aa_counts = {aa: seq.count(aa) for aa in STANDARD_AAS}
    aa_frequencies = {aa: round(count / length, 4) for aa, count in aa_counts.items()}
    shannon_entropy = -sum((c / length) * math.log2(c / length) for c in aa_counts.values() if c > 0)

    n_kr = seq.count("K") + seq.count("R")
    half_life_min, non_polar_pct = calculate_cavaco_half_life(seq, pi_val)

    return PhysicochemicalDescriptors(
        length=length,
        mw=mw,
        pi=float(pi_val),
        net_charge_ph7_4=float(q_ph7_4),
        net_charge_ph7_0=float(q_ph7_0),
        net_charge_ph6_4=float(q_ph6_4),
        delta_charge_tumor_blood=float(q_ph6_4 - q_ph7_4),
        charge_density=float(q_ph7_4 / length),
        aliphatic_index=aliphatic_index,
        gravy=gravy,
        hydrophobicity_eisenberg=hydro_eis,
        hydrophobic_ratio=hydro_ratio,
        boman_index=boman_index,
        instability_index=instability_index,
        aromaticity=aromaticity,
        flexibility_avg=flexibility_avg,
        shannon_entropy=float(shannon_entropy),
        extinction_coeff_reduced=float(seq.count("Y") * 1490 + seq.count("W") * 5500),
        biosynthesis_energy_cost=float(sum(AKASHI_ENERGY_COST.get(aa, 20.0) for aa in seq) / length),
        basic_fraction=float(n_basic / length),
        acidic_fraction=float(n_acidic / length),
        polar_neutral_fraction=float(n_polar / length),
        k_to_r_ratio=float(seq.count("K") / n_kr) if n_kr > 0 else 0.0,
        half_life_min=half_life_min,
        non_polar_pct=non_polar_pct,
        aa_counts=aa_counts,
        aa_frequencies=aa_frequencies,
    )


def enrich_peptide_record(
    record: PeptideRecord,
    monomer_dict: Optional[Dict[str, dict]] = None,
    preserve_experimental_functional: bool = True,
    use_experimental_reference: bool = False,
    filter_cfg: Optional[FilterConfig] = None,
) -> PeptideRecord:
    """Calcula y adjunta descriptores M1, vector helicoidal, desarrollabilidad y predicción M2."""
    from src.functional_mod2 import evaluate_peptide_functional

    record.descriptors = compute_descriptors(
        record.canonical_sequence,
        chem_info=record.chem_info,
        monomer_dict=monomer_dict,
    )
    record.helical = compute_helical_vector(
        record.canonical_sequence,
        angle_step_deg=100.0,
        locked_positions=record.locked_positions,
        chem_info=record.chem_info,
        monomer_dict=monomer_dict,
    )
    record.developability = compute_developability(
        record.canonical_sequence,
        net_charge_ph7_4=record.descriptors.net_charge_ph7_4,
        hydrophobic_ratio=record.descriptors.hydrophobic_ratio,
        n_term_mod=record.chem_info.n_term_mod,
        non_natural_positions=record.chem_info.non_natural_positions,
    )
    has_d_aa = any(
        str(code).lower().startswith("d") and len(str(code)) == 2
        for code in (record.chem_info.non_natural_positions or {}).values()
    )
    existing_exp_snapshot: Optional[Dict[str, float]] = None
    if preserve_experimental_functional and record.functional.is_experimental_ref and record.functional.acp_score > 0:
        existing_exp_snapshot = {
            "acp_score": float(record.functional.acp_score),
            "amp_probability": float(record.functional.amp_probability),
            "toxicity_prob": float(record.functional.toxicity_prob),
            "hemolysis_prob": float(record.functional.hemolysis_prob),
            "hc50_um": float(record.functional.hc50_um),
        }

    record.functional = evaluate_peptide_functional(
        descriptors=record.descriptors,
        helical=record.helical,
        canonical_sequence=record.canonical_sequence,
        n_term_mod=record.chem_info.n_term_mod,
        c_term_mod=record.chem_info.c_term_mod,
        has_d_amino_acids=has_d_aa,
        non_natural_positions=record.chem_info.non_natural_positions,
        developability=record.developability,
        filter_cfg=filter_cfg,
        is_experimental_ref=record.functional.is_experimental_ref,
        use_experimental_reference=use_experimental_reference,
    )
    if existing_exp_snapshot is not None:
        record.functional.experimental_reference = existing_exp_snapshot
    return record


def records_to_dataframe(records: Sequence[PeptideRecord]) -> pd.DataFrame:
    """Convierte una secuencia de PeptideRecord en un DataFrame de Pandas."""
    if not records:
        return pd.DataFrame()
    return pd.DataFrame([r.to_flat_dict() for r in records])
