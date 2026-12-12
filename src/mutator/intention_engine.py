"""
Motor A (Mutador Guiado por Intencionalidad Fisicoquímica), tabla de cruce M1+M2+M3
y guía posicional de conservación no bloqueante.
"""

from __future__ import annotations

import itertools
import logging
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.database_mod3 import find_nearest_neighbors
from src.descriptors_mod1 import compute_helical_vector, enrich_peptide_record
from src.embeddings_plm import PLMEmbeddingEngine, get_default_plm_engine
from src.ingest_panel0 import load_monomer_dictionary
from src.models import (
    FilterConfig,
    MutantCandidate,
    PeptideRecord,
)
from src.mutator.alphabet import (
    INTENTION_MODES,
    _build_mutant_record,
    compute_mutations_list,
)

logger = logging.getLogger(__name__)


def build_cross_module_summary_df(
    pool_records: Sequence[PeptideRecord],
    db_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Construye la tabla unificada de cruce (Descriptores M1 + Predicción M2 + Vecindario M3)
    para facilitar la selección racional de secuencias semilla en el Panel 4.
    """
    rows: List[Dict[str, Any]] = []
    for rec in pool_records:
        flat = rec.to_flat_dict()
        nearest_name = "-"
        nearest_cat = "-"
        nearest_dist = np.nan
        nearest_ident = np.nan

        if db_df is not None and not db_df.empty:
            hits = find_nearest_neighbors(rec, db_df, k=1)
            if hits:
                top_hit = hits[0]
                nearest_name = f"{top_hit.neighbor_name} ({top_hit.source_db})"
                nearest_cat = top_hit.activity_category
                nearest_dist = top_hit.descriptor_distance
                nearest_ident = top_hit.sequence_identity_pct

        rows.append(
            {
                "id": rec.id,
                "name": rec.name,
                "generation": f"Gen_{rec.generation}",
                "origin_module": rec.origin_module,
                "viability_status": flat["viability_status"],
                "desirability_score": flat["desirability_score"],
                "selectivity_index": flat["selectivity_index"],
                "length": flat["length"],
                "mw": flat["mw"],
                "net_charge_ph7_4": flat["net_charge_ph7_4"],
                "mu_h": flat["mu_h"],
                "hydrophobic_ratio": flat["hydrophobic_ratio"],
                "aliphatic_index": flat["aliphatic_index"],
                "boman_index": flat["boman_index"],
                "acp_score": flat["acp_score"],
                "acp_ensemble_prob": flat["acp_ensemble_prob"],
                "amp_ensemble_prob": flat["amp_ensemble_prob"],
                "hc50_um": flat["hc50_um"],
                "tox_hemo_sum": flat["tox_hemo_sum"],
                "half_life_min": flat["half_life_min"],
                "nearest_db_peptide": nearest_name,
                "nearest_db_category": nearest_cat,
                "nearest_db_dist_m1": nearest_dist,
                "nearest_db_identity_pct": nearest_ident,
                "locked_positions": flat["locked_positions"],
                "canonical_sequence": rec.canonical_sequence,
            }
        )
    return pd.DataFrame(rows)


def _build_merci_position_map(seq: str, merci_motifs: Sequence[str]) -> Dict[int, List[str]]:
    merci_pos_map: Dict[int, List[str]] = {i: [] for i in range(1, len(seq) + 1)}
    for motif in merci_motifs:
        if not motif:
            continue
        start = 0
        while (idx := seq.find(motif, start)) != -1:
            for p in range(idx + 1, idx + len(motif) + 1):
                if p in merci_pos_map:
                    merci_pos_map[p].append(motif)
            start = idx + 1
    return merci_pos_map


def _classify_wheel_hemisphere(pt: Any, polar_angle_limit_deg: float) -> str:
    if pt.delta_phi_polar_deg <= polar_angle_limit_deg:
        return "🔵 Cara Polar"
    if pt.delta_phi_apolar_deg <= polar_angle_limit_deg:
        return "⬜ Cara Apolar (Gris)"
    return "↔️ Interfaz Lateral"


def _compute_biophysical_pos_notes(
    seq: str,
    pt: Any,
    hemisphere: str,
    merci_here: Sequence[str],
) -> Tuple[float, List[str]]:
    pos = pt.index
    aa = pt.canonical_aa
    biophys_cons = 0.35
    notes_list: List[str] = []
    if pos <= 4 and any(aa_n in seq[:4] for aa_n in ("F", "W", "Y")):
        biophys_cons += 0.35
        notes_list.append("Ancla N-terminal hidrofóbica/aromática")
    if aa in ("G", "P") and 8 <= pos <= len(seq) - 4:
        biophys_cons += 0.25
        notes_list.append("Bisagra/codo conformacional")
    if merci_here:
        biophys_cons += 0.20
        notes_list.append(f"Motivo MERCI ({','.join(merci_here)})")
    if hemisphere == "🔵 Cara Polar" and aa not in ("K", "R"):
        notes_list.append("Candidato ideal para mutación catiónica (-> K/R)")
    elif hemisphere == "⬜ Cara Apolar (Gris)" and aa in ("D", "E", "K", "R", "N", "Q"):
        notes_list.append("Residuo polar en cara apolar (mutable a L/I/V/A)")
    return round(min(0.99, biophys_cons), 2), notes_list


def compute_positional_conservation_guide(
    seed_record: PeptideRecord,
    polar_angle_limit_deg: float = 70.0,
    use_esm2: bool = False,
    plm_engine: Optional[PLMEmbeddingEngine] = None,
) -> pd.DataFrame:
    """
    Genera una tabla posicional detallada para la secuencia semilla que muestra:
    - Ángulo en la rueda helicoidal (δ_i), Δφ al centro polar y Δφ al centro apolar.
    - Hemisferio helicoidal ('Cara Polar', 'Cara Apolar', 'Interfaz Lateral').
    - Anotación informativa no bloqueante de motivos MERCI + conservación biofísica heurística
      o **conservación real zero-shot de ESM-2 (MLM entropía + top sustituciones LLR)** cuando `use_esm2=True`.
    """
    seq = seed_record.canonical_sequence
    locked_set = set(seed_record.locked_positions or [])
    esm2_pos_map: Dict[int, Dict[str, Any]] = {}
    esm2_source_label = "Heurística Biofísica Local"
    if use_esm2 and seq:
        prof = (plm_engine or get_default_plm_engine()).compute_zero_shot_conservation(seq)
        if prof.get("positions"):
            esm2_source_label = str(prof.get("source", "ESM2_ZeroShot"))
            esm2_pos_map = {int(p["position"]): p for p in prof["positions"]}

    merci_pos_map = _build_merci_position_map(seq, seed_record.functional.merci_acp_motifs or [])
    rows: List[Dict[str, Any]] = []
    for pt in seed_record.helical.wheel_points:
        pos = pt.index
        hemisphere = _classify_wheel_hemisphere(pt, polar_angle_limit_deg)
        biophys_val, notes_list = _compute_biophysical_pos_notes(
            seq, pt, hemisphere, merci_pos_map.get(pos, [])
        )
        row_item: Dict[str, Any] = {
            "Posición (i)": pos,
            "Residuo": pt.token,
            "Canónico": pt.canonical_aa,
            "Categoría": pt.category,
            "Ángulo δ_i (°)": round(pt.angle_deg, 1),
            "Δφ Centro Polar (°)": round(pt.delta_phi_polar_deg, 1),
            "Δφ Centro Apolar (°)": round(pt.delta_phi_apolar_deg, 1),
            "Hemisferio Helicoidal": hemisphere,
            "H (Eisenberg)": round(pt.hydrophobicity, 2),
            "Guía Biofísica Heurística": biophys_val,
        }
        if esm2_pos_map and pos in esm2_pos_map:
            ep = esm2_pos_map[pos]
            top_subs = ep.get("top_substitutions") or []
            row_item["Conservación ESM-2"] = float(ep.get("conservation_score", 0.0))
            row_item["Entropía ESM-2 (bits)"] = float(ep.get("entropy_bits", 0.0))
            row_item["Top Mutaciones ESM-2 (LLR)"] = ", ".join(
                f"{aa_sub}({llr:+.2f})" for aa_sub, llr in top_subs
            )
            row_item["Fuente Guía"] = esm2_source_label

        row_item["Sugerencia Racional (No Bloqueante)"] = " | ".join(notes_list) if notes_list else "Posición libre"
        row_item["Estado Bloqueo Manual"] = "🔒 Bloqueado" if pos in locked_set else "🔓 Libre"
        rows.append(row_item)
    return pd.DataFrame(rows)


def _collect_esm2_guided_substitutions(
    seed_record: PeptideRecord,
    locked_set: set[int],
    polar_angle_limit_deg: float,
    cat_choices: List[str],
    plm_engine: Optional[PLMEmbeddingEngine],
) -> Dict[int, List[Tuple[str, float]]]:
    base_seq = seed_record.canonical_sequence
    pos_substitutions: Dict[int, List[Tuple[str, float]]] = {}
    prof = (plm_engine or get_default_plm_engine()).compute_zero_shot_conservation(base_seq, top_k_suggestions=3)
    for ep in prof.get("positions") or []:
        pos = int(ep["position"])
        if pos in locked_set:
            continue
        subs_llr = [
            (str(aa_s), float(llr) + 2.0)
            for aa_s, llr in (ep.get("top_substitutions") or [])
            if str(aa_s) != base_seq[pos - 1]
        ]
        if subs_llr:
            pos_substitutions[pos] = subs_llr[:2]
    if pos_substitutions:
        return pos_substitutions
    for pt in seed_record.helical.wheel_points:
        if pt.index not in locked_set and pt.delta_phi_polar_deg <= polar_angle_limit_deg and pt.canonical_aa not in ("K", "R"):
            pos_substitutions[pt.index] = [(aa, 2.0) for aa in cat_choices if aa != pt.canonical_aa]
    return pos_substitutions


def _subs_increase_cationicity(
    pt: Any,
    polar_angle_limit_deg: float,
    cat_choices: List[str],
) -> List[Tuple[str, float]]:
    if pt.delta_phi_polar_deg > polar_angle_limit_deg:
        return []
    curr_aa = pt.canonical_aa
    if curr_aa in ("D", "E"):
        base_prio = 3.0
    elif curr_aa in ("N", "Q", "S", "T", "Y", "G", "H"):
        base_prio = 2.4
    elif curr_aa in ("A", "V", "I", "L", "M", "F", "W", "C", "P"):
        base_prio = 1.9
    else:
        base_prio = 0.6
    bonus = 0.5 * (polar_angle_limit_deg - pt.delta_phi_polar_deg) / polar_angle_limit_deg
    return [(target_aa, base_prio + bonus) for target_aa in cat_choices if target_aa != curr_aa]


def _subs_maximize_amphipathicity(
    pt: Any,
    polar_angle_limit_deg: float,
    cat_choices: List[str],
) -> List[Tuple[str, float]]:
    curr_aa = pt.canonical_aa
    if pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa not in ("K", "R"):
        return [(aa, 2.5) for aa in cat_choices if aa != curr_aa]
    if pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in (
        "D", "E", "K", "R", "H", "N", "Q", "S", "T", "G", "P"
    ):
        return [("L", 2.6), ("I", 2.5), ("A", 2.2), ("F", 2.1)]
    return []


def _subs_modulate_apolar(
    pt: Any,
    polar_angle_limit_deg: float,
    cat_choices: List[str],
) -> List[Tuple[str, float]]:
    curr_aa = pt.canonical_aa
    if pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in ("W", "F", "L", "M", "Y"):
        return [("A", 2.5), ("V", 2.4), ("I", 2.2)]
    if pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa not in ("K", "R"):
        return [(cat_choices[0], 1.8)]
    return []


def _subs_extend_half_life(
    pt: Any,
    base_seq: str,
    polar_angle_limit_deg: float,
    cat_choices: List[str],
) -> List[Tuple[str, float]]:
    curr_aa = pt.canonical_aa
    if curr_aa == "W":
        return [("F", 3.2), ("L", 3.0), ("Y", 2.8)] if pt.delta_phi_apolar_deg <= 90.0 else [("Y", 3.0), (cat_choices[0], 2.5)]
    if pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in ("S", "T", "N", "Q", "H", "G"):
        return [("Y", 2.6), ("A", 2.4), ("L", 2.3)]
    if pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa in ("D", "E", "S", "T", "N", "Q", "H", "G"):
        return [("Y", 2.5), ("A", 2.0), (cat_choices[0], 1.8)]
    if curr_aa in ("V", "I", "F") and pt.delta_phi_apolar_deg <= 95.0 and base_seq.count("Y") < 2:
        return [("Y", 2.2), ("L", 1.9)]
    return []


def _collect_intention_substitutions(
    seed_record: PeptideRecord,
    intention_mode: str,
    locked_set: set[int],
    polar_angle_limit_deg: float,
    cat_choices: List[str],
    plm_engine: Optional[PLMEmbeddingEngine],
) -> Dict[int, List[Tuple[str, float]]]:
    """Construye el mapa `{pos_1based: [(new_aa, priority_score), ...]}` según la intención elegida."""
    if intention_mode == "esm2_evolutionary_guided":
        return _collect_esm2_guided_substitutions(
            seed_record, locked_set, polar_angle_limit_deg, cat_choices, plm_engine
        )

    base_seq = seed_record.canonical_sequence
    pos_substitutions: Dict[int, List[Tuple[str, float]]] = {}
    for pt in seed_record.helical.wheel_points:
        if pt.index in locked_set:
            continue
        if intention_mode == "increase_cationicity_polar":
            subs = _subs_increase_cationicity(pt, polar_angle_limit_deg, cat_choices)
        elif intention_mode == "maximize_amphipathicity_muh":
            subs = _subs_maximize_amphipathicity(pt, polar_angle_limit_deg, cat_choices)
        elif intention_mode == "modulate_apolar_hydrophobicity":
            subs = _subs_modulate_apolar(pt, polar_angle_limit_deg, cat_choices)
        elif intention_mode == "extend_half_life_cavaco":
            subs = _subs_extend_half_life(pt, base_seq, polar_angle_limit_deg, cat_choices)
        else:
            subs = []
        if subs:
            pos_substitutions[pt.index] = subs

    if not pos_substitutions and intention_mode in ("increase_cationicity_polar", "maximize_amphipathicity_muh"):
        logger.warning(
            "Motor A amplió el límite polar a <= 105° para %s por ausencia de posiciones editables en <= %.1f°",
            seed_record.name,
            polar_angle_limit_deg,
        )
        for pt in seed_record.helical.wheel_points:
            if pt.index not in locked_set and pt.delta_phi_polar_deg <= 105.0:
                subs = [(aa, 1.5) for aa in cat_choices if aa != pt.canonical_aa]
                if subs:
                    pos_substitutions[pt.index] = subs
    return pos_substitutions


def _run_diastereomeric_d_scan(
    seed_record: PeptideRecord,
    intention_mode: str,
    max_mut: int,
    locked_set: set[int],
    polar_angle_limit_deg: float,
    max_candidates: int,
    monomer_dict: Dict[str, Any],
    filter_cfg: FilterConfig,
) -> List[MutantCandidate]:
    """Ejecuta el escaneo diastereomérico dirigido (1..3 D-aa en la cara apolar)."""
    base_seq = seed_record.canonical_sequence
    apolar_pts = [
        pt
        for pt in seed_record.helical.wheel_points
        if pt.index not in locked_set
        and pt.delta_phi_apolar_deg <= max(polar_angle_limit_deg, 80.0)
        and pt.canonical_aa != "G"
        and not str((seed_record.chem_info.non_natural_positions or {}).get(pt.index, "")).startswith("d")
    ]
    apolar_pts.sort(key=lambda p: p.delta_phi_apolar_deg)
    chosen_pts = apolar_pts[:8]
    d_candidates: List[MutantCandidate] = []
    base_nnaas = dict(seed_record.chem_info.non_natural_positions or {})
    max_d = min(3, max_mut, len(chosen_pts))

    base_mu_h = seed_record.helical.mu_h
    base_charge = seed_record.descriptors.net_charge_ph7_4
    base_hr = seed_record.descriptors.hydrophobic_ratio
    base_acp = seed_record.functional.acp_score
    base_hc50 = seed_record.functional.hc50_um
    base_hl = seed_record.functional.half_life_min

    for k_d in range(1, max_d + 1):
        for combo in itertools.combinations(chosen_pts, k_d):
            new_nnaas = dict(base_nnaas)
            mut_labels: List[str] = []
            mut_positions: List[int] = []
            for pt in combo:
                d_code = f"d{pt.canonical_aa}"
                new_nnaas[pt.index] = d_code
                mut_labels.append(f"{pt.canonical_aa}{pt.index}[{d_code}]")
                mut_positions.append(pt.index)
            rec = _build_mutant_record(
                parent_record=seed_record,
                mutant_seq=base_seq,
                engine_origin="Panel4_MotorA_Diastereomer",
                name_suffix="D_" + "_".join(f"{pt.canonical_aa}{pt.index}" for pt in combo),
                notes=f"Motor A (Escaneo Diastereomérico D-aa apolar): {', '.join(mut_labels)}",
                monomer_dict=monomer_dict,
                filter_cfg=filter_cfg,
                non_natural_positions_override=new_nnaas,
            )
            d_hc50 = round(rec.functional.hc50_um - base_hc50, 1)
            d_hl = round(rec.functional.half_life_min - base_hl, 2)
            rationale = (
                f"Diastereómero apolar ({', '.join(mut_labels)}): "
                f"ΔHC50={d_hc50:+.1f} µM, Δt1/2={d_hl:+.1f} min, "
                f"Protección proteólisis={rec.developability.proteolysis_protection_pct:.1f}%."
            )
            d_candidates.append(
                MutantCandidate(
                    record=rec,
                    parent_id=seed_record.id,
                    parent_name=seed_record.name,
                    parent_sequence=base_seq,
                    mutations=mut_labels,
                    mutated_positions=mut_positions,
                    hamming_distance=len(mut_labels),
                    engine_type="MotorA_Physicochemical",
                    intention_or_target=INTENTION_MODES[intention_mode],
                    delta_charge=round(rec.descriptors.net_charge_ph7_4 - base_charge, 2),
                    delta_mu_h=round(rec.helical.mu_h - base_mu_h, 3),
                    delta_hydrophobic_ratio=round(rec.descriptors.hydrophobic_ratio - base_hr, 3),
                    delta_acp_score=round(rec.functional.acp_score - base_acp, 2),
                    delta_hc50_um=d_hc50,
                    delta_half_life_min=d_hl,
                    target_distance_xy=0.0,
                    within_target_tolerance=rec.functional.passes_exclusion_filters,
                    pareto_rank=1 if (rec.functional.passes_exclusion_filters and rec.developability.developability_pass) else 2,
                    crowding_distance=round(rec.functional.desirability_score, 3),
                    rationale=rationale,
                )
            )
            if len(d_candidates) >= 45:
                break
        if len(d_candidates) >= 45:
            break

    d_candidates.sort(
        key=lambda c: (
            c.record.functional.passes_exclusion_filters,
            c.record.developability.developability_pass,
            c.delta_hc50_um,
            c.delta_half_life_min,
            c.record.functional.desirability_score,
        ),
        reverse=True,
    )
    return d_candidates[:max_candidates]


def _sample_stratified_sequences(
    base_seq: str,
    pos_substitutions: Dict[int, List[Tuple[str, float]]],
    max_mut: int,
    intention_mode: str,
) -> Dict[str, str]:
    """Muestreo estratificado determinista por `k = 1..max_mut` sobre las mejores posiciones."""
    sorted_positions = sorted(
        pos_substitutions.keys(),
        key=lambda p: max(s[1] for s in pos_substitutions[p]),
        reverse=True,
    )[:10]

    candidate_seqs: Dict[str, str] = {}
    max_k = min(max_mut, len(sorted_positions))
    per_k_budget = max(14, 120 // max(max_k, 1))
    det_rng = random.Random(42)  # noqa: S311  # deterministic scientific PRNG

    for k_mut in range(1, max_k + 1):
        added_k = 0
        all_combos = list(itertools.combinations(sorted_positions, k_mut))
        if len(all_combos) > per_k_budget:
            top_slice = all_combos[: max(4, per_k_budget // 2)]
            rem_slice = all_combos[max(4, per_k_budget // 2) :]
            sampled_combos = top_slice + det_rng.sample(
                rem_slice, min(len(rem_slice), per_k_budget - len(top_slice))
            )
        else:
            sampled_combos = all_combos

        for pos_tuple in sampled_combos:
            aa_options_per_pos = [
                [s[0] for s in sorted(pos_substitutions[p], key=lambda x: -x[1])[:2]]
                for p in pos_tuple
            ]
            for aa_combo in itertools.product(*aa_options_per_pos):
                seq_list = list(base_seq)
                for p_idx, new_aa in zip(pos_tuple, aa_combo, strict=False):
                    seq_list[p_idx - 1] = new_aa
                new_seq = "".join(seq_list)
                if new_seq != base_seq and new_seq not in candidate_seqs:
                    candidate_seqs[new_seq] = intention_mode
                    added_k += 1
                if added_k >= per_k_budget:
                    break
            if added_k >= per_k_budget:
                break
    return candidate_seqs


def _sort_candidates_by_intention(evaluated_candidates: List[MutantCandidate], intention_mode: str) -> None:
    """Ordena in-place los candidatos de Motor A según la intención fisicoquímica seleccionada."""
    if intention_mode == "increase_cationicity_polar":
        evaluated_candidates.sort(
            key=lambda c: (
                c.record.functional.passes_exclusion_filters,
                c.record.developability.developability_pass,
                c.delta_charge > 0,
                c.delta_mu_h >= -0.005,
                c.record.functional.desirability_score + 0.15 * c.delta_charge + 0.4 * c.delta_mu_h,
            ),
            reverse=True,
        )
    elif intention_mode == "maximize_amphipathicity_muh":
        evaluated_candidates.sort(
            key=lambda c: (
                c.record.functional.passes_exclusion_filters,
                c.record.developability.developability_pass,
                c.delta_mu_h,
                c.record.functional.desirability_score,
            ),
            reverse=True,
        )
    elif intention_mode == "modulate_apolar_hydrophobicity":
        evaluated_candidates.sort(
            key=lambda c: (
                c.record.functional.passes_exclusion_filters,
                c.record.developability.developability_pass,
                c.delta_hc50_um,
                c.record.functional.desirability_score,
            ),
            reverse=True,
        )
    else:
        evaluated_candidates.sort(
            key=lambda c: (
                c.record.functional.passes_exclusion_filters,
                c.record.developability.developability_pass,
                c.delta_half_life_min,
                c.record.functional.desirability_score,
            ),
            reverse=True,
        )


def _select_stratified_top(
    evaluated_candidates: List[MutantCandidate],
    max_candidates: int,
) -> List[MutantCandidate]:
    """Preserva el mejor candidato por estrato Hamming antes de completar por ranking global."""
    if len(evaluated_candidates) <= max_candidates:
        return evaluated_candidates
    selected_idx: List[int] = []
    seen_strata: set[int] = set()
    for idx, cand in enumerate(evaluated_candidates):
        if cand.hamming_distance not in seen_strata:
            seen_strata.add(cand.hamming_distance)
            selected_idx.append(idx)
        if len(selected_idx) >= max_candidates:
            break
    chosen = set(selected_idx)
    for idx in range(len(evaluated_candidates)):
        if len(selected_idx) >= max_candidates:
            break
        if idx not in chosen:
            selected_idx.append(idx)
            chosen.add(idx)
    selected_idx.sort()
    return [evaluated_candidates[idx] for idx in selected_idx]


def run_physicochemical_intention_mutator(
    seed_record: PeptideRecord,
    intention_mode: str = "increase_cationicity_polar",
    max_mutations: int = 5,
    locked_positions: Optional[Sequence[int]] = None,
    polar_angle_limit_deg: float = 70.0,
    cationic_preference: str = "KR",
    max_candidates: int = 15,
    monomer_dict: Optional[Dict[str, Any]] = None,
    filter_cfg: Optional[FilterConfig] = None,
    plm_engine: Optional[PLMEmbeddingEngine] = None,
) -> List[MutantCandidate]:
    """
    Motor A: Genera y clasifica variantes mutadas guiadas por intencionalidad fisicoquímica
    sobre la geometría de la hélice alfa (100°/residuo), respetando:
    - Máximo 5 mutaciones simultáneas por ronda (`1 <= d_H <= min(5, max_mutations)`).
    - Respeto absoluto de `locked_positions` (sin bloqueos por defecto).
    - Preservación o mejora del momento hidrofóbico de Eisenberg (`mu_h`).
    """
    if monomer_dict is None:
        monomer_dict = load_monomer_dictionary()
    if filter_cfg is None:
        filter_cfg = FilterConfig()

    max_mut = max(1, min(5, int(max_mutations)))
    locked_set = set(locked_positions if locked_positions is not None else seed_record.locked_positions)
    base_seq = seed_record.canonical_sequence
    if len(base_seq) < 5:
        return []

    if not seed_record.helical.wheel_points or (
        seed_record.functional.acp_score == 0.0 and seed_record.functional.hc50_um == 0.0
    ):
        enrich_peptide_record(seed_record, monomer_dict=monomer_dict)

    if intention_mode == "diastereomeric_d_scan_apolar":
        return _run_diastereomeric_d_scan(
            seed_record=seed_record,
            intention_mode=intention_mode,
            max_mut=max_mut,
            locked_set=locked_set,
            polar_angle_limit_deg=polar_angle_limit_deg,
            max_candidates=max_candidates,
            monomer_dict=monomer_dict,
            filter_cfg=filter_cfg,
        )

    cat_pref = cationic_preference.upper()
    cat_choices = ["K"] if cat_pref == "K" else (["R"] if cat_pref == "R" else ["K", "R"])

    pos_substitutions = _collect_intention_substitutions(
        seed_record=seed_record,
        intention_mode=intention_mode,
        locked_set=locked_set,
        polar_angle_limit_deg=polar_angle_limit_deg,
        cat_choices=cat_choices,
        plm_engine=plm_engine,
    )
    if not pos_substitutions:
        return []

    candidate_seqs = _sample_stratified_sequences(
        base_seq=base_seq,
        pos_substitutions=pos_substitutions,
        max_mut=max_mut,
        intention_mode=intention_mode,
    )

    base_mu_h = seed_record.helical.mu_h
    base_charge = seed_record.descriptors.net_charge_ph7_4
    base_hr = seed_record.descriptors.hydrophobic_ratio
    base_acp = seed_record.functional.acp_score
    base_hc50 = seed_record.functional.hc50_um
    base_hl = seed_record.functional.half_life_min

    evaluated_candidates: List[MutantCandidate] = []
    for new_seq in candidate_seqs:
        hel_check = compute_helical_vector(
            new_seq,
            non_natural_positions={
                pos: mod
                for pos, mod in (seed_record.chem_info.non_natural_positions or {}).items()
                if pos <= len(new_seq) and new_seq[pos - 1] == base_seq[pos - 1]
            },
            monomer_dict=monomer_dict,
        )
        if intention_mode in ("increase_cationicity_polar", "maximize_amphipathicity_muh"):
            if hel_check.mu_h < base_mu_h - 0.04 and len(candidate_seqs) > 5:
                continue

        mut_list, mut_pos = compute_mutations_list(base_seq, new_seq)
        if not (1 <= len(mut_list) <= max_mut):
            continue

        mut_tag = "_".join(mut_list[:3]) + (f"_+{len(mut_list) - 3}" if len(mut_list) > 3 else "")
        rec = _build_mutant_record(
            parent_record=seed_record,
            mutant_seq=new_seq,
            engine_origin="Panel4_MotorA_Intention",
            name_suffix=mut_tag,
            notes=f"Motor A ({intention_mode}): {', '.join(mut_list)}",
            monomer_dict=monomer_dict,
            filter_cfg=filter_cfg,
        )

        d_charge = round(rec.descriptors.net_charge_ph7_4 - base_charge, 2)
        d_muh = round(rec.helical.mu_h - base_mu_h, 3)
        d_acp = round(rec.functional.acp_score - base_acp, 2)
        d_hc50 = round(rec.functional.hc50_um - base_hc50, 1)
        d_hl = round(rec.functional.half_life_min - base_hl, 2)

        rationale = (
            f"Mutaciones en hélice α ({', '.join(mut_list)}): "
            f"ΔCarga={d_charge:+.2f}, ΔμH={d_muh:+.3f}, "
            f"ΔScoreACP={d_acp:+.2f}, ΔHC50={d_hc50:+.1f} µM, Δt1/2={d_hl:+.1f} min, "
            f"Dev={rec.developability.developability_score:.2f}."
        )
        evaluated_candidates.append(
            MutantCandidate(
                record=rec,
                parent_id=seed_record.id,
                parent_name=seed_record.name,
                parent_sequence=base_seq,
                mutations=mut_list,
                mutated_positions=mut_pos,
                hamming_distance=len(mut_list),
                engine_type="MotorA_Physicochemical",
                intention_or_target=INTENTION_MODES.get(intention_mode, intention_mode),
                delta_charge=d_charge,
                delta_mu_h=d_muh,
                delta_hydrophobic_ratio=round(rec.descriptors.hydrophobic_ratio - base_hr, 3),
                delta_acp_score=d_acp,
                delta_hc50_um=d_hc50,
                delta_half_life_min=d_hl,
                target_distance_xy=0.0,
                within_target_tolerance=rec.functional.passes_exclusion_filters,
                pareto_rank=1 if (rec.functional.passes_exclusion_filters and rec.developability.developability_pass) else 2,
                crowding_distance=round(rec.functional.desirability_score, 3),
                rationale=rationale,
            )
        )

    _sort_candidates_by_intention(evaluated_candidates, intention_mode)
    return _select_stratified_top(evaluated_candidates, max_candidates)
