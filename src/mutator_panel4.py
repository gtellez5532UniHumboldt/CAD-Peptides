"""
Panel 4: Rediseño, Cruce Multidimensional, Mutador Dirigido e Infill Mutator NSGA-II (src/mutator_panel4.py).

Implementa:
1. Cruce Multidimensional (M1 + M2 + M3) y guía posicional informativa no bloqueante
   (motivos MERCI + perfil de entropía/conservación estilo ESM-2), manteniendo cero
   bloqueos por defecto (locked_positions = []) para que el usuario elija manualmente.
2. Motor A — Mutador Guiado por Intencionalidad Fisicoquímica (Preservando Anfipaticidad):
   - Calcula el ángulo helicoidal de cada residuo (100°/residuo) y su desfase respecto al
     centro polar (delta_phi_polar_deg) y apolar (delta_phi_apolar_deg).
   - En modo 'increase_cationicity_polar', muta exclusivamente posiciones libres ubicadas en la
     cara polar (delta_phi_polar_deg <= polar_angle_limit_deg, default 70°) hacia K y/o R,
     recalculando el momento hidrofóbico de Eisenberg (mu_h) en cada paso para garantizar que
     la anfipaticidad se mantenga o mejore, respetando el límite estricto de 1 a 5 mutaciones.
   - Soporta además modos para maximizar anfipaticidad (mu_h), modular hidrofobicidad apolar
     (elevar HC50) y extender la vida media proteolítica (ecuación de Cavaco).
3. Motor B — Explorador de Espacios Vacíos (Infill Mutator con pymoo NSGA-II):
   - Dada una coordenada objetivo vacía (X*, Y*) y tolerancia (eps_x, eps_y) en el espacio
     químico 2D, ejecuta el algoritmo genético multiobjetivo NSGA-II (usando `pymoo` si está
     instalado o el motor NSGA-II exacto integrado con Fast Non-Dominated Sorting y Crowding
     Distance) para extrapolar mutantes (1 a 5 mutaciones, respetando bloqueos manuales) que
     minimicen simultáneamente:
       f1: Distancia normalizada hacia (X*, Y*)
       f2: Distancia de Hamming respecto a la secuencia semilla (1..5)
       f3: Riesgo hemolítico/tóxico y falta de potencia (1 - Desirability_M2 + penalización)
4. Cierre del Bucle Cíclico: función `reinject_mutants_into_pool` que actualiza el pool activo
   con `Gen_N+1` y trazabilidad completa de linaje (`id`, `parent_id`, `generation`, `origin_module`).
"""

from __future__ import annotations

import itertools
import math
import random
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.database_mod3 import find_nearest_neighbors
from src.descriptors_mod1 import (
    EISENBERG_SCALE,
    PLOTTABLE_DESCRIPTOR_LABELS,
    compute_descriptors,
    compute_helical_vector,
    enrich_peptide_record,
)
from src.embeddings_plm import PLMEmbeddingEngine, get_default_plm_engine
from src.functional_mod2 import (
    apply_conformal_plm_result_to_record,
    evaluate_peptide_functional,
)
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
    HAS_PYMOO = False


ALL_CANONICAL_AAS: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX: Dict[str, int] = {aa: i for i, aa in enumerate(ALL_CANONICAL_AAS)}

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
    for idx, (a, b) in enumerate(zip(parent_seq, mutant_seq), start=1):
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


# =====================================================================
# 1. CRUCE MULTIDIMENSIONAL (M1 + M2 + M3) Y GUÍA POSICIONAL (SIN BLOQUEO POR DEFECTO)
# =====================================================================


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
    merci_motifs = seed_record.functional.merci_acp_motifs or []

    esm2_pos_map: Dict[int, Dict[str, Any]] = {}
    esm2_source_label = "Heurística Biofísica Local"
    if use_esm2 and seq:
        eng = plm_engine or get_default_plm_engine()
        prof = eng.compute_zero_shot_conservation(seq)
        if prof.get("positions"):
            esm2_source_label = str(prof.get("source", "ESM2_ZeroShot"))
            esm2_pos_map = {int(p["position"]): p for p in prof["positions"]}

    # Identificar qué posiciones 1-based participan en algún motivo MERCI detectado
    merci_pos_map: Dict[int, List[str]] = {i: [] for i in range(1, len(seq) + 1)}
    for motif in merci_motifs:
        start = 0
        while True:
            idx = seq.find(motif, start)
            if idx == -1:
                break
            for p in range(idx + 1, idx + len(motif) + 1):
                if p in merci_pos_map:
                    merci_pos_map[p].append(motif)
            start = idx + 1

    rows: List[Dict[str, Any]] = []
    for pt in seed_record.helical.wheel_points:
        pos = pt.index
        aa = pt.canonical_aa
        if pt.delta_phi_polar_deg <= polar_angle_limit_deg:
            hemisphere = "🔵 Cara Polar"
        elif pt.delta_phi_apolar_deg <= polar_angle_limit_deg:
            hemisphere = "⬜ Cara Apolar (Gris)"
        else:
            hemisphere = "↔️ Interfaz Lateral"

        biophys_cons = 0.35
        notes_list: List[str] = []
        if pos <= 4 and any(aa_n in seq[:4] for aa_n in ("F", "W", "Y")):
            biophys_cons += 0.35
            notes_list.append("Ancla N-terminal hidrofóbica/aromática")
        if aa in ("G", "P") and 8 <= pos <= len(seq) - 4:
            biophys_cons += 0.25
            notes_list.append("Bisagra/codo conformacional")
        if merci_pos_map.get(pos):
            biophys_cons += 0.20
            notes_list.append(f"Motivo MERCI ({','.join(merci_pos_map[pos])})")
        if hemisphere == "🔵 Cara Polar" and aa not in ("K", "R"):
            notes_list.append("Candidato ideal para mutación catiónica (-> K/R)")
        elif hemisphere == "⬜ Cara Apolar (Gris)" and aa in ("D", "E", "K", "R", "N", "Q"):
            notes_list.append("Residuo polar en cara apolar (mutable a L/I/V/A)")

        row_item: Dict[str, Any] = {
            "Posición (i)": pos,
            "Residuo": pt.token,
            "Canónico": aa,
            "Categoría": pt.category,
            "Ángulo δ_i (°)": round(pt.angle_deg, 1),
            "Δφ Centro Polar (°)": round(pt.delta_phi_polar_deg, 1),
            "Δφ Centro Apolar (°)": round(pt.delta_phi_apolar_deg, 1),
            "Hemisferio Helicoidal": hemisphere,
            "H (Eisenberg)": round(pt.hydrophobicity, 2),
            "Guía Biofísica Heurística": round(min(0.99, biophys_cons), 2),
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

        row_item["Sugerencia Racional (No Bloqueante)"] = (
            " | ".join(notes_list) if notes_list else "Posición libre"
        )
        row_item["Estado Bloqueo Manual"] = "🔒 Bloqueado" if pos in locked_set else "🔓 Libre"
        rows.append(row_item)
    return pd.DataFrame(rows)


# =====================================================================
# 2. MOTOR A — MUTADOR GUIADO POR INTENCIONALIDAD FISICOQUÍMICA
# =====================================================================


def run_physicochemical_intention_mutator(
    seed_record: PeptideRecord,
    intention_mode: str = "increase_cationicity_polar",
    max_mutations: int = 5,
    locked_positions: Optional[Sequence[int]] = None,
    polar_angle_limit_deg: float = 70.0,
    cationic_preference: str = "KR",  # 'KR', 'K', 'R'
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
    n_res = len(base_seq)
    if n_res < 5:
        return []

    # Asegurar que el registro semilla tenga calculados descriptores y vector helicoidal
    if not seed_record.helical.wheel_points or (
        seed_record.functional.acp_score == 0.0 and seed_record.functional.hc50_um == 0.0
    ):
        enrich_peptide_record(seed_record, monomer_dict=monomer_dict)

    cat_choices: List[str]
    if cationic_preference.upper() == "K":
        cat_choices = ["K"]
    elif cationic_preference.upper() == "R":
        cat_choices = ["R"]
    else:
        cat_choices = ["K", "R"]

    # Construir diccionario de sustituciones candidatas por posición 1-based: {pos: [(new_aa, priority_score), ...]}
    pos_substitutions: Dict[int, List[Tuple[str, float]]] = {}

    for pt in seed_record.helical.wheel_points:
        pos = pt.index
        if pos in locked_set:
            continue
        curr_aa = pt.canonical_aa

        if intention_mode == "increase_cationicity_polar":
            # Regla estricta: filtrar EXCLUSIVAMENTE posiciones no bloqueadas en el hemisferio polar
            if pt.delta_phi_polar_deg <= polar_angle_limit_deg:
                # Prioridad alta para residuos aniónicos o neutros en la cara polar
                if curr_aa in ("D", "E"):
                    base_prio = 3.0
                elif curr_aa in ("N", "Q", "S", "T", "Y", "G", "H"):
                    base_prio = 2.4
                elif curr_aa in ("A", "V", "I", "L", "M", "F", "W", "C", "P"):
                    base_prio = 1.9
                else:
                    base_prio = 0.6  # Si ya es K o R, menor prioridad (solo cambiar K<->R si aplica)

                subs: List[Tuple[str, float]] = []
                for target_aa in cat_choices:
                    if target_aa != curr_aa:
                        # Bonificar cercanía al centro exacto de la cara polar (delta_phi_polar_deg -> 0)
                        angle_bonus = (polar_angle_limit_deg - pt.delta_phi_polar_deg) / polar_angle_limit_deg
                        subs.append((target_aa, base_prio + 0.5 * angle_bonus))
                if subs:
                    pos_substitutions[pos] = subs

        elif intention_mode == "maximize_amphipathicity_muh":
            # En cara polar -> K/R; en cara apolar -> L/I/F/V/A
            if pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa not in ("K", "R"):
                pos_substitutions[pos] = [(aa, 2.5) for aa in cat_choices if aa != curr_aa]
            elif pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in (
                "D", "E", "K", "R", "H", "N", "Q", "S", "T", "G", "P"
            ):
                pos_substitutions[pos] = [("L", 2.6), ("I", 2.5), ("A", 2.2), ("F", 2.1)]

        elif intention_mode == "modulate_apolar_hydrophobicity":
            # En cara apolar, suavizar residuos aromáticos/voluminosos (W, F, L) hacia A, V, I
            # para elevar HC50 (>120 uM) manteniendo hélice alfa
            if pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in ("W", "F", "L", "M", "Y"):
                pos_substitutions[pos] = [("A", 2.5), ("V", 2.4), ("I", 2.2)]
            elif pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa not in ("K", "R"):
                pos_substitutions[pos] = [(cat_choices[0], 1.8)]

        elif intention_mode == "extend_half_life_cavaco":
            # Ecuación de Cavaco: eliminar W (-1.515), introducir >=2 Tyr (+1.290)
            # o incrementar % apolar (A, L, I, V, Y) en cara apolar/interfaz
            if curr_aa == "W":
                if pt.delta_phi_apolar_deg <= 90.0:
                    pos_substitutions[pos] = [("F", 3.2), ("L", 3.0), ("Y", 2.8)]
                else:
                    pos_substitutions[pos] = [("Y", 3.0), (cat_choices[0], 2.5)]
            elif pt.delta_phi_apolar_deg <= polar_angle_limit_deg and curr_aa in ("S", "T", "N", "Q", "H", "G"):
                pos_substitutions[pos] = [("Y", 2.6), ("A", 2.4), ("L", 2.3)]
            elif pt.delta_phi_polar_deg <= polar_angle_limit_deg and curr_aa in ("D", "E", "S", "T", "N", "Q", "H", "G"):
                pos_substitutions[pos] = [("Y", 2.5), ("A", 2.0), (cat_choices[0], 1.8)]
            elif curr_aa in ("V", "I", "F") and pt.delta_phi_apolar_deg <= 95.0 and base_seq.count("Y") < 2:
                pos_substitutions[pos] = [("Y", 2.2), ("L", 1.9)]

    # Modo 6: Guía evolutiva Zero-Shot ESM-2 (LLR positivo sobre posiciones libres)
    if intention_mode == "esm2_evolutionary_guided":
        eng = plm_engine or get_default_plm_engine()
        prof = eng.compute_zero_shot_conservation(base_seq, top_k_suggestions=3)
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
        # Si ESM-2 no estuvo disponible, degradar limpiamente a guía anfipática polar/apolar
        if not pos_substitutions:
            for pt in seed_record.helical.wheel_points:
                if pt.index in locked_set:
                    continue
                if pt.delta_phi_polar_deg <= polar_angle_limit_deg and pt.canonical_aa not in ("K", "R"):
                    pos_substitutions[pt.index] = [(aa, 2.0) for aa in cat_choices if aa != pt.canonical_aa]

    base_mu_h = seed_record.helical.mu_h
    base_charge = seed_record.descriptors.net_charge_ph7_4
    base_hr = seed_record.descriptors.hydrophobic_ratio
    base_acp = seed_record.functional.acp_score
    base_hc50 = seed_record.functional.hc50_um
    base_hl = seed_record.functional.half_life_min

    # Modo 5: Escaneo Diastereomérico dirigido (1..min(3, max_mut) D-aa en cara apolar)
    if intention_mode == "diastereomeric_d_scan_apolar":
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
                d_charge = round(rec.descriptors.net_charge_ph7_4 - base_charge, 2)
                d_muh = round(rec.helical.mu_h - base_mu_h, 3)
                d_hr = round(rec.descriptors.hydrophobic_ratio - base_hr, 3)
                d_acp = round(rec.functional.acp_score - base_acp, 2)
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
                        delta_charge=d_charge,
                        delta_mu_h=d_muh,
                        delta_hydrophobic_ratio=d_hr,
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

    # Respaldo sensible al modo (NO mutar a K/R en modos apolares o de vida media)
    if not pos_substitutions and intention_mode in ("increase_cationicity_polar", "maximize_amphipathicity_muh"):
        for pt in seed_record.helical.wheel_points:
            if pt.index in locked_set:
                continue
            if pt.delta_phi_polar_deg <= 105.0:
                subs = [(aa, 1.5) for aa in cat_choices if aa != pt.canonical_aa]
                if subs:
                    pos_substitutions[pt.index] = subs

    if not pos_substitutions:
        return []

    sorted_positions = sorted(
        pos_substitutions.keys(),
        key=lambda p: max(s[1] for s in pos_substitutions[p]),
        reverse=True,
    )[:10]

    # Muestreo estratificado por k = 1..max_mut para garantizar exploración hasta k=5
    candidate_seqs: Dict[str, str] = {}
    max_k = min(max_mut, len(sorted_positions))
    per_k_budget = max(14, 120 // max(max_k, 1))
    det_rng = random.Random(42)

    for k_mut in range(1, max_k + 1):
        added_k = 0
        # Tomar combinaciones priorizadas + muestreo determinista cuando C(n, k) es grande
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
                for p_idx, new_aa in zip(pos_tuple, aa_combo):
                    seq_list[p_idx - 1] = new_aa
                new_seq = "".join(seq_list)
                if new_seq != base_seq and new_seq not in candidate_seqs:
                    candidate_seqs[new_seq] = intention_mode
                    added_k += 1
                if added_k >= per_k_budget:
                    break
            if added_k >= per_k_budget:
                break

    # Evaluar cada secuencia candidata en Módulo 1, Desarrollabilidad y Módulo 2
    evaluated_candidates: List[MutantCandidate] = []

    for new_seq in candidate_seqs.keys():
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

        mut_tag = "_".join(mut_list[:3]) + (f"_+{len(mut_list)-3}" if len(mut_list) > 3 else "")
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
        d_hr = round(rec.descriptors.hydrophobic_ratio - base_hr, 3)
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
                delta_hydrophobic_ratio=d_hr,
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

    # Ordenar candidatos priorizando viabilidad, desarrollabilidad y la intencionalidad seleccionada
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

    return evaluated_candidates[:max_candidates]


# =====================================================================
# 3. MOTOR B — EXPLORADOR DE ESPACIOS VACÍOS (INFILL MUTATOR NSGA-II)
# =====================================================================


def _fast_non_dominated_sort(objectives: np.ndarray) -> List[List[int]]:
    """
    Implementación exacta del algoritmo Fast Non-Dominated Sorting de NSGA-II (Deb et al., 2002)
    para minimizar simultáneamente M objetivos (shape: N x M).
    Retorna la lista de frentes de Pareto [F_0, F_1, ...], donde F_0 son los índices Rank 1.
    """
    n_pop = objectives.shape[0]
    dominated_by: List[List[int]] = [[] for _ in range(n_pop)]
    domination_count = np.zeros(n_pop, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n_pop):
        for q in range(n_pop):
            if p == q:
                continue
            p_le_q = np.all(objectives[p] <= objectives[q])
            p_lt_q = np.any(objectives[p] < objectives[q])
            if p_le_q and p_lt_q:
                dominated_by[p].append(q)
            elif np.all(objectives[q] <= objectives[p]) and np.any(objectives[q] < objectives[p]):
                domination_count[p] += 1

        if domination_count[p] == 0:
            fronts[0].append(p)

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


def _repair_sequence_to_constraints(
    candidate_seq: str,
    base_seq: str,
    editable_positions_0based: List[int],
    max_mutations: int,
    rng: random.Random,
    preferred_aas_by_pos: Dict[int, List[str]],
) -> str:
    """
    Operador de reparación genética:
    1. Restaura todas las posiciones bloqueadas manualmente al aminoácido original de `base_seq`.
    2. Si `d_Hamming > max_mutations`, revierte aleatoriamente mutaciones hasta cumplir `d_H <= max_mutations`.
    3. Si `d_Hamming == 0`, introduce al menos 1 mutación dirigida en una posición editable.
    """
    seq_arr = list(candidate_seq)
    editable_set = set(editable_positions_0based)

    for i in range(len(base_seq)):
        if i not in editable_set:
            seq_arr[i] = base_seq[i]

    diff_indices = [i for i in editable_positions_0based if seq_arr[i] != base_seq[i]]

    if len(diff_indices) > max_mutations:
        to_revert = rng.sample(diff_indices, len(diff_indices) - max_mutations)
        for idx in to_revert:
            seq_arr[idx] = base_seq[idx]
    elif len(diff_indices) == 0 and editable_positions_0based:
        chosen_pos = rng.choice(editable_positions_0based)
        aa_pool = preferred_aas_by_pos.get(chosen_pos, list(ALL_CANONICAL_AAS))
        valid_aas = [a for a in aa_pool if a != base_seq[chosen_pos]]
        if not valid_aas:
            valid_aas = [a for a in ALL_CANONICAL_AAS if a != base_seq[chosen_pos]]
        seq_arr[chosen_pos] = rng.choice(valid_aas)

    return "".join(seq_arr)


def _build_smart_aa_pools_for_infill(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
) -> Dict[int, List[str]]:
    """
    Construye un alfabeto sesgado inteligente por posición (0-based) según la dirección
    en la que el usuario desea desplazar `(X, Y)` respecto a la secuencia semilla, acelerando
    la convergencia de NSGA-II hacia `(X*, Y*)` sin romper la hélice alfa.
    """
    flat_seed = seed_record.to_flat_dict()
    curr_x = float(flat_seed.get(x_col, 0.0))
    curr_y = float(flat_seed.get(y_col, 0.0))
    dx = target_x - curr_x
    dy = target_y - curr_y

    need_more_charge = (
        (x_col in ("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction") and dx > 0)
        or (y_col in ("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction") and dy > 0)
    )
    need_less_charge = (
        (x_col in ("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction") and dx < -0.5)
        or (y_col in ("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction") and dy < -0.5)
    )
    need_more_hydro = (
        (x_col in ("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg") and dx > 0)
        or (y_col in ("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg") and dy > 0)
    )
    need_less_hydro = (
        (x_col in ("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg") and dx < 0)
        or (y_col in ("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg") and dy < 0)
    )

    pools: Dict[int, List[str]] = {}
    for pt in seed_record.helical.wheel_points:
        pos0 = pt.index - 1
        if pt.delta_phi_polar_deg <= 80.0:
            # Cara polar
            if need_more_charge:
                pools[pos0] = ["K", "R", "H", "K", "R", "S", "Q"]
            elif need_less_charge:
                pools[pos0] = ["S", "T", "N", "Q", "G", "A", "E"]
            else:
                pools[pos0] = ["K", "R", "H", "S", "T", "N", "Q", "G", "A"]
        else:
            # Cara apolar / lateral
            if need_more_hydro:
                pools[pos0] = ["L", "I", "V", "A", "F", "W", "M"]
            elif need_less_hydro:
                pools[pos0] = ["A", "G", "S", "T", "K", "V", "H"]
            else:
                pools[pos0] = ["L", "I", "V", "A", "F", "K", "G", "S", "W"]

    return pools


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
    fronts: List[List[int]] = [[]]

    def _dominates(i: int, j: int) -> bool:
        cvi, cvj = float(cv[i]), float(cv[j])
        if cvi <= 0.0 and cvj > 0.0:
            return True
        if cvi > 0.0 and cvj <= 0.0:
            return False
        if cvi > 0.0 and cvj > 0.0:
            return cvi < cvj
        return bool(np.all(objectives[i] <= objectives[j]) and np.any(objectives[i] < objectives[j]))

    for p in range(n_pop):
        for q in range(n_pop):
            if p == q:
                continue
            if _dominates(p, q):
                dominated_by[p].append(q)
            elif _dominates(q, p):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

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
    n_tok = len(alphabet)
    bio = np.zeros((n_res, n_tok), dtype=np.float64)

    flat_seed = seed_record.to_flat_dict()
    curr_x = float(flat_seed.get(x_col, 0.0))
    curr_y = float(flat_seed.get(y_col, 0.0))
    dx = target_x - curr_x
    dy = target_y - curr_y

    def _dir_for(cols: Tuple[str, ...], deadband: float = 0.02) -> float:
        if objective_mode == "pareto_free_3obj":
            return 0.0
        val = 0.0
        if x_col in cols and abs(dx) > deadband:
            val += 1.0 if dx > 0 else -1.0
        if y_col in cols and abs(dy) > deadband:
            val += 1.0 if dy > 0 else -1.0
        return float(np.clip(val, -1.0, 1.0))

    d_charge = _dir_for(("net_charge_ph7_4", "net_charge_ph7_0", "charge_density", "basic_fraction"), 0.2)
    d_tumor_ph = _dir_for(("net_charge_ph6_4", "delta_charge_tumor_ph"), 0.05)
    d_hydro = _dir_for(("hydrophobic_ratio", "gravy", "aliphatic_index", "hydrophobicity_eisenberg"), 0.01)
    d_muh = _dir_for(("mu_h", "mu_h_global"), 0.01)
    d_boman = _dir_for(("boman_index",), 0.05)
    d_hl = _dir_for(("half_life_min", "t_half_modified_min"), 0.5)
    d_arom = _dir_for(("aromaticity",), 0.01)
    d_stab = _dir_for(("instability_index", "spps_difficulty_score"), 1.0)

    if objective_mode == "pareto_free_3obj":
        # En optimización libre, priorizar anfipaticidad, selectividad y resistencia a proteasas
        d_muh = 0.6
        d_hl = 0.4

    polar_set = set("KRHDEQNST")
    basic_set = set("KR")
    hydro_strong = set("LIVFM")
    hydro_mild = set("AVIG")
    arom_set = set("FWY")

    for pt in seed_record.helical.wheel_points:
        pos0 = pt.index - 1
        if not (0 <= pos0 < n_res):
            continue
        is_polar_face = pt.delta_phi_polar_deg <= 85.0
        is_apolar_face = pt.delta_phi_apolar_deg <= 85.0

        for ti, (aa, mod_code) in enumerate(alphabet):
            score = 0.0
            is_d = bool(mod_code and mod_code.startswith("d") and len(mod_code) == 2)
            is_cat_nnaa = mod_code in ("Orn", "Dab", "Dap")
            is_helix_nnaa = mod_code in ("Aib", "Nle")

            # 1. Coherencia anfipática de base (evitar colocar cargas en el núcleo apolar o W/F en el centro polar)
            if is_polar_face:
                if aa in basic_set or is_cat_nnaa:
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

            # 2. Penalización suave por residuos problemáticos en SPPS / hélice
            if aa in ("C", "P"):
                score -= 0.40
            elif aa == "M":
                score -= 0.15

            # 3. Sesgos direccionales específicos hacia (X*, Y*)
            if d_charge > 0 and is_polar_face:
                if aa in basic_set or is_cat_nnaa:
                    score += 1.25 * d_charge
                elif aa == "H":
                    score += 0.45 * d_charge
                elif aa in ("D", "E"):
                    score -= 1.20 * d_charge
            elif d_charge < 0 and is_polar_face:
                if aa in ("S", "T", "N", "Q", "A", "G", "E"):
                    score += 0.90 * abs(d_charge)
                elif aa in basic_set or is_cat_nnaa:
                    score -= 0.90 * abs(d_charge)

            if d_tumor_ph > 0 and is_polar_face and aa == "H":
                score += 1.35 * d_tumor_ph

            if d_hydro > 0 and not is_polar_face:
                if aa in hydro_strong or mod_code == "Nle":
                    score += 1.15 * d_hydro
                elif aa in ("A", "V"):
                    score += 0.55 * d_hydro
            elif d_hydro < 0:
                if aa in ("A", "G", "S", "T", "K", "H"):
                    score += 0.90 * abs(d_hydro)
                elif aa in ("W", "F", "L", "I"):
                    score -= 0.85 * abs(d_hydro)

            if d_muh > 0:
                if is_polar_face and (aa in basic_set or is_cat_nnaa):
                    score += 0.95 * d_muh
                elif is_apolar_face and aa in ("L", "I", "F", "V", "A"):
                    score += 0.95 * d_muh

            if d_boman > 0 and aa in ("R", "K", "N", "Q", "D", "E"):
                score += 0.85 * d_boman
            elif d_boman < 0 and aa in ("L", "I", "V", "A", "F"):
                score += 0.85 * abs(d_boman)

            if d_hl > 0:
                if aa == "W":
                    score -= 1.20 * d_hl
                elif aa == "Y" or is_d or is_cat_nnaa or is_helix_nnaa:
                    score += 0.95 * d_hl
                elif aa in ("A", "L", "I", "V"):
                    score += 0.45 * d_hl

            if d_arom > 0 and aa in arom_set:
                score += 1.10 * d_arom
            elif d_arom < 0 and aa in arom_set:
                score -= 1.00 * abs(d_arom)

            if d_stab < 0 and aa in ("A", "L", "V", "I", "K", "G"):
                score += 0.50

            # 4. Bono contextual para D-enantiómeros en cara apolar (desacopla hemólisis manteniendo carga)
            if is_d:
                if is_apolar_face and aa in ("L", "F", "V", "A"):
                    score += 0.45
                elif is_polar_face and aa in ("K", "R"):
                    score += 0.30
            if is_cat_nnaa and is_polar_face:
                score += 0.35
            if is_helix_nnaa and is_apolar_face:
                score += 0.35

            # Evitar favorecer D/E en cara apolar
            if not is_polar_face and aa in polar_set and aa not in ("H", "S", "T"):
                score -= 0.25

            bio[pos0, ti] = score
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
    # Quedarse con puntos estrictamente mejores que ref_point
    strict = np.all(feas_objs < ref_point - 1e-9, axis=1)
    if not np.any(strict):
        return 0.0
    pts = feas_objs[strict]
    max_vol = float(np.prod(ref_point))
    if max_vol <= 1e-12:
        return 0.0
    if HAS_PYMOO:
        try:
            hv_val = float(HV(ref_point=ref_point)(pts))
            return round(float(np.clip(hv_val / max_vol, 0.0, 1.0)), 6)
        except Exception:
            pass
    # Respaldo determinista exacto en 2D / Monte Carlo acotado en 3D-4D sin pymoo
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

    # ASF: minimiza max(norm_m) + 0.15 * sum(norm_m) + 0.25 * ||norm||_2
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

    for cand, xv, yv in zip(candidates, xs, ys):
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


def run_infill_mutator_nsga2(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    tol_x: Optional[float] = None,
    tol_y: Optional[float] = None,
    max_mutations: int = 5,
    locked_positions: Optional[Sequence[int]] = None,
    pop_size: int = 36,
    n_generations: int = 12,
    random_seed: int = 42,
    monomer_dict: Optional[Dict[str, Any]] = None,
    filter_cfg: Optional[FilterConfig] = None,
    use_pymoo: bool = True,
    conformal_suite: Optional[Any] = None,
    ad_guarded: bool = False,
    plm_engine: Optional[PLMEmbeddingEngine] = None,
    algorithm: str = "nsga2",
    objective_mode: str = "infill_3obj",
    use_esm2_llr: bool = True,
    helical_crossover: bool = True,
    chemical_alphabet_mode: str = "canonical",
    max_non_canonical_edits: int = 2,
    early_stop_patience: int = 0,
    llr_matrix_override: Optional[np.ndarray] = None,
    entropy_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Motor B v2 (Infill & Pareto Multiobjetivo Discreto con Evaluación Vectorizada por Lotes):
    Soporta:
      - Algoritmos: `'sms_emoa'` (Hipervolumen exacto), `'nsga2'` (Crowding) y `'nsga3'` (Das-Dennis).
      - Modos de objetivo: `'infill_3obj'`, `'infill_4obj'` (Potencia vs. Seguridad) y `'pareto_free_3obj'`.
      - Operadores biofísicos + PLM: mutación Softmax guiada por `ESM-2 LLR` + gradiente biofísico,
        cruce epistático por caras helicoidales (polar/apolar), reparación guiada por calidad y warm-start.
      - Alfabeto químico discreto opcional (`canonical`, `d_aa`, `d_aa_and_nnaa`) con tope de ediciones SPPS.
      - Evaluación vectorizada por lotes (`pymoo.core.problem.Problem`) para inferencia GPU en lote.
      - Convergencia de Hipervolumen por generación, detección de *Knee Points* y archivo `MAP-Elites`.
    """
    import time as _time

    t_start = _time.perf_counter()
    if monomer_dict is None:
        monomer_dict = load_monomer_dictionary()
    if filter_cfg is None:
        filter_cfg = FilterConfig()

    algo_key = (algorithm or "nsga2").strip().lower()
    if algo_key not in ("sms_emoa", "nsga2", "nsga3"):
        algo_key = "nsga2"
    obj_mode = (objective_mode or "infill_3obj").strip().lower()
    if obj_mode not in ("infill_3obj", "infill_4obj", "pareto_free_3obj"):
        obj_mode = "infill_3obj"
    n_obj = 4 if obj_mode == "infill_4obj" else 3

    max_mut = max(1, min(5, int(max_mutations)))
    max_nc = max(0, min(max_mut, int(max_non_canonical_edits)))
    locked_set_1based = set(
        locked_positions if locked_positions is not None else seed_record.locked_positions
    )
    base_seq = seed_record.canonical_sequence
    n_res = len(base_seq)

    if not seed_record.helical.wheel_points or (
        seed_record.functional.acp_score == 0.0 and seed_record.functional.hc50_um == 0.0
    ):
        enrich_peptide_record(seed_record, monomer_dict=monomer_dict, filter_cfg=filter_cfg)

    editable_0based = [i for i in range(n_res) if (i + 1) not in locked_set_1based]
    if not editable_0based:
        return {
            "pareto_candidates": [],
            "all_candidates": [],
            "knee_candidates": [],
            "backend_used": "Blocked (All positions locked)",
            "algorithm": algo_key,
            "objective_mode": obj_mode,
            "chemical_alphabet_mode": chemical_alphabet_mode,
            "llr_source": "None",
            "x_col": x_col,
            "y_col": y_col,
            "target_x": target_x,
            "target_y": target_y,
            "tol_x": tol_x or 0.1,
            "tol_y": tol_y or 0.1,
            "convergence_history": [],
            "final_hypervolume": 0.0,
            "map_elites": _build_map_elites_archive([], x_col, y_col, obj_mode, target_x, target_y),
            "runtime_sec": round(_time.perf_counter() - t_start, 3),
            "n_unique_evaluated": 0,
        }

    seed_flat = seed_record.to_flat_dict()
    seed_x = float(seed_flat.get(x_col, 0.0))
    seed_y = float(seed_flat.get(y_col, 0.0))

    scale_x = max(abs(target_x - seed_x), abs(target_x) * 0.15, 0.25)
    scale_y = max(abs(target_y - seed_y), abs(target_y) * 0.15, 0.25)
    eff_tol_x = float(tol_x) if (tol_x is not None and tol_x > 0) else round(scale_x * 0.35, 3)
    eff_tol_y = float(tol_y) if (tol_y is not None and tol_y > 0) else round(scale_y * 0.35, 3)

    # 1. Construir alfabeto discreto y estado genético base
    alphabet = _build_discrete_alphabet(chemical_alphabet_mode, monomer_dict)
    n_tok = len(alphabet)
    tok_to_idx: Dict[Tuple[str, Optional[str]], int] = {tok: idx for idx, tok in enumerate(alphabet)}
    base_nnaas_1based: Dict[int, str] = dict(seed_record.chem_info.non_natural_positions or {})
    base_edit_vec = np.array(
        [
            tok_to_idx.get((base_seq[p0], base_nnaas_1based.get(p0 + 1)), AA_TO_IDX.get(base_seq[p0], 0))
            for p0 in editable_0based
        ],
        dtype=int,
    )

    # 2. Matriz LLR de ESM-2 (si `llr_matrix_override` o `plm_engine` fue provisto) + Matriz biofísica
    llr_full = np.zeros((n_res, n_tok), dtype=np.float64)
    pos_entropies = np.full((n_res,), float(math.log2(20.0)), dtype=np.float64)
    llr_source = "Biophysical_Only"

    if llr_matrix_override is not None and llr_matrix_override.shape == (n_res, 20):
        llr_20 = np.asarray(llr_matrix_override, dtype=np.float64)
        llr_source = "Custom_LLR_Matrix"
        if entropy_override is not None and len(entropy_override) == n_res:
            pos_entropies = np.asarray(entropy_override, dtype=np.float64)
    elif use_esm2_llr and plm_engine is not None:
        llr_20_raw, ent_raw, llr_source = plm_engine.get_full_llr_matrix(base_seq)
        llr_20 = np.asarray(llr_20_raw, dtype=np.float64) if llr_20_raw.shape == (n_res, 20) else np.zeros((n_res, 20))
        if len(ent_raw) == n_res:
            pos_entropies = np.asarray(ent_raw, dtype=np.float64)
    else:
        llr_20 = np.zeros((n_res, 20), dtype=np.float64)

    for ti, (aa, mod_code) in enumerate(alphabet):
        aa_i = AA_TO_IDX.get(aa, 0)
        llr_full[:, ti] = llr_20[:, aa_i]
        if mod_code is not None:
            # Penalización leve por defecto para evitar sobreuso innecesario; bio_mat aporta el bono contextual
            llr_full[:, ti] -= 0.15

    bio_mat = _compute_biophysical_preference_matrix(
        seed_record=seed_record,
        x_col=x_col,
        y_col=y_col,
        target_x=target_x,
        target_y=target_y,
        alphabet=alphabet,
        objective_mode=obj_mode,
    )

    # Distribución de propuesta Softmax combinada (LLR + Dirección Biofísica) con piso de exploración
    has_active_llr = float(np.max(np.abs(llr_20))) > 1e-6
    w_llr = 0.85 if has_active_llr else 0.0
    w_bio = 0.90
    tau = 0.95
    eps_explore = 0.10

    combined_score_mat = w_llr * llr_full + w_bio * bio_mat
    proposal_probs = np.zeros((n_res, n_tok), dtype=np.float64)
    for pos0 in range(n_res):
        logits = combined_score_mat[pos0] / tau
        logits = logits - float(np.max(logits))
        exps = np.exp(np.clip(logits, -20.0, 20.0))
        soft = exps / max(float(np.sum(exps)), 1e-12)
        probs = (1.0 - eps_explore) * soft + (eps_explore / float(n_tok))
        proposal_probs[pos0] = probs / float(np.sum(probs))

    # Pesos de elección de posición ponderados por entropía ESM-2 (tolerancia mutacional, sin bloqueos)
    max_ent = float(math.log2(20.0))
    edit_pos_weights = np.array(
        [0.35 + 0.65 * float(np.clip(pos_entropies[p0] / max_ent, 0.0, 1.0)) for p0 in editable_0based],
        dtype=np.float64,
    )
    edit_pos_weights = edit_pos_weights / max(float(np.sum(edit_pos_weights)), 1e-12)

    # Máscara de caras helicoidales para cruce epistático (polar vs. apolar)
    wheel_by_pos0 = {pt.index - 1: pt for pt in seed_record.helical.wheel_points}
    polar_var_mask = np.array(
        [
            (wheel_by_pos0[p0].delta_phi_polar_deg <= 90.0) if p0 in wheel_by_pos0 else (vi % 2 == 0)
            for vi, p0 in enumerate(editable_0based)
        ],
        dtype=bool,
    )

    # Punto de referencia del Hipervolumen según formulación
    if obj_mode == "infill_3obj":
        hv_ref_point = np.array([3.5, float(max_mut) + 1.0, 1.15], dtype=float)
    elif obj_mode == "infill_4obj":
        hv_ref_point = np.array([3.5, float(max_mut) + 1.0, 1.15, 1.15], dtype=float)
    else:
        hv_ref_point = np.array([float(max_mut) + 1.0, 1.15, 1.15], dtype=float)

    n_term_seed = seed_record.chem_info.n_term_mod
    c_term_seed = seed_record.chem_info.c_term_mod

    def _decode_vec(vec: np.ndarray) -> Tuple[str, Dict[int, str], str]:
        chars = list(base_seq)
        nnaas = dict(base_nnaas_1based)
        for vi, pos0 in enumerate(editable_0based):
            t_idx = int(vec[vi]) % n_tok
            aa, mod_code = alphabet[t_idx]
            chars[pos0] = aa
            pos1 = pos0 + 1
            if mod_code is not None:
                nnaas[pos1] = mod_code
            else:
                # Si se editó a L-aa canónico, retirar modificación previa en esa posición
                if t_idx != int(base_edit_vec[vi]):
                    nnaas.pop(pos1, None)
        can_seq = "".join(chars)
        raw_key = format_modified_sequence(
            can_seq,
            n_term_mod=n_term_seed,
            c_term_mod=c_term_seed,
            non_natural_positions=nnaas,
        )
        return can_seq, nnaas, raw_key

    def _compute_edits_from_decoded(
        can_seq: str,
        nnaas: Dict[int, str],
    ) -> Tuple[List[str], List[int], float]:
        muts: List[str] = []
        positions: List[int] = []
        llr_sum = 0.0
        for idx1 in range(1, n_res + 1):
            a0 = base_seq[idx1 - 1]
            m0 = base_nnaas_1based.get(idx1)
            a1 = can_seq[idx1 - 1]
            m1 = nnaas.get(idx1)
            if a1 != a0 or m1 != m0:
                positions.append(idx1)
                if m1 is not None:
                    muts.append(f"{a0}{idx1}[{m1}]")
                    t_i = tok_to_idx.get((a1, m1), AA_TO_IDX.get(a1, 0))
                else:
                    muts.append(f"{a0}{idx1}{a1}")
                    t_i = AA_TO_IDX.get(a1, 0)
                llr_sum += float(llr_full[idx1 - 1, t_i])
        return muts, positions, round(llr_sum, 3)

    def _sample_token_for_var(vi: int, local_rng: random.Random, exclude_idx: int) -> int:
        pos0 = editable_0based[vi]
        probs = proposal_probs[pos0].copy()
        if 0 <= exclude_idx < n_tok:
            probs[exclude_idx] = 0.0
        total = float(np.sum(probs))
        if total <= 1e-12:
            choices = [ti for ti in range(n_tok) if ti != exclude_idx]
            return local_rng.choice(choices) if choices else 0
        probs = probs / total
        r = local_rng.random()
        cdf = 0.0
        for ti, pv in enumerate(probs):
            cdf += float(pv)
            if r <= cdf:
                return ti
        return n_tok - 1

    def _sample_var_index(local_rng: random.Random) -> int:
        r = local_rng.random()
        cdf = 0.0
        for vi, w in enumerate(edit_pos_weights):
            cdf += float(w)
            if r <= cdf:
                return vi
        return len(editable_0based) - 1

    def _repair_vec(vec: np.ndarray, local_rng: random.Random) -> np.ndarray:
        """
        Reparación guiada por calidad (LLR + dirección biofísica):
        1. Garantiza `n_new_non_canonical <= max_non_canonical_edits`.
        2. Si `d_Hamming > max_mut`, revierte preferentemente las ediciones de menor puntaje.
        3. Si `d_Hamming == 0`, introduce 1 edición dirigida desde el kernel Softmax.
        """
        arr = np.asarray(vec, dtype=int).copy() % n_tok

        # 1. Controlar presupuesto de ediciones no canónicas (D-aa / NNAAs)
        if n_tok > 20:
            nc_diff = [
                vi for vi in range(len(arr))
                if int(arr[vi]) != int(base_edit_vec[vi]) and int(arr[vi]) >= 20
            ]
            if len(nc_diff) > max_nc:
                nc_diff.sort(
                    key=lambda vi: float(combined_score_mat[editable_0based[vi], int(arr[vi])])
                    + local_rng.uniform(-0.20, 0.20)
                )
                for vi in nc_diff[: len(nc_diff) - max_nc]:
                    arr[vi] = base_edit_vec[vi]

        # 2. Controlar presupuesto total de mutaciones (1..max_mut <= 5)
        diff_vis = [vi for vi in range(len(arr)) if int(arr[vi]) != int(base_edit_vec[vi])]
        if len(diff_vis) > max_mut:
            diff_vis.sort(
                key=lambda vi: float(combined_score_mat[editable_0based[vi], int(arr[vi])])
                + local_rng.uniform(-0.25, 0.25)
            )
            for vi in diff_vis[: len(diff_vis) - max_mut]:
                arr[vi] = base_edit_vec[vi]
        elif len(diff_vis) == 0:
            vi = _sample_var_index(local_rng)
            chosen_tok = _sample_token_for_var(vi, local_rng, exclude_idx=int(base_edit_vec[vi]))
            if chosen_tok >= 20 and max_nc == 0:
                chosen_tok = _sample_token_for_var(vi, local_rng, exclude_idx=int(base_edit_vec[vi])) % 20
                if chosen_tok == int(base_edit_vec[vi]):
                    chosen_tok = (chosen_tok + 1) % 20
            arr[vi] = chosen_tok
        return arr

    # Caché determinista: raw_seq -> (obj_vec[M], constr_vec[2], MutantCandidate)
    eval_cache: Dict[str, Tuple[np.ndarray, np.ndarray, MutantCandidate]] = {}

    base_charge = seed_record.descriptors.net_charge_ph7_4
    base_mu_h = seed_record.helical.mu_h
    base_hr = seed_record.descriptors.hydrophobic_ratio
    base_acp = seed_record.functional.acp_score
    base_hc50 = seed_record.functional.hc50_um
    base_hl = seed_record.functional.half_life_min

    base_raw_key = format_modified_sequence(
        base_seq,
        n_term_mod=n_term_seed,
        c_term_mod=c_term_seed,
        non_natural_positions=base_nnaas_1based,
    )

    def _evaluate_decoded_batch(
        items: Sequence[Tuple[str, Dict[int, str], str]]
    ) -> None:
        """
        Evalúa en lote todas las secuencias no cacheadas de una generación:
        1. Construye `PeptideRecord` (una sola pasada M1 + Desarrollabilidad + M2).
        2. Si `ad_guarded` + `conformal_suite` está activo, ejecuta **una única llamada GPU/CPU**
           `conformal_suite.predict_batch(...)` sobre todo el lote de la generación.
        """
        pending: List[Tuple[str, Dict[int, str], str]] = []
        seen_batch: set[str] = set()
        for can_seq, nnaas, raw_key in items:
            if raw_key == base_raw_key or raw_key in eval_cache or raw_key in seen_batch:
                continue
            seen_batch.add(raw_key)
            pending.append((can_seq, nnaas, raw_key))

        if not pending:
            return

        built_records: List[PeptideRecord] = []
        built_meta: List[Tuple[str, List[str], List[int], float]] = []

        for can_seq, nnaas, raw_key in pending:
            mut_list, mut_pos, llr_delta = _compute_edits_from_decoded(can_seq, nnaas)
            hamming = len(mut_list)
            mut_tag = "_".join(mut_list[:3]) + (f"_+{hamming - 3}" if hamming > 3 else "")
            target_desc = (
                f"ParetoLibre({filter_cfg.targeting_mode})"
                if obj_mode == "pareto_free_3obj"
                else f"Infill ({x_col}={target_x:.2f}, {y_col}={target_y:.2f})"
            )
            rec = _build_mutant_record(
                parent_record=seed_record,
                mutant_seq=can_seq,
                engine_origin=f"Panel4_MotorB_{algo_key.upper()}",
                name_suffix=f"Inf_{mut_tag}",
                notes=f"{algo_key.upper()} {target_desc}: {', '.join(mut_list)}",
                monomer_dict=monomer_dict,
                filter_cfg=filter_cfg,
                non_natural_positions_override=nnaas,
            )
            built_records.append(rec)
            built_meta.append((raw_key, mut_list, mut_pos, llr_delta))

        # Inferencia PLM + RDKit ECFP6 + Conformal 90% en UN SOLO LOTE VECTORIZADO
        if ad_guarded and conformal_suite is not None and getattr(conformal_suite, "is_fitted", False):
            conf_preds = conformal_suite.predict_batch(
                sequences=[r.canonical_sequence for r in built_records],
                descriptors_list=[r.descriptors for r in built_records],
                helical_list=[r.helical for r in built_records],
                smiles_list=[r.chem_info.smiles for r in built_records],
                engine=plm_engine,
            )
            for rec, cp in zip(built_records, conf_preds):
                apply_conformal_plm_result_to_record(rec, cp, filter_cfg=filter_cfg)

        for rec, (raw_key, mut_list, mut_pos, llr_delta) in zip(built_records, built_meta):
            hamming = len(mut_list)
            flat = rec.to_flat_dict()
            val_x = float(flat.get(x_col, 0.0))
            val_y = float(flat.get(y_col, 0.0))

            dist_xy = math.hypot((val_x - target_x) / scale_x, (val_y - target_y) / scale_y)
            in_tol = (
                rec.functional.passes_exclusion_filters
                if obj_mode == "pareto_free_3obj"
                else ((abs(val_x - target_x) <= eff_tol_x) and (abs(val_y - target_y) <= eff_tol_y))
            )
            eff_des = (
                rec.functional.conservative_desirability
                if (ad_guarded and conformal_suite is not None and rec.functional.conservative_desirability > 0.0)
                else rec.functional.desirability_score
            )
            potency_s, safety_s = _compute_potency_and_safety_scores(rec, filter_cfg, ad_guarded=ad_guarded)

            if obj_mode == "infill_4obj":
                obj_vec = np.array([dist_xy, float(hamming), 1.0 - potency_s, 1.0 - safety_s], dtype=float)
            elif obj_mode == "pareto_free_3obj":
                obj_vec = np.array([float(hamming), 1.0 - potency_s, 1.0 - safety_s], dtype=float)
            else:
                obj_vec = np.array([dist_xy, float(hamming), float(1.0 - eff_des)], dtype=float)

            # Restricción dura g1 <= 0: filtros funcionales M2 (viabilidad)
            g1 = 0.0
            if not rec.functional.passes_exclusion_filters:
                mode = getattr(filter_cfg, "targeting_mode", "MIXED_DUAL")
                if mode in ("MIXED_DUAL", "ACP_FOCUSED"):
                    g1 += max(0.0, filter_cfg.min_acp_score - rec.functional.acp_score)
                if mode in ("MIXED_DUAL", "AMP_FOCUSED"):
                    amp_val = rec.functional.amp_ensemble_prob or rec.functional.amp_probability
                    g1 += max(0.0, filter_cfg.min_amp_prob - amp_val)
                g1 += max(0.0, rec.functional.tox_hemo_sum - filter_cfg.max_tox_hemo_sum)
                g1 += max(0.0, filter_cfg.min_hc50_um - rec.functional.hc50_um) / 100.0
                g1 = max(g1, 0.05)

            # Restricción dura g2 <= 0: desarrollabilidad preclínica + Dominio de Aplicabilidad (AD)
            dev = rec.developability
            g2 = 0.0
            if not dev.developability_pass:
                g2 += max(0.0, dev.max_aggregation_window - 1.05)
                g2 += max(0.0, 0.30 - dev.solubility_score) * 2.0
                g2 += max(0.0, dev.spps_difficulty_score - 60.0) / 50.0
                g2 = max(g2, 0.05)
            if ad_guarded and rec.functional.ad_status == "Out-of-Domain":
                g2 += 0.50 + float(rec.functional.ad_distance)

            constr_vec = np.array([g1, g2], dtype=float)

            d_charge = round(rec.descriptors.net_charge_ph7_4 - base_charge, 2)
            d_muh = round(rec.helical.mu_h - base_mu_h, 3)
            d_hr = round(rec.descriptors.hydrophobic_ratio - base_hr, 3)
            d_acp = round(rec.functional.acp_score - base_acp, 2)
            d_hc50 = round(rec.functional.hc50_um - base_hc50, 1)
            d_hl = round(rec.functional.half_life_min - base_hl, 2)

            rationale = (
                f"{algo_key.upper()} Discreto ({', '.join(mut_list)}): "
                f"{x_col}={val_x:.2f}, {y_col}={val_y:.2f}, "
                f"Pot={potency_s:.2f}, Seg={safety_s:.2f}, dH={hamming}, Dev={dev.developability_score:.2f}."
            )

            cand = MutantCandidate(
                record=rec,
                parent_id=seed_record.id,
                parent_name=seed_record.name,
                parent_sequence=base_seq,
                mutations=mut_list,
                mutated_positions=mut_pos,
                hamming_distance=hamming,
                engine_type="MotorB_Infill_NSGA2",
                intention_or_target=(
                    f"Pareto Libre ({filter_cfg.targeting_mode})"
                    if obj_mode == "pareto_free_3obj"
                    else f"Infill ({x_col}={target_x:.2f}, {y_col}={target_y:.2f})"
                ),
                delta_charge=d_charge,
                delta_mu_h=d_muh,
                delta_hydrophobic_ratio=d_hr,
                delta_acp_score=d_acp,
                delta_hc50_um=d_hc50,
                delta_half_life_min=d_hl,
                target_distance_xy=round(dist_xy, 4),
                within_target_tolerance=in_tol,
                pareto_rank=1,
                crowding_distance=0.0,
                is_knee_point=False,
                potency_score=potency_s,
                safety_score=safety_s,
                esm2_llr_delta=llr_delta,
                rationale=rationale,
            )
            eval_cache[raw_key] = (obj_vec, constr_vec, cand)

    def _random_valid_vec(local_rng: random.Random) -> np.ndarray:
        k_mut = local_rng.randint(1, min(max_mut, len(editable_0based)))
        chosen_vis: List[int] = []
        attempts = 0
        while len(chosen_vis) < k_mut and attempts < k_mut * 6:
            attempts += 1
            vi = _sample_var_index(local_rng)
            if vi not in chosen_vis:
                chosen_vis.append(vi)
        if not chosen_vis:
            chosen_vis = [local_rng.randrange(len(editable_0based))]
        vec = base_edit_vec.copy()
        for vi in chosen_vis:
            vec[vi] = _sample_token_for_var(vi, local_rng, exclude_idx=int(base_edit_vec[vi]))
        return _repair_vec(vec, local_rng)

    def _build_warm_start_vectors(n_warm: int, local_rng: random.Random) -> List[np.ndarray]:
        """Genera mutantes semilla informados (top 1-mut y 2-mut según LLR + dirección biofísica)."""
        if n_warm <= 0:
            return []
        ranked_single: List[Tuple[float, int, int]] = []
        for vi, pos0 in enumerate(editable_0based):
            base_ti = int(base_edit_vec[vi])
            for ti in range(n_tok):
                if ti == base_ti:
                    continue
                if ti >= 20 and max_nc == 0:
                    continue
                ranked_single.append((float(combined_score_mat[pos0, ti]), vi, ti))
        ranked_single.sort(key=lambda t: t[0], reverse=True)

        warm_vecs: List[np.ndarray] = []
        seen_keys: set[str] = set()
        used_per_pos: Dict[int, int] = {}

        # Mitad en 1-mut diversos por posición
        n_single = max(1, n_warm // 2)
        top_singles_kept: List[Tuple[int, int]] = []
        for _, vi, ti in ranked_single:
            if len(warm_vecs) >= n_single:
                break
            if used_per_pos.get(vi, 0) >= 2:
                continue
            v = base_edit_vec.copy()
            v[vi] = ti
            v = _repair_vec(v, local_rng)
            _, _, rk = _decode_vec(v)
            if rk != base_raw_key and rk not in seen_keys:
                seen_keys.add(rk)
                warm_vecs.append(v)
                used_per_pos[vi] = used_per_pos.get(vi, 0) + 1
                top_singles_kept.append((vi, ti))

        # Otra mitad combinando pares de top 1-mut en posiciones distintas (2-mut epistáticos)
        if max_mut >= 2 and len(top_singles_kept) >= 2:
            for (vi1, ti1), (vi2, ti2) in itertools.combinations(top_singles_kept[:10], 2):
                if len(warm_vecs) >= n_warm:
                    break
                if vi1 == vi2:
                    continue
                v = base_edit_vec.copy()
                v[vi1] = ti1
                v[vi2] = ti2
                v = _repair_vec(v, local_rng)
                _, _, rk = _decode_vec(v)
                if rk != base_raw_key and rk not in seen_keys:
                    seen_keys.add(rk)
                    warm_vecs.append(v)

        return warm_vecs

    convergence_history: List[Dict[str, Any]] = []

    def _record_generation_metrics(gen_num: int) -> float:
        if not eval_cache:
            return 0.0
        all_o = np.array([v[0] for v in eval_cache.values()], dtype=float)
        all_c = np.array([float(np.sum(np.maximum(0.0, v[1]))) for v in eval_cache.values()], dtype=float)
        hv_now = _compute_normalized_hypervolume(all_o, all_c, hv_ref_point)
        feas_ratio = round(float(np.mean(all_c <= 1e-12)), 4)
        fronts_now = _constrained_non_dominated_sort(all_o, all_c)
        n_r1 = len(fronts_now[0]) if fronts_now else 0
        convergence_history.append(
            {
                "generation": int(gen_num),
                "hypervolume": hv_now,
                "feasible_ratio": feas_ratio,
                "n_pareto_rank1": int(n_r1),
                "unique_evaluated": len(eval_cache),
            }
        )
        return hv_now

    pymoo_succeeded = False
    backend_used = f"NSGA-II Discreto Integrado (Deb Constrained Dominance | {obj_mode})"
    n_edit = len(editable_0based)

    if HAS_PYMOO and use_pymoo:
        try:
            op_rng = random.Random(random_seed + 101)
            pen_f = np.concatenate([[10.0], np.ones(n_obj - 1, dtype=float)])
            pen_g = np.array([5.0, 5.0], dtype=float)

            class _PeptideBatchProblem(Problem):  # type: ignore
                def __init__(self) -> None:
                    super().__init__(
                        n_var=n_edit,
                        n_obj=n_obj,
                        n_ieq_constr=2,
                        xl=0,
                        xu=n_tok - 1,
                        vtype=int,
                    )

                def _evaluate(self, X: np.ndarray, out: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
                    decoded = [_decode_vec(row) for row in X]
                    _evaluate_decoded_batch(decoded)
                    F_mat = np.zeros((len(X), n_obj), dtype=float)
                    G_mat = np.zeros((len(X), 2), dtype=float)
                    for i, (_, _, rk) in enumerate(decoded):
                        if rk == base_raw_key or rk not in eval_cache:
                            F_mat[i] = pen_f
                            G_mat[i] = pen_g
                        else:
                            o_v, c_v, _ = eval_cache[rk]
                            F_mat[i] = o_v
                            G_mat[i] = c_v
                    out["F"] = F_mat
                    out["G"] = G_mat

            class _WarmStartDiscreteSampling(Sampling):  # type: ignore
                def _do(self, problem: Any, n_samples: int, **kwargs: Any) -> np.ndarray:
                    X = np.zeros((n_samples, n_edit), dtype=int)
                    seen: set[str] = set()
                    warm_budget = max(1, int(round(n_samples * 0.35)))
                    warm_list = _build_warm_start_vectors(warm_budget, op_rng)
                    idx_out = 0
                    for wv in warm_list:
                        if idx_out >= n_samples:
                            break
                        _, _, rk = _decode_vec(wv)
                        seen.add(rk)
                        X[idx_out, :] = wv
                        idx_out += 1
                    while idx_out < n_samples:
                        vec = _random_valid_vec(op_rng)
                        for _ in range(8):
                            _, _, rk = _decode_vec(vec)
                            if rk not in seen:
                                break
                            vec = _random_valid_vec(op_rng)
                        _, _, rk = _decode_vec(vec)
                        seen.add(rk)
                        X[idx_out, :] = vec
                        idx_out += 1
                    return X

            class _HelicalFaceDiscreteCrossover(Crossover):  # type: ignore
                def __init__(self) -> None:
                    super().__init__(n_parents=2, n_offsprings=2)

                def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
                    _, n_matings, n_var = X.shape
                    Y = np.zeros((2, n_matings, n_var), dtype=int)
                    for k in range(n_matings):
                        p1, p2 = X[0, k], X[1, k]
                        if helical_crossover and op_rng.random() < 0.55:
                            # Cruce epistático por caras helicoidales (polar de P1 + apolar de P2)
                            c1 = np.where(polar_var_mask, p1, p2)
                            c2 = np.where(polar_var_mask, p2, p1)
                        else:
                            # Cruce por subconjunto de sitios mutados respecto a la semilla
                            c1 = base_edit_vec.copy()
                            c2 = base_edit_vec.copy()
                            active_vis = [
                                vi for vi in range(n_var)
                                if int(p1[vi]) != int(base_edit_vec[vi]) or int(p2[vi]) != int(base_edit_vec[vi])
                            ]
                            for vi in active_vis:
                                if op_rng.random() < 0.5:
                                    c1[vi] = p1[vi]
                                    c2[vi] = p2[vi]
                                else:
                                    c1[vi] = p2[vi]
                                    c2[vi] = p1[vi]
                        Y[0, k] = _repair_vec(c1, op_rng)
                        Y[1, k] = _repair_vec(c2, op_rng)
                    return Y

            class _PLMGuidedDiscreteMutation(Mutation):  # type: ignore
                def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
                    Y = X.copy()
                    for i in range(len(Y)):
                        if op_rng.random() < 0.78:
                            vi = _sample_var_index(op_rng)
                            if op_rng.random() < 0.25 and int(Y[i, vi]) != int(base_edit_vec[vi]):
                                Y[i, vi] = base_edit_vec[vi]
                            else:
                                Y[i, vi] = _sample_token_for_var(vi, op_rng, exclude_idx=int(Y[i, vi]))
                        Y[i] = _repair_vec(Y[i], op_rng)
                    return Y

            class _PeptideDuplicateElimination(ElementwiseDuplicateElimination):  # type: ignore
                def is_equal(self, a: Any, b: Any) -> bool:
                    return bool(np.array_equal(a.X, b.X))

            class _HypervolumeCallback(Callback):  # type: ignore
                def notify(self, algorithm_obj: Any) -> None:
                    gen_n = int(getattr(algorithm_obj, "n_gen", len(convergence_history) + 1))
                    _record_generation_metrics(gen_n)
                    if (
                        early_stop_patience > 0
                        and len(convergence_history) >= max(5, early_stop_patience + 1)
                        and convergence_history[-1]["feasible_ratio"] > 0.0
                    ):
                        prev_hv = convergence_history[-1 - early_stop_patience]["hypervolume"]
                        curr_hv = convergence_history[-1]["hypervolume"]
                        if (curr_hv - prev_hv) < 1e-4:
                            algorithm_obj.termination.force_termination = True

            pymoo_prob = _PeptideBatchProblem()
            common_ops = dict(
                sampling=_WarmStartDiscreteSampling(),
                crossover=_HelicalFaceDiscreteCrossover(),
                mutation=_PLMGuidedDiscreteMutation(),
                eliminate_duplicates=_PeptideDuplicateElimination(),
            )
            if algo_key == "sms_emoa":
                pymoo_algo = SMSEMOA(pop_size=pop_size, n_offsprings=pop_size, **common_ops)
                algo_title = "pymoo SMS-EMOA Discreto (Hipervolumen"
            elif algo_key == "nsga3":
                n_part = _select_das_dennis_partitions(n_obj, pop_size)
                ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=n_part)
                eff_pop = max(pop_size, len(ref_dirs))

                def _det_nsga3_tournament(
                    pop_arg: Any, P_arg: np.ndarray, random_state: Any = None, **kw_arg: Any
                ) -> np.ndarray:
                    rng_t = random_state if random_state is not None else np.random.default_rng(random_seed)
                    S_out = np.zeros(P_arg.shape[0], dtype=int)
                    for idx_p in range(P_arg.shape[0]):
                        a_i, b_i = int(P_arg[idx_p, 0]), int(P_arg[idx_p, 1])
                        cva = float(pop_arg[a_i].CV[0]) if hasattr(pop_arg[a_i].CV, "__len__") else float(pop_arg[a_i].CV)
                        cvb = float(pop_arg[b_i].CV[0]) if hasattr(pop_arg[b_i].CV, "__len__") else float(pop_arg[b_i].CV)
                        if cva < cvb:
                            S_out[idx_p] = a_i
                        elif cvb < cva:
                            S_out[idx_p] = b_i
                        else:
                            S_out[idx_p] = a_i if float(rng_t.random()) < 0.5 else b_i
                    return S_out[:, None]

                pymoo_algo = NSGA3(
                    ref_dirs=ref_dirs,
                    pop_size=eff_pop,
                    selection=TournamentSelection(func_comp=_det_nsga3_tournament),
                    **common_ops,
                )
                algo_title = f"pymoo NSGA-III Discreto ({len(ref_dirs)} RefDirs"
            else:
                pymoo_algo = NSGA2(pop_size=pop_size, **common_ops)
                algo_title = "pymoo NSGA-II Discreto (Restricciones Duras M2 + Desarrollabilidad"

            pymoo_minimize(
                pymoo_prob,
                pymoo_algo,
                ("n_gen", max(1, n_generations)),
                seed=random_seed,
                callback=_HypervolumeCallback(),
                verbose=False,
            )
            if eval_cache:
                pymoo_succeeded = True
                ad_suffix = (
                    " + AD-Guarded Conformal LCB/UCB"
                    if (ad_guarded and conformal_suite is not None)
                    else ""
                )
                llr_suffix = " + ESM-2 LLR" if has_active_llr else ""
                chem_suffix = f" + {chemical_alphabet_mode}" if chemical_alphabet_mode != "canonical" else ""
                backend_used = f"{algo_title}{llr_suffix}{chem_suffix}{ad_suffix})"
        except Exception as exc:
            backend_used = f"NSGA-II Discreto Integrado (Fallback de pymoo: {type(exc).__name__})"

    # Respaldo nativo vectorizado por lotes si pymoo no está disponible o use_pymoo=False
    if not pymoo_succeeded:
        rng_nat = random.Random(random_seed)
        pop_vecs: List[np.ndarray] = _build_warm_start_vectors(max(1, pop_size // 3), rng_nat)
        seen_nat: set[str] = {_decode_vec(v)[2] for v in pop_vecs}
        attempts = 0
        while len(pop_vecs) < pop_size and attempts < pop_size * 6:
            attempts += 1
            v = _random_valid_vec(rng_nat)
            rk = _decode_vec(v)[2]
            if rk != base_raw_key and rk not in seen_nat:
                seen_nat.add(rk)
                pop_vecs.append(v)
        if not pop_vecs:
            pop_vecs = [_random_valid_vec(rng_nat)]

        for gen_idx in range(1, max(1, n_generations) + 1):
            decoded_pop = [_decode_vec(v) for v in pop_vecs]
            _evaluate_decoded_batch(decoded_pop)
            pop_keys = [d[2] for d in decoded_pop]
            pop_objs = np.array([eval_cache[rk][0] for rk in pop_keys], dtype=float)
            pop_cvs = np.array([float(np.sum(np.maximum(0.0, eval_cache[rk][1]))) for rk in pop_keys], dtype=float)
            fronts = _constrained_non_dominated_sort(pop_objs, pop_cvs)

            rank_map: Dict[int, int] = {}
            crowd_map: Dict[int, float] = {}
            for f_idx, front in enumerate(fronts, start=1):
                c_dists = _compute_crowding_distance(pop_objs, front)
                for idx_p in front:
                    rank_map[idx_p] = f_idx
                    crowd_map[idx_p] = c_dists.get(idx_p, 0.0)

            def _tournament_select() -> np.ndarray:
                i1, i2 = rng_nat.randrange(len(pop_vecs)), rng_nat.randrange(len(pop_vecs))
                r1, r2 = rank_map.get(i1, 99), rank_map.get(i2, 99)
                if r1 < r2:
                    return pop_vecs[i1]
                if r2 < r1:
                    return pop_vecs[i2]
                return pop_vecs[i1] if crowd_map.get(i1, 0.0) >= crowd_map.get(i2, 0.0) else pop_vecs[i2]

            offspring_vecs: List[np.ndarray] = []
            while len(offspring_vecs) < pop_size:
                p1, p2 = _tournament_select(), _tournament_select()
                if helical_crossover and rng_nat.random() < 0.55:
                    child = np.where(polar_var_mask, p1, p2)
                else:
                    child = np.where([rng_nat.random() < 0.5 for _ in range(n_edit)], p1, p2)
                if rng_nat.random() < 0.75:
                    vi = _sample_var_index(rng_nat)
                    if rng_nat.random() < 0.25 and int(child[vi]) != int(base_edit_vec[vi]):
                        child[vi] = base_edit_vec[vi]
                    else:
                        child[vi] = _sample_token_for_var(vi, rng_nat, exclude_idx=int(child[vi]))
                child = _repair_vec(child, rng_nat)
                if _decode_vec(child)[2] != base_raw_key:
                    offspring_vecs.append(child)

            combined_vecs = pop_vecs + offspring_vecs
            uniq_vecs: List[np.ndarray] = []
            uniq_keys: List[str] = []
            seen_comb: set[str] = set()
            decoded_comb: List[Tuple[str, Dict[int, str], str]] = []
            for v in combined_vecs:
                dec = _decode_vec(v)
                if dec[2] != base_raw_key and dec[2] not in seen_comb:
                    seen_comb.add(dec[2])
                    uniq_vecs.append(v)
                    uniq_keys.append(dec[2])
                    decoded_comb.append(dec)

            _evaluate_decoded_batch(decoded_comb)
            comb_objs = np.array([eval_cache[rk][0] for rk in uniq_keys], dtype=float)
            comb_cvs = np.array([float(np.sum(np.maximum(0.0, eval_cache[rk][1]))) for rk in uniq_keys], dtype=float)
            comb_fronts = _constrained_non_dominated_sort(comb_objs, comb_cvs)

            next_pop: List[np.ndarray] = []
            for front in comb_fronts:
                if len(next_pop) + len(front) <= pop_size:
                    next_pop.extend(uniq_vecs[idx_f] for idx_f in front)
                else:
                    c_dists = _compute_crowding_distance(comb_objs, front)
                    sorted_by_crowd = sorted(front, key=lambda idx_f: c_dists.get(idx_f, 0.0), reverse=True)
                    next_pop.extend(uniq_vecs[idx_f] for idx_f in sorted_by_crowd[: pop_size - len(next_pop)])
                    break
            pop_vecs = next_pop
            _record_generation_metrics(gen_idx)

    # Clasificar el archivo completo evaluado con dominancia restringida (factibles primero en Rank 1)
    all_keys = list(eval_cache.keys())
    all_objs = np.array([eval_cache[k][0] for k in all_keys], dtype=float)
    all_cvs = np.array([float(np.sum(np.maximum(0.0, eval_cache[k][1]))) for k in all_keys], dtype=float)
    final_fronts = _constrained_non_dominated_sort(all_objs, all_cvs)

    all_candidates: List[MutantCandidate] = []
    obj_by_key: Dict[str, np.ndarray] = {k: eval_cache[k][0] for k in all_keys}
    for f_rank, front in enumerate(final_fronts, start=1):
        c_dists = _compute_crowding_distance(all_objs, front)
        for idx_s in front:
            key_s = all_keys[idx_s]
            _, _, cand_obj = eval_cache[key_s]
            cand_obj.pareto_rank = f_rank
            cand_obj.crowding_distance = round(float(c_dists.get(idx_s, 0.0)), 3)
            all_candidates.append(cand_obj)

    knee_keys = _identify_pareto_knee_points(all_candidates, obj_by_key, max_knees=3)
    knee_set = set(knee_keys)

    all_candidates.sort(
        key=lambda c: (
            c.pareto_rank,
            not (c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass),
            not c.is_knee_point,
            c.target_distance_xy if obj_mode != "pareto_free_3obj" else -c.potency_score,
            -(c.record.functional.conservative_desirability or c.record.functional.desirability_score),
            c.hamming_distance,
        )
    )

    pareto_candidates = [c for c in all_candidates if c.pareto_rank == 1]
    if len(pareto_candidates) < 5:
        pareto_candidates = all_candidates[:12]

    knee_candidates = [c for c in all_candidates if c.record.raw_sequence in knee_set]
    final_hv = (
        convergence_history[-1]["hypervolume"]
        if convergence_history
        else _compute_normalized_hypervolume(all_objs, all_cvs, hv_ref_point)
    )
    map_elites = _build_map_elites_archive(
        candidates=all_candidates,
        x_col=x_col,
        y_col=y_col,
        objective_mode=obj_mode,
        target_x=target_x,
        target_y=target_y,
        grid_size=5,
    )

    return {
        "pareto_candidates": pareto_candidates[:20],
        "all_candidates": all_candidates,
        "knee_candidates": knee_candidates,
        "backend_used": backend_used,
        "algorithm": algo_key,
        "objective_mode": obj_mode,
        "chemical_alphabet_mode": chemical_alphabet_mode,
        "llr_source": llr_source,
        "x_col": x_col,
        "y_col": y_col,
        "target_x": target_x,
        "target_y": target_y,
        "tol_x": eff_tol_x,
        "tol_y": eff_tol_y,
        "convergence_history": convergence_history,
        "final_hypervolume": final_hv,
        "map_elites": map_elites,
        "runtime_sec": round(_time.perf_counter() - t_start, 3),
        "n_unique_evaluated": len(eval_cache),
    }


# =====================================================================
# 4. CIERRE DEL BUCLE CÍCLICO (REINYECCIÓN AL MÓDULO 1 — Gen_N+1)
# =====================================================================


def candidates_to_dataframe(
    candidates: Sequence[MutantCandidate],
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
) -> pd.DataFrame:
    """Convierte una lista de `MutantCandidate` en un DataFrame tabular con métricas diferenciales."""
    rows: List[Dict[str, Any]] = []
    for c in candidates:
        flat = c.record.to_flat_dict()
        row: Dict[str, Any] = {
            "name": c.record.name,
            "generation": f"Gen_{c.record.generation}",
            "pareto_rank": f"🏆 Rodilla (F1)" if c.is_knee_point else f"Frente {c.pareto_rank}",
            "mutations": ", ".join(c.mutations),
            "hamming_distance": c.hamming_distance,
            "viability_status": flat["viability_status"],
            "desirability_score": flat["desirability_score"],
            "potency_score": round(c.potency_score, 3),
            "safety_score": round(c.safety_score, 3),
            "esm2_llr_delta": round(c.esm2_llr_delta, 3),
            "selectivity_index": flat["selectivity_index"],
            "target_distance_xy": round(c.target_distance_xy, 3),
            "net_charge_ph7_4": flat["net_charge_ph7_4"],
            "delta_charge": c.delta_charge,
            "mu_h": flat["mu_h"],
            "delta_mu_h": c.delta_mu_h,
            "hydrophobic_ratio": flat["hydrophobic_ratio"],
            "aliphatic_index": flat["aliphatic_index"],
            "boman_index": flat["boman_index"],
            "acp_score": flat["acp_score"],
            "delta_acp_score": c.delta_acp_score,
            "hc50_um": flat["hc50_um"],
            "delta_hc50_um": c.delta_hc50_um,
            "tox_hemo_sum": flat["tox_hemo_sum"],
            "half_life_min": flat["half_life_min"],
            "delta_half_life_min": c.delta_half_life_min,
            "developability_score": flat["developability_score"],
            "conservative_desirability": flat["conservative_desirability"],
            "ad_status": flat["ad_status"],
            "ad_distance": flat["ad_distance"],
            "trypsin_sites": flat["trypsin_sites"],
            "spps_difficulty_score": flat["spps_difficulty_score"],
            "raw_sequence": c.record.raw_sequence,
            "canonical_sequence": c.record.canonical_sequence,
        }
        if x_col and x_col not in row:
            row[x_col] = flat.get(x_col, 0.0)
        if y_col and y_col not in row:
            row[y_col] = flat.get(y_col, 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def reinject_mutants_into_pool(
    peptide_pool: List[PeptideRecord],
    selected_candidates: Sequence[MutantCandidate],
) -> int:
    """
    Reinyecta los mutantes seleccionados hacia `st.session_state["peptide_pool"]`
    como nueva generación (`Gen_N+1`), verificando trazabilidad completa y
    evitando duplicados equivalentes por `(canonical_sequence, modification_signature)`.
    """
    from src.ingest_panel0 import record_chemical_key

    existing_keys = {record_chemical_key(r) for r in peptide_pool}
    added = 0
    for cand in selected_candidates:
        rec = cand.record
        c_key = record_chemical_key(rec)
        if c_key in existing_keys:
            continue
        peptide_pool.append(rec)
        existing_keys.add(c_key)
        added += 1
    return added


# =====================================================================
# 5. VISUALIZACIONES INTERACTIVAS PLOTLY (PANEL 4)
# =====================================================================


def plot_infill_chemical_space_trajectory(
    seed_record: PeptideRecord,
    pool_records: Sequence[PeptideRecord],
    infill_result: Dict[str, Any],
    selected_ids: Optional[Sequence[str]] = None,
) -> go.Figure:
    """
    Visualiza en el espacio químico 2D `(x_col, y_col)`:
    - Los péptidos actuales del Pool.
    - La secuencia semilla (`seed_record`).
    - La diana objetivo vacía `(X*, Y*)` con su caja/zona de tolerancia `(±tol_x, ±tol_y)`.
    - La nube de variantes exploradas por NSGA-II y el Frente de Pareto (`Rank 1`).
    - Vectores de extrapolación desde la secuencia semilla hacia los mejores mutantes.
    """
    x_col = infill_result["x_col"]
    y_col = infill_result["y_col"]
    target_x = float(infill_result["target_x"])
    target_y = float(infill_result["target_y"])
    tol_x = float(infill_result["tol_x"])
    tol_y = float(infill_result["tol_y"])
    all_cands: Sequence[MutantCandidate] = infill_result.get("all_candidates", [])
    pareto_cands: Sequence[MutantCandidate] = infill_result.get("pareto_candidates", [])

    x_title = PLOTTABLE_DESCRIPTOR_LABELS.get(x_col, x_col)
    y_title = PLOTTABLE_DESCRIPTOR_LABELS.get(y_col, y_col)

    fig = go.Figure()

    # 1. Región rectangular/elíptica de tolerancia alrededor del punto objetivo (X*, Y*)
    fig.add_shape(
        type="rect",
        x0=target_x - tol_x,
        x1=target_x + tol_x,
        y0=target_y - tol_y,
        y1=target_y + tol_y,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="#10B981", width=2, dash="dash"),
    )

    # 2. Pool actual de referencia
    if pool_records:
        sel_set = set(selected_ids or [])
        px = [float(r.to_flat_dict().get(x_col, 0.0)) for r in pool_records]
        py = [float(r.to_flat_dict().get(y_col, 0.0)) for r in pool_records]
        pnames = [f"⭐ {r.name}" if r.id in sel_set else r.name for r in pool_records]
        psizes = [15 if r.id in sel_set else 10 for r in pool_records]
        pcolors = ["#F59E0B" if r.id in sel_set else "#64748B" for r in pool_records]
        fig.add_trace(
            go.Scatter(
                x=px,
                y=py,
                mode="markers+text",
                name="Pool Activo",
                text=pnames,
                textposition="bottom center",
                textfont=dict(size=10, color="#94A3B8"),
                marker=dict(size=psizes, color=pcolors, symbol="circle", opacity=0.85),
            )
        )

    # 3. Nube de variantes exploradas (Rank > 1)
    non_pareto = [c for c in all_cands if c.pareto_rank > 1]
    if non_pareto:
        nx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in non_pareto]
        ny_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in non_pareto]
        fig.add_trace(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers",
                name=f"Exploración NSGA-II ({len(non_pareto)})",
                marker=dict(size=8, color="#3B82F6", opacity=0.45),
                text=[f"{c.record.name} ({', '.join(c.mutations)})" for c in non_pareto],
                hovertemplate="<b>%{text}</b><br>X: %{x:.2f} | Y: %{y:.2f}<extra></extra>",
            )
        )

    # 4. Frente de Pareto (Rank 1)
    if pareto_cands:
        fx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in pareto_cands]
        fy_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in pareto_cands]
        fig.add_trace(
            go.Scatter(
                x=fx_vals,
                y=fy_vals,
                mode="markers+text",
                name=f"🏆 Frente de Pareto / Óptimos ({len(pareto_cands)})",
                text=[",".join(c.mutations[:2]) for c in pareto_cands],
                textposition="top center",
                textfont=dict(size=10, color="#A7F3D0"),
                marker=dict(
                    size=13,
                    color="#10B981",
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=1.4),
                ),
                customdata=np.stack(
                    [
                        [c.record.name for c in pareto_cands],
                        [", ".join(c.mutations) for c in pareto_cands],
                        [c.hamming_distance for c in pareto_cands],
                        [c.target_distance_xy for c in pareto_cands],
                        [c.record.functional.desirability_score for c in pareto_cands],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Mutaciones (%{customdata[2]} aa): %{customdata[1]}<br>"
                    "X: %{x:.2f} | Y: %{y:.2f}<br>"
                    "Dist. al Objetivo (X*, Y*): %{customdata[3]:.3f}<br>"
                    "Deseabilidad M2: %{customdata[4]:.3f}<extra></extra>"
                ),
            )
        )

    # 4b. Destacar Puntos Rodilla (Pareto Knee Points) con estrella dorada
    knee_cands = [c for c in pareto_cands if c.is_knee_point]
    if knee_cands:
        kx_vals = [float(c.record.to_flat_dict().get(x_col, 0.0)) for c in knee_cands]
        ky_vals = [float(c.record.to_flat_dict().get(y_col, 0.0)) for c in knee_cands]
        fig.add_trace(
            go.Scatter(
                x=kx_vals,
                y=ky_vals,
                mode="markers+text",
                name=f"🏆 Knee Points ({len(knee_cands)})",
                text=[f"🏆 {','.join(c.mutations[:2])}" for c in knee_cands],
                textposition="bottom center",
                textfont=dict(size=10, color="#FDE68A"),
                marker=dict(
                    size=17,
                    color="#F59E0B",
                    symbol="star",
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                hovertext=[
                    f"<b>🏆 Knee Point: {c.record.name}</b><br>Mutaciones: {', '.join(c.mutations)}"
                    f"<br>Potencia: {c.potency_score:.2f} | Seguridad: {c.safety_score:.2f}"
                    f"<br>Deseabilidad: {c.record.functional.desirability_score:.3f}"
                    for c in knee_cands
                ],
                hoverinfo="text",
            )
        )

    # 5. Secuencia Semilla Base y flechas de trayectoria hacia los 3 mutantes más cercanos a (X*, Y*)
    seed_flat = seed_record.to_flat_dict()
    sx = float(seed_flat.get(x_col, 0.0))
    sy = float(seed_flat.get(y_col, 0.0))

    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[sy],
            mode="markers+text",
            name=f"🌱 Semilla ({seed_record.name})",
            text=[f"🌱 {seed_record.name}"],
            textposition="bottom right",
            marker=dict(
                size=16,
                color="#F59E0B",
                symbol="star",
                line=dict(color="#FFFFFF", width=1.8),
            ),
        )
    )

    # 6. Punto Objetivo Vacío (X*, Y*)
    fig.add_trace(
        go.Scatter(
            x=[target_x],
            y=[target_y],
            mode="markers+text",
            name="🎯 Objetivo Vacío (X*, Y*)",
            text=["🎯 Diana (X*, Y*)"],
            textposition="top right",
            textfont=dict(size=12, color="#F43F5E"),
            marker=dict(
                size=18,
                color="#F43F5E",
                symbol="cross",
                line=dict(color="#FFFFFF", width=2.0),
            ),
        )
    )

    # Flechas desde la semilla hacia los 3 mutantes más cercanos al objetivo
    top_closest = sorted(all_cands, key=lambda c: c.target_distance_xy)[:3]
    for c_best in top_closest:
        bx = float(c_best.record.to_flat_dict().get(x_col, 0.0))
        by = float(c_best.record.to_flat_dict().get(y_col, 0.0))
        fig.add_annotation(
            x=bx,
            y=by,
            ax=sx,
            ay=sy,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=1.8,
            arrowcolor="#38BDF8",
            opacity=0.8,
        )

    fig.update_layout(
        title=dict(
            text=f"Extrapolación Evolutiva NSGA-II desde {seed_record.name} hacia Diana Vacía (X*, Y*)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_pareto_front_tradeoff(
    candidates: Sequence[MutantCandidate],
    objective_mode: str = "infill_3obj",
) -> go.Figure:
    """
    Grafica el compromiso multiobjetivo (Frente de Pareto):
      - En modos `infill_*`: Cercanía a `(X*, Y*)` vs. Deseabilidad M2 (o Potencia vs. Seguridad en `pareto_free_3obj`),
        coloreado por Distancia de Hamming y resaltando los *Knee Points* con estrella dorada.
    """
    fig = go.Figure()
    if not candidates:
        return fig

    free_mode = objective_mode == "pareto_free_3obj"
    x_vals = [c.potency_score for c in candidates] if free_mode else [c.target_distance_xy for c in candidates]
    y_vals = [c.safety_score for c in candidates] if free_mode else [c.record.functional.desirability_score for c in candidates]
    hamming_vals = [c.hamming_distance for c in candidates]
    labels = [f"{c.record.name} ({', '.join(c.mutations)})" for c in candidates]

    symbols = [
        "star" if c.is_knee_point else ("diamond" if c.pareto_rank == 1 else "circle")
        for c in candidates
    ]
    sizes = [
        18 if c.is_knee_point else (14 if c.pareto_rank == 1 else 9)
        for c in candidates
    ]

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers+text",
            name="Variantes Evaluadas",
            text=[("🏆 " if c.is_knee_point else "") + ",".join(c.mutations[:2]) for c in candidates],
            textposition="top center",
            marker=dict(
                size=sizes,
                color=hamming_vals,
                colorscale="Plasma",
                showscale=True,
                colorbar=dict(title="Mutaciones (d_H)", dtick=1),
                symbol=symbols,
                line=dict(color="#FFFFFF", width=1.3),
            ),
            customdata=np.stack(
                [
                    labels,
                    [c.pareto_rank for c in candidates],
                    [c.record.functional.hc50_um for c in candidates],
                    [c.record.functional.acp_score for c in candidates],
                    [c.potency_score for c in candidates],
                    [c.safety_score for c in candidates],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Frente Pareto #%{customdata[1]})<br>"
                + (
                    "Potencia: %{x:.3f} | Seguridad: %{y:.3f}<br>"
                    if free_mode
                    else "Distancia al Objetivo (X*, Y*): %{x:.3f}<br>Deseabilidad Compuesta M2: %{y:.3f}<br>"
                )
                + "HC50 Predicha: %{customdata[2]:.1f} µM | Score ACP: %{customdata[3]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                "Frente de Pareto Libre: Potencia Terapéutica vs. Seguridad/Estabilidad (★ = Knee Points)"
                if free_mode
                else "Frente de Pareto Multiobjetivo: Cercanía a (X*, Y*) vs. Deseabilidad M2 (★ = Knee Points)"
            ),
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=(
            "Potencia Terapéutica [0–1] (Mayor = Mejor)"
            if free_mode
            else "Distancia Normalizada a (X*, Y*) [Menor = Más cercano a la diana]"
        ),
        yaxis_title=(
            "Seguridad y Estabilidad [0–1] (Mayor = Mejor)"
            if free_mode
            else "Puntaje de Deseabilidad Multiobjetivo M2 [Mayor = Mejor]"
        ),
        template="plotly_dark",
        height=520,
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def plot_nsga_convergence_history(
    convergence_history: Sequence[Dict[str, Any]],
    algorithm_label: str = "SMS-EMOA",
) -> go.Figure:
    """
    Grafica la curva de convergencia evolutiva por generación:
      - Eje Y izquierdo: Hipervolumen normalizado del archivo factible (`HV ∈ [0, 1]`).
      - Eje Y derecho: Porcentaje acumulado de soluciones factibles (`% Viables + Desarrollables`).
    """
    fig = go.Figure()
    if not convergence_history:
        return fig

    gens = [int(r["generation"]) for r in convergence_history]
    hvs = [float(r["hypervolume"]) for r in convergence_history]
    feas_pct = [round(100.0 * float(r["feasible_ratio"]), 1) for r in convergence_history]
    uniq = [int(r["unique_evaluated"]) for r in convergence_history]

    fig.add_trace(
        go.Scatter(
            x=gens,
            y=hvs,
            mode="lines+markers",
            name="Hipervolumen Normalizado (HV)",
            line=dict(color="#10B981", width=3),
            marker=dict(size=8, color="#34D399"),
            customdata=uniq,
            hovertemplate="Gen %{x}<br>HV: %{y:.4f}<br>Secuencias únicas: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gens,
            y=feas_pct,
            mode="lines+markers",
            name="% Soluciones Factibles (M2 + Dev)",
            yaxis="y2",
            line=dict(color="#38BDF8", width=2, dash="dash"),
            marker=dict(size=6, color="#7DD3FC"),
            hovertemplate="Gen %{x}<br>Factibles: %{y:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Convergencia de Hipervolumen ({algorithm_label}) y Tasa de Factibilidad",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Generación Evolutiva",
        yaxis=dict(title="Hipervolumen Normalizado [0–1]", range=[0, max(0.05, max(hvs) * 1.12)]),
        yaxis2=dict(
            title="% Soluciones Factibles",
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False,
        ),
        template="plotly_dark",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=50, r=55, t=75, b=45),
    )
    return fig


def plot_map_elites_grid(map_elites: Dict[str, Any]) -> go.Figure:
    """
    Visualiza el archivo Calidad-Diversidad **MAP-Elites (MOQD)** (grilla 5×5):
    cada celda muestra el mejor candidato único descubierto en ese nicho biofísico.
    """
    fig = go.Figure()
    score_grid = map_elites.get("score_grid") or []
    if not score_grid:
        return fig

    x_centers = [f"{v:.2f}" for v in map_elites.get("x_centers", [])]
    y_centers = [f"{v:.2f}" for v in map_elites.get("y_centers", [])]
    text_grid = map_elites.get("text_grid", [])
    hover_grid = map_elites.get("hover_grid", [])

    fig.add_trace(
        go.Heatmap(
            z=score_grid,
            x=x_centers,
            y=y_centers,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=10),
            hovertext=hover_grid,
            hoverinfo="text",
            colorscale="Viridis",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Deseabilidad"),
            xgap=3,
            ygap=3,
        )
    )

    cov = map_elites.get("coverage_pct", 0.0)
    qd = map_elites.get("qd_score", 0.0)
    fig.update_layout(
        title=dict(
            text=f"Archivo Calidad-Diversidad MAP-Elites (Cobertura={cov:.1f}% | QD-Score={qd:.2f})",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title=str(map_elites.get("x_label", "Eje X")),
        yaxis_title=str(map_elites.get("y_label", "Eje Y")),
        template="plotly_dark",
        height=390,
        margin=dict(l=55, r=40, t=75, b=50),
    )
    return fig


def plot_mutation_alignment_matrix(
    seed_record: PeptideRecord,
    candidates: Sequence[MutantCandidate],
    max_rows: int = 12,
) -> go.Figure:
    """
    Construye un mapa de alineamiento posicional comparando la secuencia semilla (fila superior)
    con los mutantes generados, resaltando posiciones bloqueadas manualmente (🔒) y mutaciones (*).
    """
    fig = go.Figure()
    base_seq = seed_record.canonical_sequence
    locked_set = set(seed_record.locked_positions or [])
    shown = list(candidates[:max_rows])

    row_names = [f"🌱 {seed_record.name} (Semilla)"] + [
        f"{c.record.name} (d_H={c.hamming_distance})" for c in shown
    ]
    seqs = [base_seq] + [c.record.canonical_sequence for c in shown]

    z_matrix: List[List[float]] = []
    text_matrix: List[List[str]] = []
    hover_matrix: List[List[str]] = []

    for r_idx, seq_str in enumerate(seqs):
        z_row: List[float] = []
        t_row: List[str] = []
        h_row: List[str] = []
        for pos_idx, aa in enumerate(seq_str, start=1):
            is_locked = pos_idx in locked_set
            is_mutated = (r_idx > 0) and (aa != base_seq[pos_idx - 1])

            if is_mutated:
                z_val = 2.0  # Resaltar sustitución puntual
                cell_lbl = f"*{aa}"
                status_str = f"Mutado ({base_seq[pos_idx - 1]}{pos_idx}{aa})"
            elif is_locked:
                z_val = 1.0  # Posición bloqueada manualmente
                cell_lbl = f"🔒{aa}" if r_idx == 0 else aa
                status_str = "Bloqueado manualmente (Conservado)"
            else:
                z_val = 0.2
                cell_lbl = aa
                status_str = "Conservado (Libre)"

            z_row.append(z_val)
            t_row.append(cell_lbl)
            h_row.append(
                f"<b>{row_names[r_idx]}</b><br>"
                f"Posición {pos_idx}: {aa}<br>"
                f"Estado: {status_str}<br>"
                f"H (Eisenberg): {EISENBERG_SCALE.get(aa, 0.0):.2f}"
            )
        z_matrix.append(z_row)
        text_matrix.append(t_row)
        hover_matrix.append(h_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix[::-1],
            x=[f"{i}:{base_seq[i-1]}" for i in range(1, len(base_seq) + 1)],
            y=row_names[::-1],
            text=text_matrix[::-1],
            texttemplate="%{text}",
            hovertext=hover_matrix[::-1],
            hoverinfo="text",
            colorscale=[
                [0.0, "#1E293B"],
                [0.5, "#334155"],
                [1.0, "#10B981"],
            ],
            showscale=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="Matriz de Alineamiento de Secuencias Mutadas (* = Sustitución puntual | 🔒 = Posición bloqueada)",
            x=0.5,
            font=dict(size=14),
        ),
        xaxis_title="Posición y Residuo en Secuencia Semilla",
        yaxis_title="Secuencia / Mutante",
        template="plotly_dark",
        height=max(320, 42 * len(row_names) + 110),
        margin=dict(l=40, r=40, t=70, b=40),
    )
    return fig
