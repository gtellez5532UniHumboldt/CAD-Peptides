"""
Módulo de Desarrollabilidad Preclínica Determinista (src/developability.py).

Evalúa cuatro dimensiones críticas de viabilidad preclínica ausentes en los filtros
fisicoquímicos básicos:
1. Susceptibilidad proteolítica (Tripsina, Quimotripsina, Elastasa de neutrófilos y Pepsina),
   reconociendo protección conferida por D-aminoácidos, residuos no naturales (Orn, Dab, Dap,
   Aib, Nle, Nva, Cha, Cit, Hyp) y Prolina en P1'.
2. Propensión a agregación / amiloidogenicidad mediante la escala empírica AGGRESCAN (a3v)
   con perfil de ventana deslizante de 5 residuos (a4v) y detección de hotspots.
3. Solubilidad acuosa intrínseca (escala inspirada en CamSol combinada con balance carga/hidrofobicidad).
4. Dificultad de síntesis peptídica en fase sólida (SPPS): tramos beta-ramificados, corridas
   hidrofóbicas, riesgo de aspartimida (DG/DS/DN/DD), oxidación (M/C), ciclación N-terminal (Q)
   y alertas conformacionales para la hélice alfa (quiebres P, bisagras G, D-aa aislados).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from src.models import DevelopabilityReport

# Escala empírica AGGRESCAN (Conchillo-Solé et al., 2007, BMC Bioinformatics) — valores a3v
AGGRESCAN_A3V: Dict[str, float] = {
    "I": 1.822,
    "F": 1.754,
    "V": 1.594,
    "L": 1.380,
    "Y": 1.159,
    "W": 1.037,
    "M": 0.910,
    "C": 0.604,
    "A": -0.036,
    "T": -0.159,
    "S": -0.294,
    "G": -0.535,
    "H": -1.033,
    "Q": -1.231,
    "R": -1.240,
    "K": -1.312,
    "N": -1.302,
    "E": -1.412,
    "D": -1.836,
    "P": -0.334,
}

# Escala de solubilidad intrínseca por residuo (normalizada, inspirada en CamSol / Kyte-Doolittle invertida)
INTRINSIC_SOLUBILITY_SCALE: Dict[str, float] = {
    "D": 1.00,
    "E": 0.96,
    "K": 0.95,
    "R": 0.88,
    "N": 0.72,
    "Q": 0.68,
    "S": 0.62,
    "T": 0.55,
    "H": 0.60,
    "P": 0.52,
    "G": 0.45,
    "A": 0.35,
    "C": 0.15,
    "M": 0.12,
    "Y": 0.08,
    "V": -0.25,
    "L": -0.45,
    "I": -0.52,
    "F": -0.68,
    "W": -0.72,
}

# Residuos no naturales que bloquean reconocimiento en sitio activo de proteasas séricas
PROTEASE_BLOCKING_NNAAS: Set[str] = {
    "Orn",
    "Dab",
    "Dap",
    "Aib",
    "Nle",
    "Nva",
    "Cha",
    "Cit",
    "Hyp",
}

HYDROPHOBIC_SPPS_SET: Set[str] = {"A", "V", "I", "L", "M", "F", "W"}
BETA_BRANCHED_SET: Set[str] = {"V", "I", "T"}
ASPARTIMIDE_MOTIFS: Tuple[str, ...] = ("DG", "DS", "DN", "DD", "DA")


def _is_protease_protected_pos(
    pos_1based: int,
    non_natural_positions: Optional[Dict[int, str]],
) -> bool:
    """Retorna True si la posición 1-based tiene un D-aminoácido o NNAA protector frente a proteasas."""
    if not non_natural_positions:
        return False
    mod = non_natural_positions.get(pos_1based)
    if not mod:
        return False
    if mod.startswith("d") and len(mod) == 2:
        return True
    return mod in PROTEASE_BLOCKING_NNAAS


def analyze_proteolytic_cleavage(
    canonical_sequence: str,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> Dict[str, object]:
    """
    Escanea sitios de clivaje para Tripsina, Quimotripsina, Elastasa y Pepsina.
    Un corte en el enlace P1-P1' (entre pos i e i+1) se considera protegido si P1 o P1'
    posee un D-aminoácido o NNAA resistente, o si P1' es Prolina (regla clásica de Keil).
    """
    seq = canonical_sequence.strip().upper()
    n = len(seq)
    nnaas = non_natural_positions or {}

    unprotected: Dict[str, List[int]] = {
        "trypsin": [],
        "chymotrypsin": [],
        "elastase": [],
        "pepsin": [],
    }
    protected_count = 0

    for i in range(n - 1):
        p1 = seq[i]
        p1_prime = seq[i + 1]
        pos_p1 = i + 1
        pos_p1_prime = i + 2
        is_mod_protected = _is_protease_protected_pos(pos_p1, nnaas) or _is_protease_protected_pos(
            pos_p1_prime, nnaas
        )

        # 1. Tripsina: corta C-terminal a K o R (excepto si P1' = P)
        if p1 in ("K", "R") and p1_prime != "P":
            if is_mod_protected:
                protected_count += 1
            else:
                unprotected["trypsin"].append(pos_p1)

        # 2. Quimotripsina (alta especificidad): F, W, Y, L (excepto si P1' = P)
        if p1 in ("F", "W", "Y", "L") and p1_prime != "P":
            if is_mod_protected:
                protected_count += 1
            else:
                unprotected["chymotrypsin"].append(pos_p1)

        # 3. Elastasa de neutrófilos: V, A, I (excepto si P1' = P)
        if p1 in ("V", "A", "I") and p1_prime != "P":
            if is_mod_protected:
                protected_count += 1
            else:
                unprotected["elastase"].append(pos_p1)

        # 4. Pepsina (pH ácido): F, L, W, Y en P1 o P1' (excepto si P1' = P)
        if (p1 in ("F", "L", "W", "Y") or p1_prime in ("F", "L", "W", "Y")) and p1_prime != "P":
            if is_mod_protected:
                protected_count += 1
            else:
                unprotected["pepsin"].append(pos_p1)

    total_unprot = sum(len(v) for v in unprotected.values())
    total_detected = total_unprot + protected_count
    protection_pct = (100.0 * protected_count / total_detected) if total_detected > 0 else 100.0
    density_per_10 = (10.0 * total_unprot / max(n, 1)) if n > 0 else 0.0

    return {
        "cleavage_positions": unprotected,
        "trypsin_sites": len(unprotected["trypsin"]),
        "chymotrypsin_sites": len(unprotected["chymotrypsin"]),
        "elastase_sites": len(unprotected["elastase"]),
        "pepsin_sites": len(unprotected["pepsin"]),
        "total_unprotected": total_unprot,
        "protected_sites": protected_count,
        "proteolysis_protection_pct": round(protection_pct, 1),
        "proteolysis_density_per_10aa": round(density_per_10, 2),
    }


def analyze_aggregation_aggrescan(
    canonical_sequence: str,
    window_size: int = 5,
    hotspot_threshold: float = -0.02,
) -> Tuple[float, float, List[str]]:
    """
    Calcula el perfil AGGRESCAN (a3v medio y máximo de ventana a4v) e identifica hotspots
    amiloidogénicos / propensos a agregación (ventanas contiguas con a4v > -0.02).
    """
    seq = canonical_sequence.strip().upper()
    if not seq:
        return 0.0, 0.0, []

    vals = [AGGRESCAN_A3V.get(aa, 0.0) for aa in seq]
    mean_a3v = sum(vals) / len(vals)

    w = min(window_size, len(vals))
    if w <= 1:
        return round(mean_a3v, 3), round(mean_a3v, 3), []

    win_avgs = [sum(vals[i : i + w]) / w for i in range(len(vals) - w + 1)]
    max_a4v = max(win_avgs)

    # Identificar intervalos contiguos sobre el umbral de hotspot de AGGRESCAN
    hotspots: List[str] = []
    in_hot = False
    start_idx = 0
    for i, score in enumerate(win_avgs):
        if score > hotspot_threshold and not in_hot:
            in_hot = True
            start_idx = i
        elif score <= hotspot_threshold and in_hot:
            in_hot = False
            end_pos = i - 1 + w
            sub = seq[start_idx:end_pos]
            peak = max(win_avgs[start_idx:i])
            hotspots.append(f"{start_idx + 1}-{end_pos}:{sub} (a4v={peak:.2f})")
    if in_hot:
        end_pos = len(vals)
        sub = seq[start_idx:end_pos]
        peak = max(win_avgs[start_idx:])
        hotspots.append(f"{start_idx + 1}-{end_pos}:{sub} (a4v={peak:.2f})")

    return round(mean_a3v, 3), round(max_a4v, 3), hotspots


def analyze_intrinsic_solubility(
    canonical_sequence: str,
    net_charge_ph7_4: float,
    hydrophobic_ratio: float,
) -> float:
    """
    Estima la solubilidad acuosa intrínseca normalizada en [0, 1] combinando escala de
    solubilidad por residuo (tipo CamSol), densidad de carga neta (repulsión coloidal)
    y penalización por hidrofobicidad/aromaticidad excesiva.
    """
    seq = canonical_sequence.strip().upper()
    n = max(len(seq), 1)
    if not seq:
        return 0.5

    raw_mean = sum(INTRINSIC_SOLUBILITY_SCALE.get(aa, 0.0) for aa in seq) / n
    # Mapear rango típico [-0.65, +0.75] a [0, 1]
    base_sol = (raw_mean + 0.65) / 1.40

    # Repulsión electrostática favorece solubilidad (cerca del pI precipita -> |q| < 1 penaliza)
    charge_density = abs(net_charge_ph7_4) / n
    charge_bonus = min(charge_density * 0.65, 0.22) if abs(net_charge_ph7_4) >= 1.5 else -0.18

    # Penalización por fracción hidrofóbica alta (>0.55) o exceso de aromáticos insolubles
    hydro_pen = max(0.0, (hydrophobic_ratio - 0.55) * 0.90)
    arom_frac = sum(1 for aa in seq if aa in ("F", "W", "Y")) / n
    arom_pen = max(0.0, (arom_frac - 0.25) * 0.70)

    sol = max(0.0, min(1.0, base_sol + charge_bonus - hydro_pen - arom_pen))
    return round(float(sol), 3)


def analyze_spps_difficulty(
    canonical_sequence: str,
    n_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> Tuple[float, List[str]]:
    """
    Evalúa la dificultad de síntesis química en fase sólida (Fmoc-SPPS) en escala [0, 100].
    """
    seq = canonical_sequence.strip().upper()
    n = len(seq)
    if n == 0:
        return 0.0, []

    score = 0.0
    flags: List[str] = []

    # 1. Longitud de cadena
    if n > 30:
        score += min(25.0, (n - 30) * 1.8)
        flags.append(f"Cadena larga ({n} aa > 30 aa): caída acumulada de rendimiento SPPS")

    # 2. Corridas hidrofóbicas consecutivas (>= 5 aa -> agregación en resina)
    max_hydro_run = 0
    curr_run = 0
    for aa in seq:
        if aa in HYDROPHOBIC_SPPS_SET:
            curr_run += 1
            max_hydro_run = max(max_hydro_run, curr_run)
        else:
            curr_run = 0
    if max_hydro_run >= 5:
        score += 22.0 + (max_hydro_run - 5) * 5.0
        flags.append(f"Tramo hidrofóbico continuo ({max_hydro_run} aa): riesgo de agregación en resina")

    # 3. Tramos beta-ramificados (V, I, T >= 3 consecutivos -> acoplamiento lento)
    max_beta_run = 0
    curr_beta = 0
    for aa in seq:
        if aa in BETA_BRANCHED_SET:
            curr_beta += 1
            max_beta_run = max(max_beta_run, curr_beta)
        else:
            curr_beta = 0
    if max_beta_run >= 3:
        score += 18.0 + (max_beta_run - 3) * 6.0
        flags.append(f"Tramo β-ramificado ({max_beta_run} aa V/I/T): acoplamiento estéricamente impedido")

    # 4. Riesgo de formación de aspartimida (DG, DS, DN, DD, DA)
    asp_hits = [m for m in ASPARTIMIDE_MOTIFS if m in seq]
    if asp_hits:
        score += 15.0 * len(asp_hits)
        flags.append(f"Riesgo de aspartimida ({', '.join(asp_hits)}) durante desprotección Fmoc")

    # 5. Oxidación (Met) y disulfuros / tiol libre (Cys)
    n_cys = seq.count("C")
    n_met = seq.count("M")
    if n_cys > 0:
        score += 12.0 + 4.0 * max(0, n_cys - 1)
        flags.append(f"Contiene {n_cys} Cys: riesgo de dimerización/oxidación no controlada")
    if n_met > 0:
        score += 8.0 * n_met
        flags.append(f"Contiene {n_met} Met: susceptibilidad a oxidación a sulfóxido (considerar [Nle])")

    # 6. Ciclación N-terminal de Glutamina a ácido piroglutámico (si N-term libre)
    if seq.startswith("Q") and not n_term_mod:
        score += 10.0
        flags.append("Gln N-terminal libre: riesgo de ciclación a piroglutamato")

    # 7. Doble Prolina o Aib-Aib consecutivo (acoplamiento difícil)
    if "PP" in seq:
        score += 10.0
        flags.append("Motivo PP: acoplamiento estericamente lento y riesgo de dicetopiperazina")

    if non_natural_positions:
        aib_positions = sorted(pos for pos, mod in non_natural_positions.items() if mod == "Aib")
        if any(b - a == 1 for a, b in zip(aib_positions, aib_positions[1:], strict=False)):
            score += 14.0
            flags.append("Residuos [Aib] adyacentes: requiere doble acoplamiento activado (HATU/HOAt)")

    # 8. Contenido hidrofóbico global extremo (> 65%)
    hydro_frac = sum(1 for aa in seq if aa in HYDROPHOBIC_SPPS_SET) / n
    if hydro_frac > 0.65:
        score += 15.0
        flags.append(f"Fracción hidrofóbica global extrema ({hydro_frac:.0%}): purificación RP-HPLC difícil")

    return round(min(100.0, score), 1), flags


def detect_conformational_warnings(
    canonical_sequence: str,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> List[str]:
    """
    Detecta características estructurales que invalidan o modulan la hipótesis de
    hélice alfa rígida ideal de 100°/residuo.
    """
    seq = canonical_sequence.strip().upper()
    n = len(seq)
    if n == 0:
        return []

    warnings: List[str] = []
    # Prolina interna (fuera de los 2 residuos N/C-terminales) introduce un codo ~25-30°
    internal_p = [i + 1 for i, aa in enumerate(seq) if aa == "P" and 3 <= (i + 1) <= (n - 2)]
    if internal_p:
        warnings.append(
            f"Prolina interna en pos {internal_p}: induce quiebre/codo helicoidal (la rueda rígida de 100° es aproximada)"
        )

    # Bisagras de Glicina
    if "GG" in seq:
        warnings.append("Doble Glicina (GG): bisagra flexible que puede segmentar la hélice alfa")
    elif seq.count("G") / n >= 0.22:
        warnings.append(f"Alta proporción de Gly ({seq.count('G')}/{n}): mayor flexibilidad entrópica en solución")

    # D-aminoácidos aislados en hélice L-alfa
    nnaas = non_natural_positions or {}
    d_positions = sorted(pos for pos, mod in nnaas.items() if mod.startswith("d") and len(mod) == 2)
    if d_positions:
        if len(d_positions) == n:
            warnings.append("Péptido todo-D: forma hélice alfa levógira especular (anfipaticidad preservada, resistente a proteasas)")
        elif len(d_positions) <= max(3, n // 3):
            warnings.append(
                f"Diastereómero con D-aa en pos {d_positions}: disrumpe localmente la hélice L-α (suele reducir hemólisis y proteólisis)"
            )
        else:
            warnings.append(
                f"Mezcla heterogénea L/D ({len(d_positions)}/{n} D-aa): conformación no canónica (validar en 3D)"
            )

    if n < 10:
        warnings.append(f"Péptido muy corto ({n} aa < 10 aa): hélice alfa estable improbable en solución acuosa")
    elif n > 27:
        warnings.append(f"Péptido largo ({n} aa > 27 aa): posible desajuste hidrofóbico transmembrana o agregación")

    return warnings


def compute_developability(
    canonical_sequence: str,
    net_charge_ph7_4: float = 0.0,
    hydrophobic_ratio: float = 0.0,
    n_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> DevelopabilityReport:
    """
    Ejecuta la evaluación completa de desarrollabilidad preclínica (proteólisis,
    AGGRESCAN, solubilidad intrínseca, dificultad SPPS y alertas conformacionales).
    """
    seq = canonical_sequence.strip().upper()
    if not seq:
        return DevelopabilityReport(
            developability_score=0.0,
            developability_pass=False,
            summary_flags=["Secuencia vacía o solo-SMILES sin esqueleto peptídico canónico"],
        )

    prot = analyze_proteolytic_cleavage(seq, non_natural_positions=non_natural_positions)
    agg_mean, agg_max, agg_hotspots = analyze_aggregation_aggrescan(seq)
    sol_score = analyze_intrinsic_solubility(seq, net_charge_ph7_4, hydrophobic_ratio)
    spps_score, spps_flags = analyze_spps_difficulty(
        seq, n_term_mod=n_term_mod, non_natural_positions=non_natural_positions
    )
    conf_warnings = detect_conformational_warnings(seq, non_natural_positions=non_natural_positions)

    # Sub-puntajes normalizados en [0, 1] (1 = excelente)
    # 1. Estabilidad frente a proteólisis (penaliza densidad excesiva de sitios tripsina/quimotripsina)
    trypsin_dens = 10.0 * int(prot["trypsin_sites"]) / max(len(seq), 1)
    total_dens = float(prot["proteolysis_density_per_10aa"])
    s_prot = max(0.0, min(1.0, 1.0 - max(0.0, (total_dens - 2.0) / 10.0) - max(0.0, (trypsin_dens - 3.5) / 8.0)))

    # 2. Baja propensión a agregación (a4v máximo <= 0.45 ideal; > 1.10 severo)
    s_agg = max(0.0, min(1.0, 1.0 - max(0.0, (agg_max - 0.35) / 1.15)))

    # 3. Solubilidad intrínseca
    s_sol = sol_score

    # 4. Facilidad de síntesis SPPS
    s_spps = max(0.0, min(1.0, 1.0 - spps_score / 100.0))

    dev_score = round(0.30 * s_prot + 0.25 * s_agg + 0.25 * s_sol + 0.20 * s_spps, 3)

    summary_flags: List[str] = []
    if trypsin_dens > 4.5:
        summary_flags.append(
            f"Alta vulnerabilidad a tripsina ({prot['trypsin_sites']} sitios sin proteger; considerar [Orn]/[dK]/[dR])"
        )
    if agg_max > 0.85:
        summary_flags.append(f"Hotspot agregante severo (AGGRESCAN max a4v={agg_max:.2f})")
    if sol_score < 0.35:
        summary_flags.append(f"Baja solubilidad acuosa predicha ({sol_score:.2f} < 0.35)")
    if spps_score >= 45.0:
        summary_flags.append(f"Alta dificultad de síntesis SPPS ({spps_score:.0f}/100)")

    dev_pass = (agg_max <= 1.05) and (sol_score >= 0.30) and (spps_score < 60.0) and (trypsin_dens <= 6.0)

    return DevelopabilityReport(
        trypsin_sites=int(prot["trypsin_sites"]),
        chymotrypsin_sites=int(prot["chymotrypsin_sites"]),
        elastase_sites=int(prot["elastase_sites"]),
        pepsin_sites=int(prot["pepsin_sites"]),
        total_unprotected_cleavage_sites=int(prot["total_unprotected"]),
        protected_cleavage_sites=int(prot["protected_sites"]),
        proteolysis_density_per_10aa=float(prot["proteolysis_density_per_10aa"]),
        proteolysis_protection_pct=float(prot["proteolysis_protection_pct"]),
        cleavage_positions=dict(prot["cleavage_positions"]),  # type: ignore[arg-type]
        aggregation_score=agg_mean,
        max_aggregation_window=agg_max,
        aggregation_hotspots=agg_hotspots,
        solubility_score=sol_score,
        spps_difficulty_score=spps_score,
        spps_flags=spps_flags,
        conformational_warnings=conf_warnings,
        developability_score=dev_score,
        developability_pass=dev_pass,
        summary_flags=summary_flags,
    )
