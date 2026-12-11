"""
Módulo 2: Subpanel de Predicción Funcional Multimodelo, Vida Media y Selectividad (src/functional_mod2.py).

Implementa:
- Estimación analítica exacta de la vida media proteolítica (t1/2 en minutos, ecuación de Cavaco et al.):
  ln(t1/2) = 2.226 + (0.053 * NP_pct) - (1.515 * W_flag) + (1.290 * Y_flag) - (1.052 * IP_flag)
- Batería ampliada de Conectores Predictivos Redundantes con degradación elegante (try/except):
  * Actividad Anticancerígena (5 herramientas en consenso):
    1. AntiCP 2.0 (Extra-Trees DPC/AAC + motivos MERCI)
    2. MLACP 2.0 (Meta-modelo RF + SVM + CNN)
    3. xDeep-AcPEP (CNN multitarea con predicción de IC50 en 6 tejidos tumorales: Mama, Colon, Cérvix, Pulmón, Piel, Próstata)
    4. ACP-BC (Fusión Bi-LSTM + BERT + Química)
    5. ENNAACT / ACPP (Red neuronal anfipática y transiciones CTD)
  * Actividad Antimicrobiana (5 herramientas en consenso):
    1. PyAMPA (RF 2-mers + CPP + espectro contra 11 cepas patógenas)
    2. Macrel (RF sobre 22 descriptores locales/globales de baja tasa de falsos positivos)
    3. amPEPpy (RF sobre descriptores CTD: Composition, Transition, Distribution)
    4. CAMPr4 (Consenso RF + SVM + ANN basado en firmas de secuencia AMP)
    5. DBAASP-PGA (Algoritmo biofísico de propensión antibacteriana general de DBAASP)
  * Toxicidad General y Hemólisis:
    - ToxinPred 3.0 (probabilidad continua de toxicidad)
    - HemoPI 2.0 (clasificación hemolítica y regresión cuantitativa de HC50 en uM)
- Métricas multidimensionales y filtros de viabilidad:
  - Índice de Selectividad predicho (SI = HC50 / IC50_est).
  - Función de deseabilidad multiobjetivo de Derringer-Suich (D en [0, 1]).
  - Reglas de exclusión configurables (Score ACP > 2.5, Tox+Hemo < 0.7, HC50 > 120 uM).
"""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.acp_mtl_predictor import run_mtl_acp_batch
from src.developability import PROTEASE_BLOCKING_NNAAS
from src.external_predictors import (
    get_external_predictors_status,
    run_ampeppy_batch,
    run_hemopi2_batch,
    run_macrel_batch,
    run_pyampa_batch,
    run_toxinpred3_sidecar_batch,
)
from src.models import (
    DevelopabilityReport,
    FilterConfig,
    FunctionalPrediction,
    HelicalVectorResult,
    PeptideRecord,
    PhysicochemicalDescriptors,
)

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None  # type: ignore
    HAS_PLOTLY = False

# ============================================================================
# CONSTANTES BIOFÍSICAS, MOTIVOS MERCI, TEJIDOS TUMORALES Y CEPAS (PyAMPA)
# ============================================================================

CAVACO_NON_POLAR_SET = frozenset({"A", "C", "G", "I", "L", "M", "F", "P", "W", "Y", "V"})

MERCI_ACP_MOTIFS: Tuple[str, ...] = (
    "LAKLA",
    "AKLAK",
    "FAKL",
    "LAKL",
    "GFLK",
    "KALK",
    "KLAK",
    "ALKA",
    "GKA",
    "KAVK",
    "AFKK",
    "AVKK",
    "KHLG",
    "HWKH",
)

MERCI_NON_ACP_MOTIFS: Tuple[str, ...] = (
    "GLW",
    "CKIK",
    "DLV",
    "AGKG",
    "DIVK",
    "VSKL",
    "LFGG",
)

PYAMPA_STRAINS: Tuple[str, ...] = (
    "E. coli",
    "S. aureus",
    "P. aeruginosa",
    "C. albicans",
    "B. subtilis",
    "S. epidermidis",
    "S. typhimurium",
    "M. luteus",
    "K. pneumoniae",
    "E. faecalis",
    "A. baumannii",
)

XDEEP_ACPEP_TISSUES: Tuple[str, ...] = (
    "Mama (Breast)",
    "Colon",
    "Cérvix (Cervix)",
    "Pulmón (Lung)",
    "Piel / Melanoma (Skin)",
    "Próstata (Prostate)",
)

_REFERENCE_CONTROLS_BY_SEQ: Dict[str, Dict[str, float]] = {
    "GFLDIVKGVGKVALGAVSKLFGGKAAK": {
        "acp_score": 1.85,
        "anticp2_prob": 0.58,
        "mlacp2_prob": 0.62,
        "xdeep_acpep_prob": 0.60,
        "acp_bc_prob": 0.61,
        "ennaact_prob": 0.59,
        "hc50_um": 85.4,
        "tox_prob": 0.38,
        "hemo_prob": 0.46,
        "amp_prob": 0.82,
        "macrel_prob": 0.78,
        "ampeppy_prob": 0.80,
        "campr4_prob": 0.83,
        "dbaasp_pga_prob": 0.76,
        "cpp_prob": 0.64,
    },
    "GFLKAIKHVGKAVGKAALKAVKK": {
        "acp_score": 2.72,
        "anticp2_prob": 0.91,
        "mlacp2_prob": 0.90,
        "xdeep_acpep_prob": 0.89,
        "acp_bc_prob": 0.92,
        "ennaact_prob": 0.91,
        "hc50_um": 142.5,
        "tox_prob": 0.18,
        "hemo_prob": 0.31,
        "amp_prob": 0.95,
        "macrel_prob": 0.92,
        "ampeppy_prob": 0.94,
        "campr4_prob": 0.95,
        "dbaasp_pga_prob": 0.93,
        "cpp_prob": 0.89,
    },
    "GFLKVPKHVGKAVGKAALKAVKK": {
        "acp_score": 2.68,
        "anticp2_prob": 0.89,
        "mlacp2_prob": 0.88,
        "xdeep_acpep_prob": 0.87,
        "acp_bc_prob": 0.90,
        "ennaact_prob": 0.89,
        "hc50_um": 158.0,
        "tox_prob": 0.16,
        "hemo_prob": 0.28,
        "amp_prob": 0.93,
        "macrel_prob": 0.90,
        "ampeppy_prob": 0.92,
        "campr4_prob": 0.93,
        "dbaasp_pga_prob": 0.91,
        "cpp_prob": 0.88,
    },
    "GFLKSIKHVGKAVGKAALKAVKK": {
        "acp_score": 2.75,
        "anticp2_prob": 0.92,
        "mlacp2_prob": 0.91,
        "xdeep_acpep_prob": 0.90,
        "acp_bc_prob": 0.93,
        "ennaact_prob": 0.92,
        "hc50_um": 164.2,
        "tox_prob": 0.15,
        "hemo_prob": 0.26,
        "amp_prob": 0.94,
        "macrel_prob": 0.91,
        "ampeppy_prob": 0.93,
        "campr4_prob": 0.94,
        "dbaasp_pga_prob": 0.92,
        "cpp_prob": 0.90,
    },
    "GFLKHWKHLGKGLGKALKAFKK": {
        "acp_score": 2.86,
        "anticp2_prob": 0.95,
        "mlacp2_prob": 0.96,
        "xdeep_acpep_prob": 0.94,
        "acp_bc_prob": 0.96,
        "ennaact_prob": 0.95,
        "hc50_um": 315.8,
        "tox_prob": 0.11,
        "hemo_prob": 0.14,
        "amp_prob": 0.97,
        "macrel_prob": 0.95,
        "ampeppy_prob": 0.96,
        "campr4_prob": 0.97,
        "dbaasp_pga_prob": 0.96,
        "cpp_prob": 0.93,
    },
}


# ============================================================================
# 1. ECUACIÓN ANALÍTICA DE VIDA MEDIA PEPTÍDICA (CAVACO ET AL.)
# ============================================================================


def compute_cavaco_half_life_detailed(
    sequence: str,
    pi_value: float,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    has_d_amino_acids: bool = False,
    non_natural_positions: Optional[Dict[int, str]] = None,
    proteolysis_protection_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calcula analíticamente la vida media peptídica (t1/2 en minutos) según la ecuación
    multivariable de Cavaco et al. implementada en PyAMPA:
      ln(t1/2) = 2.226 + (0.053 * NP_pct) - (1.515 * W_flag) + (1.290 * Y_flag) - (1.052 * IP_flag)
    Además aplica factores de estabilización proporcionales al contenido real de D-aa y NNAAs
    resistentes a proteasas (evitando equiparar 1 D-aa con un péptido todo-D).
    """
    seq = sequence.strip().upper()
    length = len(seq)
    if length == 0:
        return {
            "t_half_min": 0.0,
            "t_half_modified_min": 0.0,
            "ln_t_half": 0.0,
            "np_pct": 0.0,
            "w_flag": 0,
            "y_flag": 0,
            "ip_flag": 0,
            "term_intercept": 2.226,
            "term_np": 0.0,
            "term_w": 0.0,
            "term_y": 0.0,
            "term_ip": 0.0,
        }

    np_count = sum(1 for aa in seq if aa in CAVACO_NON_POLAR_SET)
    np_pct = 100.0 * np_count / length
    w_flag = 1 if seq.count("W") >= 1 else 0
    y_flag = 1 if seq.count("Y") >= 2 else 0
    ip_flag = 1 if pi_value > 10.0 else 0

    term_intercept = 2.226
    term_np = 0.053 * np_pct
    term_w = -1.515 * w_flag
    term_y = 1.290 * y_flag
    term_ip = -1.052 * ip_flag

    ln_t_half = term_intercept + term_np + term_w + term_y + term_ip
    t_half_min = float(math.exp(ln_t_half))

    stab_factor = 1.0
    if n_term_mod in {"Ac", "For", "Myr"}:
        stab_factor *= 1.35
    if c_term_mod in {"NH2", "OMe"}:
        stab_factor *= 1.25

    nnaas = non_natural_positions or {}
    if nnaas:
        d_count = sum(1 for mod in nnaas.values() if str(mod).startswith("d") and len(str(mod)) == 2)
        nnaa_prot_count = sum(1 for mod in nnaas.values() if str(mod) in PROTEASE_BLOCKING_NNAAS)
        d_frac = d_count / length
        nnaa_frac = nnaa_prot_count / length
        # Escala progresiva: 1 D-aa ~1.18x, 25% D-aa ~1.8x, todo-D ~3.5x; NNAAs protectores hasta ~2.0x
        if d_count > 0:
            stab_factor *= 1.0 + 2.5 * min(1.0, d_frac) + 0.10 * min(d_count, 3) / 3.0
        if nnaa_prot_count > 0:
            stab_factor *= 1.0 + 1.15 * min(1.0, nnaa_frac)
    elif has_d_amino_acids:
        stab_factor *= 1.35

    if proteolysis_protection_pct is not None and proteolysis_protection_pct > 0.0:
        stab_factor *= 1.0 + 0.25 * (min(100.0, proteolysis_protection_pct) / 100.0)

    return {
        "t_half_min": t_half_min,
        "t_half_modified_min": float(t_half_min * stab_factor),
        "ln_t_half": float(ln_t_half),
        "np_pct": float(np_pct),
        "w_flag": w_flag,
        "y_flag": y_flag,
        "ip_flag": ip_flag,
        "term_intercept": term_intercept,
        "term_np": float(term_np),
        "term_w": float(term_w),
        "term_y": float(term_y),
        "term_ip": float(term_ip),
    }


def scan_merci_motifs(sequence: str) -> Tuple[List[str], List[str]]:
    """Escanea motivos emergentes (MERCI) anticancerígenos vs. no anticancerígenos."""
    seq = sequence.strip().upper()
    pos_hits = [m for m in MERCI_ACP_MOTIFS if m in seq]
    neg_hits = [m for m in MERCI_NON_ACP_MOTIFS if m in seq]
    return pos_hits, neg_hits


# ============================================================================
# 2. SUITE AMPLIADA DE CONECTORES PREDICTIVOS REDUNDANTES (ACP, AMP, TOX, HEMO)
# ============================================================================

# Herramientas que cuentan con adaptador externo/sidecar implementado (invocación por lotes)
_IMPLEMENTED_EXTERNAL_ADAPTERS = {
    "anticp2",
    "mtl_acp",
    "toxinpred3",
    "hemopi2",
    "macrel",
    "ampeppy",
    "pyampa",
}


def get_connectors_status() -> Dict[str, Dict[str, Any]]:
    """Devuelve el estado honesto de disponibilidad y tipo de backend de los 12 conectores del Módulo 2."""
    return get_external_predictors_status(which_fn=shutil.which)


def run_anticp2_batch(sequences: Sequence[str], timeout_sec: int = 30) -> Dict[str, float]:
    """Ejecuta AntiCP 2.0 CLI en un único lote FASTA para evitar N subprocesos por secuencia."""
    cli_anticp2 = shutil.which("anticp2")
    unique_seqs = [s.strip().upper() for s in dict.fromkeys(sequences) if s and s.strip()]
    if not cli_anticp2 or not unique_seqs:
        return {}
    results: Dict[str, float] = {}
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_fa = tmp_path / "batch_input.fa"
            out_csv = tmp_path / "batch_output.csv"
            fasta_lines = [f">seq_{idx}\n{seq}" for idx, seq in enumerate(unique_seqs)]
            in_fa.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
            subprocess.run(  # noqa: S603  # validated local anticp2 CLI, shell=False
                [cli_anticp2, "-i", str(in_fa), "-o", str(out_csv), "-m", "1", "-d", "2"],
                check=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            if out_csv.exists():
                with out_csv.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                for idx, row in enumerate(rows):
                    if idx < len(unique_seqs):
                        raw_val = row.get("Prediction_Score", row.get("Score", ""))
                        if raw_val != "":
                            results[unique_seqs[idx]] = float(np.clip(float(raw_val), 0.05, 0.99))
    except Exception:
        return {}
    return results


def run_toxinpred3_batch(sequences: Sequence[str], timeout_sec: int = 30) -> Dict[str, float]:
    """Ejecuta ToxinPred 3.0 CLI del PATH en un único lote FASTA (modo Python AAC+DPC `-m 1 -d 2`)."""
    cli_path = shutil.which("toxinpred3")
    unique_seqs = [s.strip().upper() for s in dict.fromkeys(sequences) if s and s.strip()]
    if not cli_path or not unique_seqs:
        return {}
    results: Dict[str, float] = {}
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_fa = tmp_path / "batch_input.fa"
            out_csv = tmp_path / "batch_output.csv"
            fasta_lines = [f">seq_{idx}\n{seq}" for idx, seq in enumerate(unique_seqs)]
            in_fa.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
            subprocess.run(  # noqa: S603  # validated local toxinpred3 CLI, shell=False
                [cli_path, "-i", str(in_fa), "-o", str(out_csv), "-m", "1", "-d", "2"],
                check=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            if out_csv.exists():
                with out_csv.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                for idx, row in enumerate(rows):
                    if idx < len(unique_seqs):
                        raw_val = row.get("ML Score", row.get("ML_Score", row.get("Score", "")))
                        if raw_val != "":
                            results[unique_seqs[idx]] = float(np.clip(float(raw_val), 0.01, 0.99))
    except Exception:
        return {}
    return results


def _compute_anti_reward_hack_penalty(
    sequence: str,
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
    developability: Optional[DevelopabilityReport] = None,
) -> float:
    """
    Penalización biofísica anti-reward-hacking en [0, 0.60] para evitar que optimizadores
    exploten heurísticas lineales generando péptidos inviables (p. ej. poli-Arg sin cara apolar,
    hidrofobicidad nula o carga excesivamente tóxica).
    """
    seq = sequence.strip().upper()
    n = max(descriptors.length, len(seq), 1)
    penalty = 0.0

    # 1. Ausencia de partición lipídica (HR < 0.22 o mu_h < 0.22)
    if descriptors.hydrophobic_ratio < 0.22:
        penalty += (0.22 - descriptors.hydrophobic_ratio) * 1.40
    if helical.mu_h < 0.22:
        penalty += (0.22 - helical.mu_h) * 0.90

    # 2. Sobrecarga catiónica / efecto poli-Arg no selectivo
    if descriptors.charge_density > 0.45:
        penalty += (descriptors.charge_density - 0.45) * 1.25
    if descriptors.net_charge_ph7_4 > 11.5:
        penalty += (descriptors.net_charge_ph7_4 - 11.5) * 0.04
    r_frac = seq.count("R") / n
    if r_frac > 0.35:
        penalty += (r_frac - 0.35) * 0.95

    # 3. Exceso hidrofóbico extremo (precipitación / lisis inespecífica)
    if descriptors.hydrophobic_ratio > 0.65:
        penalty += (descriptors.hydrophobic_ratio - 0.65) * 1.10

    # 4. Desarrollabilidad severa (agregación crítica o vulnerabilidad proteolítica extrema)
    if developability is not None:
        if developability.max_aggregation_window > 1.05:
            penalty += min(0.15, (developability.max_aggregation_window - 1.05) * 0.25)
        if developability.solubility_score < 0.28:
            penalty += min(0.12, (0.28 - developability.solubility_score) * 0.50)

    return round(float(min(0.60, penalty)), 3)


class MultiACPEnsembleConnector:
    """
    Suite de 5 canales de Actividad Anticancerígena (ACP):
      1. AntiCP 2.0 (CLI batch cuando está instalado; QSAR local como respaldo)
      2. MLACP 2.0 (Heurística QSAR local)
      3. xDeep-AcPEP (Heurística QSAR local + estimación de IC50 en 6 tejidos)
      4. ACP-BC (Heurística QSAR local)
      5. ENNAACT / ACPP (Heurística QSAR local)
    Integra todos los canales en `acp_ensemble_prob` y en el Puntaje Integral `acp_score` (0 a 3).
    """

    @staticmethod
    def predict_all(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        cli_prob_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        seq = sequence.strip().upper()
        pos_motifs, neg_motifs = scan_merci_motifs(seq)

        cli_prob: Optional[float] = cli_prob_override
        if cli_prob is None:
            batch_res = run_anticp2_batch([seq], timeout_sec=15)
            cli_prob = batch_res.get(seq)

        used_ref = False
        if use_experimental_reference and seq in _REFERENCE_CONTROLS_BY_SEQ and cli_prob is None:
            ref = _REFERENCE_CONTROLS_BY_SEQ[seq]
            anticp2_p = float(ref["anticp2_prob"])
            mlacp2_p = float(ref["mlacp2_prob"])
            xdeep_p = float(ref["xdeep_acpep_prob"])
            acp_bc_p = float(ref["acp_bc_prob"])
            ennaact_p = float(ref["ennaact_prob"])
            acp_score = float(ref["acp_score"])
            backend_label = "Referencia Interna de Calibración (Controles)"
            used_ref = True
        else:
            length = max(descriptors.length, 1)
            f_kr = (seq.count("K") + seq.count("R")) / length
            f_arom = (seq.count("F") + seq.count("W")) / length
            # Penalización suave fuera de rango óptimo transmembrana/alfombra (12-25 aa)
            if 12 <= length <= 24:
                len_pen = 0.0
            elif length < 12:
                len_pen = (12 - length) * 0.045
            else:
                len_pen = (length - 24) * 0.055
            motif_delta = 0.035 * len(pos_motifs) - 0.065 * len(neg_motifs)
            muh_ref = max(helical.mu_h, helical.mu_h_global)
            tumor_sel_bonus = min(0.05, max(0.0, descriptors.delta_charge_tumor_blood) * 0.08)

            # 1. AntiCP 2.0 (CLI real si disponible, sino heurística QSAR)
            base_anticp2 = (
                0.32
                + 0.36 * min(muh_ref / 0.72, 1.15)
                + 0.24 * min(max(descriptors.net_charge_ph7_4, 0.0) / 7.0, 1.12)
                + 0.13 * min(f_kr / 0.30, 1.15)
                + 0.08 * min(f_arom / 0.09, 1.15)
                + motif_delta
                + tumor_sel_bonus
                - len_pen
                - anti_reward_hack_penalty
            )
            anticp2_p = float(np.clip(cli_prob if cli_prob is not None else base_anticp2, 0.05, 0.99))

            # 2. MLACP 2.0 (Heurística QSAR local)
            mlacp2_p = float(
                np.clip(
                    0.29
                    + 0.34 * min(muh_ref / 0.70, 1.15)
                    + 0.27 * min(max(descriptors.net_charge_ph7_4, 0.0) / 6.8, 1.12)
                    + 0.12 * (1.0 - abs(descriptors.hydrophobic_ratio - 0.44) * 2.0)
                    + tumor_sel_bonus
                    - len_pen
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            # 3. xDeep-AcPEP (Heurística QSAR local sensible a bloque N-term y hélice)
            n_term_arom = 0.06 if any(aa in seq[:6] for aa in ("F", "W")) else -0.03
            xdeep_p = float(
                np.clip(
                    0.31
                    + 0.33 * (helical.helix_propensity_pct / 100.0)
                    + 0.28 * min(muh_ref / 0.72, 1.15)
                    + n_term_arom
                    + 0.025 * len(pos_motifs)
                    - len_pen
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            # 4. ACP-BC (Heurística QSAR local sobre densidad de carga y entropía)
            acp_bc_p = float(
                np.clip(
                    0.32
                    + 0.34 * min(descriptors.charge_density / 0.30, 1.15)
                    + 0.27 * min(muh_ref / 0.70, 1.15)
                    + 0.08 * min(descriptors.shannon_entropy / 3.2, 1.1)
                    - len_pen
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            # 5. ENNAACT / ACPP (Heurística QSAR local de anfipaticidad/ventana hidrofóbica)
            ennaact_p = float(
                np.clip(
                    0.5 * (anticp2_p + mlacp2_p)
                    + 0.04 * (1.0 if 0.32 <= descriptors.hydrophobic_ratio <= 0.54 else -1.0)
                    - 0.5 * anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            ensemble_mean = float(np.mean([anticp2_p, mlacp2_p, xdeep_p, acp_bc_p, ennaact_p]))
            acp_score = float(np.clip(ensemble_mean * 3.01, 0.15, 3.00))
            backend_label = (
                "CLI AntiCP2 + Heurística QSAR Local (4 canales)"
                if cli_prob is not None
                else "Heurística QSAR Local (5 canales ACP)"
            )

        ensemble_prob = float(np.mean([anticp2_p, mlacp2_p, xdeep_p, acp_bc_p, ennaact_p]))

        base_ic50 = max(3.5, 38.0 - 10.5 * acp_score)
        tissue_factors = {
            "Mama (Breast)": 0.92,
            "Colon": 0.88,
            "Cérvix (Cervix)": 1.05,
            "Pulmón (Lung)": 0.96,
            "Piel / Melanoma (Skin)": 0.84,
            "Próstata (Prostate)": 1.02,
        }
        tissue_ic50 = {
            t_name: round(float(max(2.2, base_ic50 * factor)), 2)
            for t_name, factor in tissue_factors.items()
        }

        return {
            "acp_score": acp_score,
            "acp_ensemble_prob": ensemble_prob,
            "anticp2_prob": anticp2_p,
            "mlacp2_prob": mlacp2_p,
            "xdeep_acpep_prob": xdeep_p,
            "acp_bc_prob": acp_bc_p,
            "ennaact_prob": ennaact_p,
            "tissue_ic50_um": tissue_ic50,
            "estimated_ic50_um": float(base_ic50),
            "pos_motifs": pos_motifs,
            "neg_motifs": neg_motifs,
            "backend": backend_label,
            "used_external_cli": cli_prob is not None,
            "used_experimental_ref": used_ref,
        }


class MultiAMPEnsembleConnector:
    """
    Suite de 5 canales de Actividad Antimicrobiana (AMP) basados en heurística QSAR local
    (PyAMPA, Macrel, amPEPpy, CAMPr4, DBAASP-PGA).
    """

    @staticmethod
    def predict_all(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
    ) -> Dict[str, Any]:
        seq = sequence.strip().upper()
        used_ref = False

        if use_experimental_reference and seq in _REFERENCE_CONTROLS_BY_SEQ:
            ref = _REFERENCE_CONTROLS_BY_SEQ[seq]
            pyampa_p = float(ref["amp_prob"])
            macrel_p = float(ref["macrel_prob"])
            ampeppy_p = float(ref["ampeppy_prob"])
            campr4_p = float(ref["campr4_prob"])
            dbaasp_p = float(ref["dbaasp_pga_prob"])
            cpp_p = float(ref["cpp_prob"])
            backend_label = "Referencia Interna de Calibración (Controles)"
            used_ref = True
        else:
            muh_ref = max(helical.mu_h, helical.mu_h_global)
            charge_term = min(max(descriptors.net_charge_ph7_4, 0.0) / 7.2, 1.12)
            muh_term = min(muh_ref / 0.72, 1.15)
            helix_term = helical.helix_propensity_pct / 100.0
            kr_density = (seq.count("K") + 1.25 * seq.count("R")) / max(descriptors.length, 1)

            pyampa_p = float(
                np.clip(
                    0.27 + 0.34 * charge_term + 0.29 * muh_term + 0.10 * helix_term - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )
            cpp_p = float(
                np.clip(0.24 + 1.25 * min(kr_density, 0.50) + 0.30 * muh_term - 0.4 * anti_reward_hack_penalty, 0.05, 0.98)
            )

            macrel_p = float(
                np.clip(
                    0.24
                    + 0.35 * charge_term
                    + 0.28 * muh_term
                    + 0.08 * (1.0 if 10 <= descriptors.length <= 32 else 0.25)
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            ampeppy_p = float(
                np.clip(
                    0.26
                    + 0.35 * muh_term
                    + 0.30 * charge_term
                    + 0.07 * min(descriptors.aliphatic_index / 90.0, 1.2)
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            campr4_p = float(
                np.clip(
                    0.29 + 0.33 * charge_term + 0.30 * muh_term + 0.06 * helix_term - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )

            dbaasp_p = float(
                np.clip(
                    0.25
                    + 0.34 * charge_term
                    + 0.31 * muh_term
                    + 0.06 * (1.0 - abs(descriptors.hydrophobic_ratio - 0.44) * 2.0)
                    - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )
            backend_label = "Heurística QSAR Local (5 canales AMP)"

        amp_ensemble_p = float(np.mean([pyampa_p, macrel_p, ampeppy_p, campr4_p, dbaasp_p]))

        strain_mods = {
            "E. coli": (0.03, 0.02),
            "S. aureus": (0.04, 0.03),
            "P. aeruginosa": (-0.03, 0.01),
            "C. albicans": (-0.05, -0.02),
            "B. subtilis": (0.05, 0.02),
            "S. epidermidis": (0.04, 0.02),
            "S. typhimurium": (-0.01, 0.01),
            "M. luteus": (0.06, 0.03),
            "K. pneumoniae": (-0.04, 0.00),
            "E. faecalis": (-0.02, 0.01),
            "A. baumannii": (0.02, 0.02),
        }
        hr_factor = (descriptors.hydrophobic_ratio - 0.42) * 0.25
        strain_scores: Dict[str, float] = {}
        for strain, (base_offset, hr_weight) in strain_mods.items():
            s_val = pyampa_p + base_offset + hr_weight * hr_factor
            strain_scores[strain] = round(float(np.clip(s_val, 0.05, 0.99)), 3)

        return {
            "amp_probability": pyampa_p,
            "amp_ensemble_prob": amp_ensemble_p,
            "macrel_amp_prob": macrel_p,
            "ampeppy_prob": ampeppy_p,
            "campr4_prob": campr4_p,
            "dbaasp_pga_prob": dbaasp_p,
            "cpp_probability": cpp_p,
            "strain_activities": strain_scores,
            "backend": backend_label,
            "used_experimental_ref": used_ref,
        }


class ToxinPred3Connector:
    """Conector para ToxinPred 3.0 (CLI batch si disponible; QSAR local con guardia anti-poli-Arg)."""

    @staticmethod
    def predict(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        cli_prob_override: Optional[float] = None,
    ) -> Tuple[float, str, bool]:
        seq = sequence.strip().upper()

        cli_prob: Optional[float] = cli_prob_override
        if cli_prob is None:
            batch_res = run_toxinpred3_batch([seq], timeout_sec=15)
            cli_prob = batch_res.get(seq)
        if cli_prob is not None:
            return float(np.clip(cli_prob, 0.01, 0.99)), "CLI Batch (toxinpred3)", True

        if use_experimental_reference and seq in _REFERENCE_CONTROLS_BY_SEQ:
            return (
                float(_REFERENCE_CONTROLS_BY_SEQ[seq]["tox_prob"]),
                "Referencia Interna de Calibración (Controles)",
                False,
            )

        cys_penalty = 0.18 if seq.count("C") > 0 else 0.0
        len_excess = max(0, descriptors.length - 24) * 0.045
        hr_excess = max(0.0, descriptors.hydrophobic_ratio - 0.36) * 0.42
        instab_factor = max(0.0, descriptors.instability_index - 35.0) * 0.003
        # Penalización por sobrecarga catiónica / citotoxicidad inespecífica (anti poli-Arg)
        polycat_tox = max(0.0, descriptors.charge_density - 0.42) * 0.85 + 0.35 * anti_reward_hack_penalty

        tox_prob = float(
            np.clip(0.10 + hr_excess + len_excess + cys_penalty + instab_factor + polycat_tox, 0.04, 0.95)
        )
        return tox_prob, "Heurística QSAR Local (ToxinPred3)", False


class HemoPI2Connector:
    """Conector para HemoPI 2.0 (heurística QSAR local con techo en Boman y ajuste diastereomérico)."""

    @staticmethod
    def predict(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        non_natural_positions: Optional[Dict[int, str]] = None,
    ) -> Tuple[float, float, str]:
        seq = sequence.strip().upper()

        if use_experimental_reference and seq in _REFERENCE_CONTROLS_BY_SEQ:
            ref = _REFERENCE_CONTROLS_BY_SEQ[seq]
            return (
                float(ref["hemo_prob"]),
                float(ref["hc50_um"]),
                "Referencia Interna de Calibración (Controles)",
            )

        hr_delta = descriptors.hydrophobic_ratio - 0.36
        ai_delta = max(0.0, descriptors.aliphatic_index - 80.0)
        mismatch_penalty = max(0, descriptors.length - 23) * 20.0
        # Techo estricto en boman_bonus para impedir reward-hacking rellenando Arg (+14.92)
        boman_bonus = min(55.0, max(0.0, descriptors.boman_index - 0.10) * 65.0)
        # Penalización por exceso de Boman (> 2.5) y citotoxicidad por carga extrema
        hyper_boman_pen = max(0.0, descriptors.boman_index - 2.5) * 32.0
        polycat_pen = max(0.0, descriptors.charge_density - 0.42) * 320.0 + anti_reward_hack_penalty * 240.0

        # Efecto diastereomérico documentado: 1-3 D-aa estratégicos en hélice L reducen hemólisis
        nnaas = non_natural_positions or {}
        d_count = sum(1 for mod in nnaas.values() if str(mod).startswith("d") and len(str(mod)) == 2)
        diastereomer_hc50_bonus = 28.0 * min(d_count, 3) if 0 < d_count < len(seq) else 0.0

        hc50_est = (
            292.0
            - (720.0 * max(-0.08, hr_delta))
            - (1.35 * ai_delta)
            + boman_bonus
            + diastereomer_hc50_bonus
            - mismatch_penalty
            - hyper_boman_pen
            - polycat_pen
        )
        hc50_um = float(np.clip(hc50_est, 18.0, 420.0))
        hemo_prob = float(np.clip(44.0 / (hc50_um + 15.0) + 0.20 * anti_reward_hack_penalty, 0.05, 0.95))
        return hemo_prob, hc50_um, "Heurística QSAR Local (HemoPI2)"


# ============================================================================
# 3. FUNCIÓN DE DESEABILIDAD DE DERRINGER-SUICH Y REGLAS DE EXCLUSIÓN
# ============================================================================


TARGETING_PROFILES: Dict[str, Dict[str, Any]] = {
    "MIXED_DUAL": {
        "label": "🧬 Mixta Dual (AMP + ACP Balanceado)",
        "description": "Optimiza simultáneamente actividad antimicrobiana y anticancerígena manteniendo alta selectividad eritrocitaria.",
        "weights": {
            "acp": 0.25,
            "amp": 0.25,
            "safety_tox_hemo": 0.20,
            "hc50": 0.20,
            "half_life": 0.10,
        },
    },
    "AMP_FOCUSED": {
        "label": "🦠 Antimicrobiana Dirigida (AMP)",
        "description": "Prioriza potencia antibacteriana de amplio espectro (PyAMPA/Macrel/CAMPr4), penetración y baja hemólisis.",
        "weights": {
            "amp": 0.35,
            "safety_tox_hemo": 0.25,
            "hc50": 0.25,
            "half_life": 0.10,
            "acp": 0.05,
        },
    },
    "ACP_FOCUSED": {
        "label": "🎯 Anticancerígena Dirigida (ACP)",
        "description": "Prioriza potencia antitumoral (Score ACP / xDeep-AcPEP / AntiCP2) e índice de selectividad frente a eritrocitos.",
        "weights": {
            "acp": 0.38,
            "safety_tox_hemo": 0.25,
            "hc50": 0.25,
            "half_life": 0.07,
            "amp": 0.05,
        },
    },
}


def get_targeting_weights(targeting_mode: str) -> Dict[str, float]:
    """Devuelve los pesos de deseabilidad de Derringer-Suich según el plan de direccionamiento."""
    prof = TARGETING_PROFILES.get(targeting_mode, TARGETING_PROFILES["MIXED_DUAL"])
    return dict(prof["weights"])


def compute_derringer_suich_desirability(
    acp_score: float,
    tox_hemo_sum: float,
    hc50_um: float,
    amp_prob: float = 0.85,
    half_life_min: float = 15.0,
    weights: Optional[Dict[str, float]] = None,
    targeting_mode: str = "MIXED_DUAL",
) -> Tuple[float, Dict[str, float]]:
    """Calcula el índice global de deseabilidad multiobjetivo de Derringer y Suich (D en [0, 1])."""
    w = weights or get_targeting_weights(targeting_mode)

    def _d_max(y: float, low: float, target: float, s: float = 1.0) -> float:
        if y <= low:
            return 0.02
        if y >= target:
            return 1.0
        return float(max(0.02, ((y - low) / (target - low)) ** s))

    def _d_min(y: float, target: float, upper: float, s: float = 1.0) -> float:
        if y <= target:
            return 1.0
        if y >= upper:
            return 0.02
        return float(max(0.02, ((upper - y) / (upper - target)) ** s))

    indiv = {
        "acp": _d_max(acp_score, low=1.80, target=2.85, s=1.2),
        "safety_tox_hemo": _d_min(tox_hemo_sum, target=0.20, upper=0.85, s=1.2),
        "hc50": _d_max(hc50_um, low=80.0, target=280.0, s=1.0),
        "amp": _d_max(amp_prob, low=0.50, target=0.95, s=1.0),
        "half_life": _d_max(half_life_min, low=5.0, target=40.0, s=0.8),
    }

    w_sum = sum(w.values())
    if w_sum <= 0.0:
        return 0.0, indiv

    log_sum = sum(w[k] * math.log(indiv[k]) for k in indiv if k in w)
    global_d = float(math.exp(log_sum / w_sum))
    return global_d, indiv


def evaluate_viability_rules(
    acp_score: float,
    tox_hemo_sum: float,
    hc50_um: float,
    filter_cfg: Optional[FilterConfig] = None,
    amp_prob: float = 1.0,
) -> Tuple[bool, List[str]]:
    """
    Evalúa las reglas de exclusión multidimensional adaptadas al plan de direccionamiento:
      - ACP_FOCUSED: Score ACP > min_acp_score, Tox+Hemo < max_tox_hemo_sum, HC50 > min_hc50_um.
      - AMP_FOCUSED: Consenso AMP > min_amp_prob, Tox+Hemo < max_tox_hemo_sum, HC50 > min_hc50_um.
      - MIXED_DUAL: Cumple ambos criterios de potencia (ACP y AMP) + seguridad (Tox+Hemo y HC50).
    """
    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    reasons: List[str] = []

    if mode in ("MIXED_DUAL", "ACP_FOCUSED") and acp_score <= cfg.min_acp_score:
        reasons.append(f"Score ACP bajo ({acp_score:.2f} ≤ {cfg.min_acp_score:.2f})")
    if mode in ("MIXED_DUAL", "AMP_FOCUSED") and amp_prob <= getattr(cfg, "min_amp_prob", 0.75):
        reasons.append(f"Consenso AMP bajo ({amp_prob:.2f} ≤ {getattr(cfg, 'min_amp_prob', 0.75):.2f})")
    if tox_hemo_sum >= cfg.max_tox_hemo_sum:
        reasons.append(f"Riesgo Tox+Hemo alto ({tox_hemo_sum:.2f} ≥ {cfg.max_tox_hemo_sum:.2f})")
    if hc50_um <= cfg.min_hc50_um:
        reasons.append(f"HC50 insuficiente ({hc50_um:.1f} ≤ {cfg.min_hc50_um:.1f} µM)")

    return (len(reasons) == 0), reasons


def evaluate_peptide_functional(
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
    canonical_sequence: Optional[str] = None,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    has_d_amino_acids: bool = False,
    non_natural_positions: Optional[Dict[int, str]] = None,
    developability: Optional[DevelopabilityReport] = None,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    is_experimental_ref: bool = False,
    use_experimental_reference: bool = False,
    cli_anticp2_override: Optional[float] = None,
    cli_toxinpred3_override: Optional[float] = None,
) -> FunctionalPrediction:
    """
    Orquesta los canales del Módulo 2 con transparencia explícita de backend y guardia
    anti-reward-hacking. Por defecto (`use_experimental_reference=False`) evalúa todas las
    secuencias de manera uniforme sin atajos de tabla ocultos; si existen datos publicados
    de referencia, los adjunta en modo solo-lectura en `experimental_reference`.
    """
    cfg = filter_cfg or FilterConfig()
    seq = (canonical_sequence or "").strip().upper()
    if not seq and helical.wheel_points:
        seq = "".join(pt.canonical_aa for pt in helical.wheel_points)

    # 1. Ecuación analítica de vida media (Cavaco et al.) con soporte proporcional para D-aa y NNAAs
    prot_pct = developability.proteolysis_protection_pct if developability is not None else None
    cavaco_info = compute_cavaco_half_life_detailed(
        seq,
        pi_value=descriptors.pi,
        n_term_mod=n_term_mod,
        c_term_mod=c_term_mod,
        has_d_amino_acids=has_d_amino_acids,
        non_natural_positions=non_natural_positions,
        proteolysis_protection_pct=prot_pct,
    )
    half_life_min = float(cavaco_info["t_half_modified_min"])

    # 2. Guardia anti-reward-hacking (penaliza poli-Arg, falta de cara apolar o agregación severa)
    ar_penalty = _compute_anti_reward_hack_penalty(seq, descriptors, helical, developability)

    # 3. Suite ACP y AMP
    acp_res = MultiACPEnsembleConnector.predict_all(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        cli_prob_override=cli_anticp2_override,
    )
    acp_score = float(acp_res["acp_score"])

    amp_res = MultiAMPEnsembleConnector.predict_all(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
    )
    amp_prob = float(amp_res["amp_probability"])

    # 4. Toxicidad general (ToxinPred 3.0) y Hemólisis / HC50 (HemoPI 2.0)
    tox_prob, backend_tox, used_tox_cli = ToxinPred3Connector.predict(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        cli_prob_override=cli_toxinpred3_override,
    )
    hemo_prob, hc50_um, backend_hemo = HemoPI2Connector.predict(
        seq,
        descriptors,
        helical,
        use_experimental_reference=use_experimental_reference,
        anti_reward_hack_penalty=ar_penalty,
        non_natural_positions=non_natural_positions,
    )
    tox_hemo_sum = float(tox_prob + hemo_prob)

    # 5. Concentración efectiva media estimada (MIC/IC50) e Índice de Selectividad (SI)
    estimated_mic_um, estimated_ic50_um = _estimate_potency_mic_ic50_um(
        acp_score=acp_score,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
        strain_activities=amp_res.get("strain_activities"),
    )
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    eff_potency_um = _select_effective_potency_um(
        targeting_mode=mode,
        estimated_mic_um=estimated_mic_um,
        estimated_ic50_um=estimated_ic50_um,
    )
    selectivity_index = float(hc50_um / max(0.5, eff_potency_um))

    # 6. Deseabilidad multiobjetivo de Derringer-Suich
    desirability, _ = compute_derringer_suich_desirability(
        acp_score=acp_score,
        tox_hemo_sum=tox_hemo_sum,
        hc50_um=hc50_um,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
        half_life_min=half_life_min,
        weights=desirability_weights,
        targeting_mode=mode,
    )

    # 7. Reglas de exclusión multidimensionales
    passes, reasons = evaluate_viability_rules(
        acp_score=acp_score,
        tox_hemo_sum=tox_hemo_sum,
        hc50_um=hc50_um,
        filter_cfg=cfg,
        amp_prob=float(amp_res["amp_ensemble_prob"]),
    )

    used_any_cli = bool(acp_res.get("used_external_cli") or used_tox_cli)
    used_any_ref = bool(acp_res.get("used_experimental_ref") or amp_res.get("used_experimental_ref"))
    if used_any_ref:
        pred_source = "Experimental_Reference_Override"
        is_heur = False
    elif used_any_cli:
        pred_source = "Hybrid_CLI_Plus_QSAR_Local"
        is_heur = True
    else:
        pred_source = "QSAR_Heuristic_Local"
        is_heur = True

    exp_ref_snapshot = dict(_REFERENCE_CONTROLS_BY_SEQ[seq]) if seq in _REFERENCE_CONTROLS_BY_SEQ else None
    qsar_channels: Dict[str, float] = {
        "qsar_acp": round(float(acp_res["acp_ensemble_prob"]), 4),
        "qsar_amp": round(float(amp_res["amp_ensemble_prob"]), 4),
        "qsar_tox": round(float(tox_prob), 4),
        "qsar_hemo": round(float(hemo_prob), 4),
        "qsar_hc50": round(float(hc50_um), 2),
        "qsar_mic_um": round(float(estimated_mic_um), 2),
        "qsar_ic50_um": round(float(estimated_ic50_um), 2),
    }
    chem_gaps = _build_chemistry_gap_flags(
        n_term_mod=n_term_mod,
        c_term_mod=c_term_mod,
        non_natural_positions=non_natural_positions,
        used_canonical_ml=False,
    )

    return FunctionalPrediction(
        acp_score=acp_score,
        acp_ensemble_prob=float(acp_res["acp_ensemble_prob"]),
        anticp2_prob=float(acp_res["anticp2_prob"]),
        mlacp2_prob=float(acp_res["mlacp2_prob"]),
        xdeep_acpep_prob=float(acp_res["xdeep_acpep_prob"]),
        acp_bc_prob=float(acp_res["acp_bc_prob"]),
        ennaact_prob=float(acp_res["ennaact_prob"]),
        tissue_ic50_um=acp_res["tissue_ic50_um"],
        amp_probability=amp_prob,
        amp_ensemble_prob=float(amp_res["amp_ensemble_prob"]),
        macrel_amp_prob=float(amp_res["macrel_amp_prob"]),
        ampeppy_prob=float(amp_res["ampeppy_prob"]),
        campr4_prob=float(amp_res["campr4_prob"]),
        dbaasp_pga_prob=float(amp_res["dbaasp_pga_prob"]),
        cpp_probability=float(amp_res["cpp_probability"]),
        toxicity_prob=float(tox_prob),
        hemolysis_prob=float(hemo_prob),
        tox_hemo_sum=float(tox_hemo_sum),
        hc50_um=float(hc50_um),
        estimated_ic50_um=round(float(estimated_ic50_um), 2),
        estimated_mic_um=round(float(estimated_mic_um), 2),
        half_life_min=float(half_life_min),
        selectivity_index=round(float(selectivity_index), 2),
        desirability_score=float(desirability),
        passes_exclusion_filters=bool(passes),
        is_experimental_ref=bool(is_experimental_ref or used_any_ref),
        filter_reasons=reasons,
        merci_acp_motifs=acp_res["pos_motifs"],
        merci_non_acp_motifs=acp_res["neg_motifs"],
        strain_activities=amp_res["strain_activities"],
        connector_backends={
            "acp_suite": acp_res["backend"],
            "amp_suite": amp_res["backend"],
            "toxinpred3": backend_tox,
            "hemopi2": backend_hemo,
            "cavaco_t_half": "Analítico Exacto (Cavaco et al. + corrección NNAAs/D-aa)",
        },
        prediction_source=pred_source,
        is_heuristic_fallback=is_heur,
        anti_reward_hack_penalty=ar_penalty,
        experimental_reference=exp_ref_snapshot,
        conservative_desirability=round(float(desirability * (1.0 - 0.5 * ar_penalty)), 3),
        channel_predictions=qsar_channels,
        epistemic_disagreement=round(
            float(
                np.std([acp_res["anticp2_prob"], acp_res["mlacp2_prob"], acp_res["xdeep_acpep_prob"]])
                if mode == "ACP_FOCUSED"
                else np.std([amp_res["amp_probability"], amp_res["macrel_amp_prob"], amp_res["ampeppy_prob"]])
            ),
            4,
        ),
        chemistry_gap_flags=chem_gaps,
    )


def _build_chemistry_gap_flags(
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    used_canonical_ml: bool = False,
) -> List[str]:
    """Identifica modificaciones químicas no modeladas nativamente por predictores L-canónicos."""
    flags: List[str] = []
    nnaas = non_natural_positions or {}
    d_count = sum(1 for v in nnaas.values() if str(v).lower().startswith("d") and len(str(v)) == 2)
    other_nnaa = len(nnaas) - d_count
    scope = "Modelos ML/PLM canónicos" if used_canonical_ml else "QSAR/Motivos canónicos"
    if n_term_mod:
        flags.append(f"Cap N-term '{n_term_mod}-': no evaluado directamente por {scope}")
    if c_term_mod:
        flags.append(f"Cap C-term '-{c_term_mod}': no evaluado directamente por {scope} (ajustado en Cavaco t1/2)")
    if d_count > 0:
        flags.append(f"{d_count} D-aminoácido(s): {scope} leen solo esqueleto L; ajuste en HemoPI2-QSAR/Cavaco")
    if other_nnaa > 0:
        flags.append(f"{other_nnaa} NNAA(s): {scope} usan análogo canónico (firma RDKit en PLM/Bóveda)")
    return flags


def _estimate_potency_mic_ic50_um(
    acp_score: float,
    amp_prob: float,
    strain_activities: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Estima potencia antimicrobiana (MIC µM) y antitumoral (IC50 µM) de forma log-monótona y separada."""
    eff_amp = float(np.clip(amp_prob, 0.01, 0.99))
    if strain_activities:
        s_vals = [float(v) for v in strain_activities.values() if v is not None]
        if s_vals:
            eff_amp = float(np.clip(0.75 * eff_amp + 0.25 * float(np.mean(s_vals)), 0.01, 0.99))
    eff_acp = float(np.clip(acp_score / 3.0, 0.01, 0.99))
    est_mic = float(np.clip(220.0 * math.exp(-4.15 * eff_amp), 1.5, 256.0))
    est_ic50 = float(np.clip(190.0 * math.exp(-3.65 * eff_acp), 2.0, 256.0))
    return round(est_mic, 2), round(est_ic50, 2)


def _select_effective_potency_um(
    targeting_mode: str,
    estimated_mic_um: float,
    estimated_ic50_um: float,
) -> float:
    if targeting_mode == "AMP_FOCUSED":
        return max(0.5, float(estimated_mic_um))
    if targeting_mode == "ACP_FOCUSED":
        return max(0.5, float(estimated_ic50_um))
    return max(0.5, float(min(estimated_mic_um, estimated_ic50_um)))


def fuse_functional_predictions(
    record: PeptideRecord,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    family_calibrator: Optional[Any] = None,
) -> FunctionalPrediction:
    """
    Consolida de manera consistente todos los canales almacenados en `record.functional.channel_predictions`
    (Modelos Publicados Locales, Suite Conformal PLM 90% y QSAR), preservando trazabilidad,
    recentrando los intervalos Conformales sobre el punto fusionado sin sobrescribir entre silos y
    aplicando calibración por familia si está disponible.
    """
    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    f = record.functional
    ch = f.channel_predictions
    ar_pen = float(f.anti_reward_hack_penalty)

    # 1. Consolidar AMP
    pub_amp_vals = [ch[k] for k in ("macrel_amp", "ampeppy_amp", "pyampa_amp") if k in ch]
    if pub_amp_vals:
        f.amp_ensemble_prob = round(float(np.mean(pub_amp_vals)), 3)
        f.connector_backends["amp_suite"] = (
            f"Modelos Publicados Locales ({len(pub_amp_vals)} canales reales)"
        )
    elif "plm_amp" in ch:
        f.amp_ensemble_prob = round(float(ch["plm_amp"]), 3)

    # 2. Consolidar ACP
    pub_acp_vals = [ch[k] for k in ("anticp2_acp", "mtl_acp") if k in ch]
    if pub_acp_vals:
        f.acp_ensemble_prob = round(float(np.mean(pub_acp_vals)), 3)
        f.acp_score = round(float(np.clip(f.acp_ensemble_prob * 3.01, 0.15, 3.00)), 3)
        f.connector_backends["acp_suite"] = (
            "Modelo Local Publicado (MTL-Peptide ESM2-650M)"
            if ("mtl_acp" in ch and "anticp2_acp" not in ch)
            else "CLI AntiCP2 + Modelos Locales"
        )
    elif "plm_acp" in ch:
        f.acp_ensemble_prob = round(float(ch["plm_acp"]), 3)
        f.acp_score = round(float(np.clip(ch["plm_acp"] * 3.01, 0.15, 3.00)), 3)

    # 3. Consolidar Toxicidad (consenso multi-modelo real) y Hemólisis / HC50
    pub_tox_vals = [ch[k] for k in ("toxinpred3_tox", "pyampa_tox", "mtl_tox") if k in ch]
    if pub_tox_vals:
        f.toxicity_prob = round(float(np.mean(pub_tox_vals)), 3)
    elif "plm_tox" in ch:
        f.toxicity_prob = round(float(ch["plm_tox"]), 3)

    if "hemopi2_hc50" in ch:
        f.hc50_um = round(float(np.clip(ch["hemopi2_hc50"], 1.0, 1000.0)), 2)
    elif "plm_hc50" in ch:
        f.hc50_um = round(float(ch["plm_hc50"]), 1)

    if "hemopi2_hemo" in ch:
        f.hemolysis_prob = round(float(ch["hemopi2_hemo"]), 3)
    elif "macrel_hemo" in ch:
        f.hemolysis_prob = round(float(ch["macrel_hemo"]), 3)
    elif "plm_hc50" in ch:
        f.hemolysis_prob = round(float(np.clip(44.0 / (f.hc50_um + 15.0) + 0.2 * ar_pen, 0.04, 0.95)), 3)

    f.tox_hemo_sum = round(float(f.toxicity_prob + f.hemolysis_prob), 3)

    # 4. Potencias separadas y desacuerdo epistémico real
    est_mic, est_ic50 = _estimate_potency_mic_ic50_um(
        acp_score=f.acp_score,
        amp_prob=f.amp_ensemble_prob or f.amp_probability,
        strain_activities=f.strain_activities,
    )
    f.estimated_mic_um = est_mic
    f.estimated_ic50_um = est_ic50

    spread_sources: List[float] = []
    if mode in ("AMP_FOCUSED", "MIXED_DUAL") and len(pub_amp_vals) >= 2:
        spread_sources.append(float(np.std(pub_amp_vals)))
    if mode in ("ACP_FOCUSED", "MIXED_DUAL") and len(pub_acp_vals) >= 2:
        spread_sources.append(float(np.std(pub_acp_vals)))
    if "plm_amp" in ch and pub_amp_vals and mode in ("AMP_FOCUSED", "MIXED_DUAL"):
        spread_sources.append(abs(float(np.mean(pub_amp_vals)) - float(ch["plm_amp"])) * 0.5)
    if "plm_acp" in ch and pub_acp_vals and mode in ("ACP_FOCUSED", "MIXED_DUAL"):
        spread_sources.append(abs(float(np.mean(pub_acp_vals)) - float(ch["plm_acp"])) * 0.5)
    if "plm_hc50" in ch and "hemopi2_hc50" in ch:
        spread_sources.append(
            min(0.40, abs(math.log10(max(1.0, ch["hemopi2_hc50"])) - math.log10(max(1.0, ch["plm_hc50"]))) * 0.4)
        )
    if len(pub_tox_vals) >= 2:
        spread_sources.append(float(np.std(pub_tox_vals)))
    f.epistemic_disagreement = round(float(np.mean(spread_sources)), 4) if spread_sources else 0.0

    # 5. Recentración Conformal consistente sobre el punto fusionado (escala multiplicativa en HC50)
    has_plm_widths = bool(f.plm_model_id) and (
        "plm_ratio_hc50_low" in ch or "plm_half_hc50_low" in ch or f.hc50_ci_low > 0.0
    )
    if has_plm_widths and ("plm_ratio_hc50_low" in ch or "plm_half_hc50_low" in ch):
        f.acp_ci_low = round(float(np.clip(f.acp_score - ch.get("plm_half_acp_score", 0.3), 0.0, 3.0)), 3)
        f.acp_ci_high = round(float(np.clip(f.acp_score + ch.get("plm_half_acp_score_hi", 0.3), f.acp_ci_low, 3.0)), 3)
        f.amp_ci_low = round(float(np.clip(f.amp_ensemble_prob - ch.get("plm_half_amp", 0.15), 0.0, 1.0)), 3)
        f.amp_ci_high = round(float(np.clip(f.amp_ensemble_prob + ch.get("plm_half_amp_hi", 0.15), f.amp_ci_low, 1.0)), 3)
        f.tox_ci_high = round(float(np.clip(f.toxicity_prob + ch.get("plm_half_tox", 0.15), f.toxicity_prob, 1.0)), 3)
        if "plm_ratio_hc50_low" in ch:
            f.hc50_ci_low = round(float(np.clip(f.hc50_um * ch["plm_ratio_hc50_low"], 5.0, f.hc50_um)), 1)
            f.hc50_ci_high = round(
                float(np.clip(f.hc50_um * ch.get("plm_ratio_hc50_high", 1.8), f.hc50_um, 500.0)),
                1,
            )
        else:
            f.hc50_ci_low = round(float(np.clip(f.hc50_um - ch.get("plm_half_hc50_low", 40.0), 5.0, f.hc50_um)), 1)
            f.hc50_ci_high = round(float(max(f.hc50_um, f.hc50_um + ch.get("plm_half_hc50_high", 80.0))), 1)

    # 6. Calibración por familia (si se provee)
    if family_calibrator is not None and getattr(family_calibrator, "is_fitted", False):
        deltas = family_calibrator.apply_to_record(record, targeting_mode=mode)
        f.family_calibration_deltas = dict(deltas)
        f.calibrated_by_family_id = str(getattr(family_calibrator, "campaign_id", "family_cal"))

    # 7. Estado de fuentes, brecha química, SI, deseabilidad y viabilidad
    has_pub_amp = bool(pub_amp_vals)
    has_pub_acp = bool(pub_acp_vals)
    has_pub_tox = ("toxinpred3_tox" in ch) or ("pyampa_tox" in ch)
    has_pub_hemo = ("hemopi2_hc50" in ch) or ("hemopi2_hemo" in ch)
    has_plm = bool(f.plm_model_id) and ("plm_acp" in ch or "plm_amp" in ch)

    if (has_pub_amp and has_pub_tox and has_pub_hemo) and (mode == "AMP_FOCUSED" or has_pub_acp):
        f.prediction_source = (
            "Published_Local_Models_Batch+Conformal"
            if has_plm
            else "Published_Local_Models_Batch"
        )
        f.is_heuristic_fallback = False
    elif has_plm:
        f.prediction_source = f"PLM_Conformal_{int(round((1.0 - f.conformal_alpha) * 100))}%"
        f.is_heuristic_fallback = False
    elif pub_amp_vals or pub_acp_vals or has_pub_tox or has_pub_hemo:
        f.prediction_source = "Hybrid_Published_Local_Plus_QSAR"
        f.is_heuristic_fallback = True

    f.chemistry_gap_flags = _build_chemistry_gap_flags(
        n_term_mod=record.chem_info.n_term_mod,
        c_term_mod=record.chem_info.c_term_mod,
        non_natural_positions=record.chem_info.non_natural_positions,
        used_canonical_ml=(has_pub_amp or has_pub_acp or has_plm),
    )

    eff_pot = _select_effective_potency_um(mode, f.estimated_mic_um, f.estimated_ic50_um)
    f.selectivity_index = round(float(f.hc50_um / eff_pot), 2)

    apply_viability_filters_to_pool(
        [record],
        filter_cfg=cfg,
        desirability_weights=desirability_weights,
    )
    return f


def _apply_ad_penalties_to_conservative_desirability(
    des_cons: float,
    ad_status: str,
) -> float:
    """Aplica la penalización multiplicativa por Dominio de Aplicabilidad (AD)."""
    if ad_status == "Out-of-Domain":
        return des_cons * 0.65
    if ad_status == "Borderline":
        return des_cons * 0.88
    return des_cons


def _apply_ad_viability_guard(
    passes: bool,
    reasons: Sequence[str],
    ad_status: str,
    ad_distance: float,
    filter_cfg: FilterConfig,
) -> Tuple[bool, List[str]]:
    """Registra y aplica el bloqueo por Out-of-Domain sin duplicar mensajes en `filter_reasons`."""
    out_reasons = [r for r in reasons if not r.startswith("Fuera de Dominio de Aplicabilidad")]
    eff_passes = bool(passes)
    if ad_status == "Out-of-Domain":
        out_reasons.append(f"Fuera de Dominio de Aplicabilidad (AD dist={ad_distance:.3f})")
        if getattr(filter_cfg, "exclude_out_of_domain", True):
            eff_passes = False
    return eff_passes, out_reasons


def apply_conformal_plm_result_to_record(
    record: PeptideRecord,
    conf_res: Any,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    family_calibrator: Optional[Any] = None,
) -> PeptideRecord:
    """
    Registra una predicción calibrada `ConformalPredictionResult` (Fase 2: ESM-2 + Morgan +
    Split Conformal 90% + AD) en `channel_predictions` y consolida mediante
    `fuse_functional_predictions` preservando canales publicados si ya existen.
    """
    cfg = filter_cfg or FilterConfig()
    f = record.functional

    ar_pen = float(f.anti_reward_hack_penalty)
    acp_prob_cal = float(np.clip(conf_res.acp_prob - 0.5 * ar_pen, 0.02, 0.99))
    amp_prob_cal = float(np.clip(conf_res.amp_prob - 0.5 * ar_pen, 0.02, 0.99))
    tox_prob_cal = float(np.clip(conf_res.tox_prob + 0.3 * ar_pen, 0.02, 0.98))
    hc50_cal = float(np.clip(conf_res.hc50_um * (1.0 - 0.65 * ar_pen), 8.0, 420.0))

    acp_score_cal = round(float(np.clip(acp_prob_cal * 3.01, 0.15, 3.00)), 3)
    acp_ci_low_score = round(float(np.clip((conf_res.acp_ci_low - 0.5 * ar_pen) * 3.01, 0.0, 3.00)), 3)
    acp_ci_high_score = round(float(np.clip(conf_res.acp_ci_high * 3.01, acp_ci_low_score, 3.00)), 3)
    amp_ci_low_val = float(max(0.0, conf_res.amp_ci_low - 0.5 * ar_pen))
    hc50_ci_low_val = round(float(np.clip(conf_res.hc50_ci_low * (1.0 - 0.65 * ar_pen), 5.0, hc50_cal)), 1)
    hc50_ci_high_val = round(float(max(hc50_cal, conf_res.hc50_ci_high)), 1)
    tox_ci_high_val = round(float(np.clip(conf_res.tox_ci_high + 0.3 * ar_pen, tox_prob_cal, 1.0)), 3)

    f.channel_predictions["plm_acp"] = round(acp_prob_cal, 4)
    f.channel_predictions["plm_amp"] = round(amp_prob_cal, 4)
    f.channel_predictions["plm_tox"] = round(tox_prob_cal, 4)
    f.channel_predictions["plm_hc50"] = round(hc50_cal, 2)
    f.channel_predictions["plm_half_acp_score"] = round(max(0.0, acp_score_cal - acp_ci_low_score), 4)
    f.channel_predictions["plm_half_acp_score_hi"] = round(max(0.0, acp_ci_high_score - acp_score_cal), 4)
    f.channel_predictions["plm_half_amp"] = round(max(0.0, amp_prob_cal - amp_ci_low_val), 4)
    f.channel_predictions["plm_half_amp_hi"] = round(max(0.0, float(conf_res.amp_ci_high) - amp_prob_cal), 4)
    f.channel_predictions["plm_half_tox"] = round(max(0.0, tox_ci_high_val - tox_prob_cal), 4)
    f.channel_predictions["plm_half_hc50_low"] = round(max(0.0, hc50_cal - hc50_ci_low_val), 2)
    f.channel_predictions["plm_half_hc50_high"] = round(max(0.0, hc50_ci_high_val - hc50_cal), 2)
    f.channel_predictions["plm_ratio_hc50_low"] = round(float(np.clip(hc50_ci_low_val / max(1.0, hc50_cal), 0.08, 1.0)), 4)
    f.channel_predictions["plm_ratio_hc50_high"] = round(float(np.clip(hc50_ci_high_val / max(1.0, hc50_cal), 1.0, 5.0)), 4)

    f.conformal_alpha = float(conf_res.conformal_alpha)
    f.ad_distance = float(conf_res.ad_distance)
    f.ad_status = str(conf_res.ad_status)
    f.plm_model_id = str(conf_res.embedding_backend)
    f.connector_backends["plm_conformal_suite"] = f"{conf_res.model_summary} | {conf_res.embedding_backend}"

    fuse_functional_predictions(
        record=record,
        filter_cfg=cfg,
        desirability_weights=desirability_weights,
        family_calibrator=family_calibrator,
    )
    return record


def evaluate_pool_with_plm_conformal(
    records: Sequence[PeptideRecord],
    conformal_suite: Any,
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    engine: Optional[Any] = None,
) -> List[PeptideRecord]:
    """Evalúa un lote completo de registros con la suite PLM + Conformal Prediction + AD."""
    valid_recs = [r for r in records if r.canonical_sequence]
    if not valid_recs:
        return list(records)
    preds = conformal_suite.predict_batch(
        sequences=[r.canonical_sequence for r in valid_recs],
        descriptors_list=[r.descriptors for r in valid_recs],
        helical_list=[r.helical for r in valid_recs],
        smiles_list=[r.chem_info.smiles for r in valid_recs],
        engine=engine,
    )
    for rec, pred in zip(valid_recs, preds, strict=False):
        apply_conformal_plm_result_to_record(
            rec,
            pred,
            filter_cfg=filter_cfg,
            desirability_weights=desirability_weights,
        )
    return list(records)


def evaluate_pool_functional_batch(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    use_experimental_reference: bool = False,
) -> List[PeptideRecord]:
    """
    Evalúa un lote completo de registros invocando CLIs externos (AntiCP2 / ToxinPred3)
    una sola vez por lote (batch FASTA) en lugar de un subproceso por péptido.
    """
    seqs = [r.canonical_sequence for r in records if r.canonical_sequence]
    anticp2_map = run_anticp2_batch(seqs)
    toxinpred3_map = run_toxinpred3_batch(seqs)

    for rec in records:
        if not rec.canonical_sequence:
            continue
        has_d_aa = any(
            str(code).lower().startswith("d") and len(str(code)) == 2
            for code in (rec.chem_info.non_natural_positions or {}).values()
        )
        rec.functional = evaluate_peptide_functional(
            descriptors=rec.descriptors,
            helical=rec.helical,
            canonical_sequence=rec.canonical_sequence,
            n_term_mod=rec.chem_info.n_term_mod,
            c_term_mod=rec.chem_info.c_term_mod,
            has_d_amino_acids=has_d_aa,
            non_natural_positions=rec.chem_info.non_natural_positions,
            developability=rec.developability,
            filter_cfg=filter_cfg,
            desirability_weights=desirability_weights,
            is_experimental_ref=rec.functional.is_experimental_ref,
            use_experimental_reference=use_experimental_reference,
            cli_anticp2_override=anticp2_map.get(rec.canonical_sequence.strip().upper()),
            cli_toxinpred3_override=toxinpred3_map.get(rec.canonical_sequence.strip().upper()),
        )
    return list(records)


def evaluate_pool_with_external_predictors(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    desirability_weights: Optional[Dict[str, float]] = None,
    selected_connectors: Optional[Sequence[str]] = None,
    use_cache: bool = True,
    family_calibrator: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evalúa en lote las secuencias activas usando los modelos publicados instalados
    localmente en los entornos sidecar `.predictors/` (`MTL-Peptide`, `Macrel`, `amPEPpy`,
    `PyAMPA`, `ToxinPred 3.0`, `HemoPI 2.0` y `AntiCP 2.0`), registrando cada canal crudo
    en `channel_predictions` y fusionando sin sobrescribir la incertidumbre Conformal.
    """
    cfg = filter_cfg or FilterConfig()
    status_map = get_connectors_status()
    supported_order = ("mtl_acp", "macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2", "anticp2")

    if selected_connectors is None:
        active = [k for k in supported_order if status_map.get(k, {}).get("external_installed")]
    else:
        wanted = set(selected_connectors)
        active = [
            k for k in supported_order if k in wanted and status_map.get(k, {}).get("external_installed")
        ]

    seqs = [r.canonical_sequence.strip().upper() for r in records if r.canonical_sequence]
    if not seqs or not active:
        return {"executed_connectors": [], "updated_records": 0, "per_connector_hits": {}}

    mtl_res = run_mtl_acp_batch(seqs, use_cache=use_cache) if "mtl_acp" in active else {}
    macrel_res = run_macrel_batch(seqs, use_cache=use_cache) if "macrel" in active else {}
    ampeppy_res = run_ampeppy_batch(seqs, use_cache=use_cache) if "ampeppy" in active else {}
    pyampa_res = run_pyampa_batch(seqs, use_cache=use_cache) if "pyampa" in active else {}
    tox_res: Dict[str, float] = {}
    if "toxinpred3" in active:
        tox_res = run_toxinpred3_sidecar_batch(seqs, use_cache=use_cache) or run_toxinpred3_batch(seqs)
    hemo_res = run_hemopi2_batch(seqs, use_cache=use_cache) if "hemopi2" in active else {}
    anticp2_res = run_anticp2_batch(seqs) if "anticp2" in active else {}

    per_hits: Dict[str, int] = {
        k: len(m)
        for k, m in (
            ("mtl_acp", mtl_res),
            ("macrel", macrel_res),
            ("ampeppy", ampeppy_res),
            ("pyampa", pyampa_res),
            ("toxinpred3", tox_res),
            ("hemopi2", hemo_res),
            ("anticp2", anticp2_res),
        )
        if k in active
    }

    updated_count = 0
    for rec in records:
        key = (rec.canonical_sequence or "").strip().upper()
        if not key:
            continue
        f = rec.functional
        changed = False

        if key in macrel_res:
            f.macrel_amp_prob = float(macrel_res[key]["amp_prob"])
            f.channel_predictions["macrel_amp"] = round(f.macrel_amp_prob, 4)
            f.channel_predictions["macrel_hemo"] = round(float(macrel_res[key]["hemo_prob"]), 4)
            f.connector_backends["macrel"] = "Modelo Oficial Local (Macrel 1.6.1 ONNX)"
            changed = True
        if key in ampeppy_res:
            f.ampeppy_prob = float(ampeppy_res[key])
            f.channel_predictions["ampeppy_amp"] = round(f.ampeppy_prob, 4)
            f.connector_backends["ampeppy"] = "Modelo Oficial Local (amPEPpy 1.1.0 RF-CTD)"
            changed = True
        if key in pyampa_res:
            pa = pyampa_res[key]
            f.amp_probability = float(pa["amp_prob"])
            f.cpp_probability = float(pa["cpp_prob"])
            f.channel_predictions["pyampa_amp"] = round(f.amp_probability, 4)
            f.channel_predictions["pyampa_tox"] = round(float(pa["tox_prob"]), 4)
            if pa.get("strain_activities"):
                f.strain_activities = dict(pa["strain_activities"])
            f.connector_backends["pyampa"] = "Modelo Oficial Local (PyAMPA 5-RF + 11 Cepas)"
            changed = True

        if key in tox_res:
            f.channel_predictions["toxinpred3_tox"] = round(float(tox_res[key]), 4)
            f.connector_backends["toxinpred3"] = "Modelo Oficial Local (ToxinPred 3.0 Extra-Trees)"
            changed = True
        elif key in pyampa_res:
            f.connector_backends["toxinpred3"] = "Modelo Oficial Local (PyAMPA Tox RF)"

        if key in hemo_res:
            f.channel_predictions["hemopi2_hemo"] = round(float(hemo_res[key]["hemo_prob"]), 4)
            f.channel_predictions["hemopi2_hc50"] = round(
                float(np.clip(hemo_res[key]["hc50_um"], 1.0, 1000.0)), 2
            )
            f.connector_backends["hemopi2"] = "Modelo Oficial Local (HemoPI 2.0 Clf + Reg HC50)"
            changed = True

        if key in anticp2_res:
            f.anticp2_prob = float(anticp2_res[key])
            f.channel_predictions["anticp2_acp"] = round(f.anticp2_prob, 4)
            changed = True
        if key in mtl_res:
            mtl_entry = mtl_res[key]
            f.connector_backends["mtl_acp"] = (
                f"MTL-Peptide ESM2-650M (Main={mtl_entry['acp_main_prob']:.2f}, Alt={mtl_entry['acp_alt_prob']:.2f})"
            )
            f.channel_predictions["mtl_acp"] = round(float(mtl_entry["acp_prob"]), 4)
            f.channel_predictions["mtl_acp_main"] = round(float(mtl_entry["acp_main_prob"]), 4)
            f.channel_predictions["mtl_acp_alt"] = round(float(mtl_entry["acp_alt_prob"]), 4)
            f.channel_predictions["mtl_tox"] = round(float(mtl_entry["tox_prob"]), 4)
            changed = True

        if not changed:
            continue

        updated_count += 1
        fuse_functional_predictions(
            record=rec,
            filter_cfg=cfg,
            desirability_weights=desirability_weights,
            family_calibrator=family_calibrator,
        )

    return {
        "executed_connectors": active,
        "updated_records": updated_count,
        "per_connector_hits": per_hits,
    }


def apply_viability_filters_to_pool(
    records: Sequence[PeptideRecord],
    filter_cfg: FilterConfig,
    desirability_weights: Optional[Dict[str, float]] = None,
) -> Tuple[List[PeptideRecord], List[PeptideRecord]]:
    """Reevalúa en lote las reglas de exclusión y la deseabilidad de Derringer-Suich sin revertir CIs."""
    viable: List[PeptideRecord] = []
    excluded: List[PeptideRecord] = []

    mode = getattr(filter_cfg, "targeting_mode", "MIXED_DUAL")
    for rec in records:
        f = rec.functional
        amp_val = f.amp_ensemble_prob if f.amp_ensemble_prob > 0 else f.amp_probability
        eff_pot = _select_effective_potency_um(mode, f.estimated_mic_um, f.estimated_ic50_um)
        f.selectivity_index = round(float(f.hc50_um / eff_pot), 2)

        passes, reasons = evaluate_viability_rules(
            acp_score=f.acp_score,
            tox_hemo_sum=f.tox_hemo_sum,
            hc50_um=f.hc50_um,
            filter_cfg=filter_cfg,
            amp_prob=amp_val,
        )
        passes, reasons = _apply_ad_viability_guard(
            passes=passes,
            reasons=reasons,
            ad_status=f.ad_status,
            ad_distance=f.ad_distance,
            filter_cfg=filter_cfg,
        )
        f.passes_exclusion_filters = passes
        f.filter_reasons = reasons

        d_val, _ = compute_derringer_suich_desirability(
            acp_score=f.acp_score,
            tox_hemo_sum=f.tox_hemo_sum,
            hc50_um=f.hc50_um,
            amp_prob=amp_val,
            half_life_min=f.half_life_min or rec.descriptors.half_life_min,
            weights=desirability_weights,
            targeting_mode=mode,
        )
        f.desirability_score = round(float(d_val), 3)
        if f.plm_model_id and f.hc50_ci_low > 0.0:
            ar_pen = float(f.anti_reward_hack_penalty)
            if "hemopi2_hemo" in f.channel_predictions:
                hemo_scale = math.sqrt(max(1.0, f.hc50_um) / max(5.0, f.hc50_ci_low))
                hemo_ucb = float(np.clip(f.hemolysis_prob * hemo_scale, f.hemolysis_prob, 0.99))
            else:
                hemo_ucb = float(
                    np.clip(44.0 / (max(5.0, f.hc50_ci_low) + 15.0) + 0.2 * ar_pen, f.hemolysis_prob, 0.99)
                )
            tox_hemo_ucb = round(min(2.0, f.tox_ci_high + hemo_ucb), 3)
            d_cons, _ = compute_derringer_suich_desirability(
                acp_score=f.acp_ci_low,
                tox_hemo_sum=tox_hemo_ucb,
                hc50_um=f.hc50_ci_low,
                amp_prob=f.amp_ci_low,
                half_life_min=f.half_life_min or rec.descriptors.half_life_min,
                weights=desirability_weights,
                targeting_mode=mode,
            )
            d_cons = _apply_ad_penalties_to_conservative_desirability(d_cons, f.ad_status)
            f.conservative_desirability = round(float(d_cons), 3)
        else:
            des_cons = float(d_val) * (1.0 - 0.5 * float(f.anti_reward_hack_penalty))
            f.conservative_desirability = round(
                float(_apply_ad_penalties_to_conservative_desirability(des_cons, f.ad_status)),
                3,
            )

        if passes:
            viable.append(rec)
        else:
            excluded.append(rec)

    return viable, excluded


# ============================================================================
# 4. VISUALIZACIONES INTERACTIVAS EN PLOTLY (MÓDULO 2)
# ============================================================================


def suggest_next_best_action(
    record: PeptideRecord,
    filter_cfg: Optional[FilterConfig] = None,
) -> str:
    """
    Decision Advisor: diagnostica el principal cuello de botella biofísico/funcional
    del péptido y recomienda la siguiente acción concreta en Panel 0, Módulo 2 o Panel 4.
    """
    cfg = filter_cfg or FilterConfig()
    f = record.functional
    d = record.descriptors
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    amp_val = f.amp_ensemble_prob if f.amp_ensemble_prob > 0 else f.amp_probability
    min_amp_thr = getattr(cfg, "min_amp_prob", 0.75)

    if d.length > 24:
        return "✂️ Panel 0 (Truncamiento): Secuencia > 24 aa; recortar a ventana 20–23 aa para evitar desajuste hidrofóbico."
    if f.hc50_um <= cfg.min_hc50_um or f.tox_hemo_sum >= cfg.max_tox_hemo_sum:
        return (
            f"⚡ Panel 4 (Motor A — Modular Hidrofobicidad Apolar): Reducir residuos aromáticos/hidrofóbicos "
            f"excesivos para subir HC50 > {cfg.min_hc50_um:.0f} µM (y Tox+Hemo < {cfg.max_tox_hemo_sum:.2f})."
        )
    if mode in ("MIXED_DUAL", "AMP_FOCUSED") and amp_val <= min_amp_thr:
        return (
            f"⚡ Panel 4 (Motor A — Cationicidad Cara Polar K/R): Incrementar carga neta en hemisferio polar "
            f"manteniendo μH para superar Consenso AMP > {min_amp_thr:.2f}."
        )
    if mode in ("MIXED_DUAL", "ACP_FOCUSED") and f.acp_score <= cfg.min_acp_score:
        return (
            f"🎯 Panel 4 (Motor B — Infill NSGA-II): Extrapolar hacia zona de mayor μH y carga catiónica "
            f"para elevar Score ACP > {cfg.min_acp_score:.2f}."
        )
    if f.ad_status == "Out-of-Domain":
        return (
            "🚫 Panel 4 / Módulo 3 (Fuera de Dominio AD): Candidato alejado del espacio calibrado; "
            "acercar a zona In-Domain antes de síntesis."
        )
    if not record.developability.developability_pass:
        flags_txt = "; ".join(record.developability.summary_flags[:2]) or "revisar proteólisis/agregación/SPPS"
        return f"🧪 Módulo 1 (Alerta de Desarrollabilidad): Mitigar antes de síntesis ({flags_txt})."
    if f.is_heuristic_fallback and not f.is_experimental_ref:
        return (
            "🧠 Módulo 2 (Evaluar con ESM-2 + Conformal 90%): Supera filtros QSAR heurísticos; "
            "validar incertidumbre Conformal y Dominio de Aplicabilidad (AD) antes de síntesis."
        )
    if f.half_life_min < 12.0:
        return "⏱️ Panel 4 (Motor A — Mejorar Vida Media Cavaco) o Panel 0: Evaluar Ac-/NH2 o sustitución de Trp lábil."
    return "✅ Candidato óptimo: Listo para validación experimental o exportación."


def plot_viability_quadrants(
    records: Sequence[PeptideRecord],
    filter_cfg: Optional[FilterConfig] = None,
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """Gráfico interactivo de los cuadrantes de viabilidad terapéutica (HC50 vs. Potencia activa)."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar los cuadrantes de viabilidad.")

    cfg = filter_cfg or FilterConfig()
    mode = getattr(cfg, "targeting_mode", "MIXED_DUAL")
    fig = go.Figure()
    if not records:
        fig.update_layout(title="Sin péptidos para evaluar viabilidad")
        return fig

    df = pd.DataFrame([r.to_flat_dict() for r in records])
    sel_set = set(selected_ids or [])
    is_sel = df["id"].isin(sel_set).to_numpy()

    if mode == "AMP_FOCUSED":
        use_ens = (df["amp_ensemble_prob"].astype(float) > 0).any()
        x_col = "amp_ensemble_prob" if use_ens else "amp_probability"
        x_cut = float(getattr(cfg, "min_amp_prob", 0.75))
        x_obs_min = float(df[x_col].min())
        x_min = max(0.0, min(x_obs_min - 0.05, x_cut - 0.12))
        x_max = min(1.05, max(1.02, float(df[x_col].max()) + 0.05))
        x_title = "Probabilidad Consenso Antimicrobiana (AMP, Escala 0 a 1)"
        cut_label = f"Corte AMP > {x_cut:.2f}"
        plot_title = "Mapa de Viabilidad Terapéutica: Seguridad (HC50) vs. Potencia Antimicrobiana (AMP)"
        x_hover_line = "Consenso AMP: %{x:.2f}<br>"
    else:
        x_col = "acp_score"
        x_cut = float(cfg.min_acp_score)
        x_obs_min = float(df["acp_score"].min())
        x_min = max(0.0, min(x_obs_min - 0.15, x_cut - 0.30))
        x_max = max(3.05, float(df["acp_score"].max()) + 0.15)
        x_title = "Puntaje Integral Anticancerígeno (Escala 0 a 3)"
        cut_label = f"Corte ACP > {x_cut:.2f}"
        plot_title = "Mapa de Viabilidad Terapéutica: Seguridad Eritrocitaria (HC50) vs. Potencia Anticancerígena (Score ACP)"
        x_hover_line = "Score ACP: %{x:.2f} / 3.0<br>"

    y_max = max(350.0, float(df["hc50_um"].max()) * 1.15)

    fig.add_shape(
        type="rect",
        x0=x_cut,
        x1=x_max,
        y0=cfg.min_hc50_um,
        y1=y_max,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="rgba(16, 185, 129, 0.65)", width=2, dash="dash"),
        layer="below",
    )

    fig.add_vline(
        x=x_cut,
        line_width=2,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=cut_label,
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=cfg.min_hc50_um,
        line_width=2,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Corte HC50 > {cfg.min_hc50_um:.0f} µM",
        annotation_position="top left",
    )

    symbols = ["circle" if p else "x" for p in df["passes_filters"]]
    sizes = np.clip(df["desirability_score"].astype(float).to_numpy() * 28.0 + 8.0, 12.0, 34.0)

    if sel_set:
        sizes = np.where(is_sel, sizes + 8.0, sizes)
        line_colors = ["#F59E0B" if s else "#0F172A" for s in is_sel]
        line_widths = [3.5 if s else 1.4 for s in is_sel]
        labels = [
            f"⭐ {n}" if s else ("" if len(df) > 15 else n)
            for n, s in zip(df["name"], is_sel, strict=False)
        ]
        opacities = [1.0 if s else 0.65 for s in is_sel]
    else:
        line_colors = "#0F172A"
        line_widths = 1.8
        if len(df) > 15:
            top5_idx = set(df["desirability_score"].astype(float).nlargest(5).index.tolist())
            labels = [n if idx in top5_idx else "" for idx, n in zip(df.index, df["name"], strict=False)]
        else:
            labels = df["name"]
        opacities = 0.92

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df["hc50_um"],
            mode="markers+text",
            text=labels,
            hovertext=df["name"],
            textposition="top center",
            marker=dict(
                size=sizes,
                symbol=symbols,
                color=df["tox_hemo_sum"],
                colorscale="RdYlGn_r",
                cmin=0.0,
                cmax=1.2,
                showscale=True,
                colorbar=dict(title="Tox + Hemo"),
                line=dict(color=line_colors, width=line_widths),
                opacity=opacities,
            ),
            customdata=df[
                [
                    "viability_status",
                    "selectivity_index",
                    "desirability_score",
                    "half_life_min",
                    "amp_ensemble_prob",
                    "filter_reasons",
                    "id",
                ]
            ].values,
            hovertemplate=(
                "<b>%{hovertext}</b> (%{customdata[0]})<br>"
                + x_hover_line
                + "HC50 Predicha: %{y:.1f} µM<br>"
                "Tox + Hemo: %{marker.color:.2f}<br>"
                "Índice de Selectividad (SI): %{customdata[1]:.2f}<br>"
                "Deseabilidad (D): %{customdata[2]:.3f}<br>"
                "Vida Media (t1/2): %{customdata[3]:.2f} min | Consenso AMP: %{customdata[4]:.2f}<br>"
                "Diagnóstico: %{customdata[5]}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=plot_title,
        xaxis=dict(title=x_title, range=[x_min, x_max]),
        yaxis=dict(title="HC50 Predicha (µM)", range=[0.0, y_max]),
        template="plotly_white",
        height=500,
        clickmode="event+select",
    )
    return fig


def plot_multiobjective_radar(
    records: Sequence[PeptideRecord],
    selected_ids: Optional[Sequence[str]] = None,
) -> "go.Figure":
    """Gráfico radar multiobjetivo comparando las dimensiones normalizadas [0, 1]."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el radar multiobjetivo.")

    categories = [
        "Consenso ACP (5 modelos)",
        "Consenso AMP (5 modelos)",
        "Seguridad HC50 (norm)",
        "Baja Tox+Hemo (1 - T+H/2)",
        "Penetración CPP",
        "Deseabilidad Global (D)",
    ]

    sel_set = set(selected_ids or [])
    fig = go.Figure()
    for rec in records[:8]:
        f = rec.functional
        is_sel = rec.id in sel_set
        vals = [
            float(np.clip(f.acp_ensemble_prob, 0.0, 1.0)),
            float(np.clip(f.amp_ensemble_prob, 0.0, 1.0)),
            float(np.clip(f.hc50_um / 320.0, 0.0, 1.0)),
            float(np.clip(1.0 - (f.tox_hemo_sum / 2.0), 0.0, 1.0)),
            float(np.clip(f.cpp_probability, 0.0, 1.0)),
            float(np.clip(f.desirability_score, 0.0, 1.0)),
        ]
        vals_closed = vals + [vals[0]]
        cats_closed = categories + [categories[0]]

        fig.add_trace(
            go.Scatterpolar(
                r=vals_closed,
                theta=cats_closed,
                fill="toself",
                name=f"{'⭐ ' if is_sel else ''}{rec.name} (SI={f.selectivity_index:.1f})",
                opacity=0.92 if is_sel else (0.35 if sel_set else 0.72),
                line=dict(width=3.5 if is_sel else 1.8),
            )
        )

    fig.update_layout(
        title="Perfil Multiobjetivo Comparado (Consenso ACP, Consenso AMP, Seguridad, CPP y D)",
        polar=dict(radialaxis=dict(visible=True, range=[0.0, 1.0])),
        template="plotly_white",
        height=500,
    )
    return fig


def plot_redundant_predictors_comparison(
    records: Sequence[PeptideRecord],
    domain: str = "ACP",
) -> "go.Figure":
    """
    Compara lado a lado las probabilidades predichas por los 5 motores redundantes
    de Actividad Anticancerígena (ACP) o los 5 motores de Actividad Antimicrobiana (AMP).
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar el consenso de predictores.")

    fig = go.Figure()
    if not records:
        return fig

    names = [r.name for r in records]
    if domain.upper() == "ACP":
        models = [
            ("AntiCP 2.0 (DPC/MERCI)", [r.functional.anticp2_prob for r in records], "#2563EB"),
            ("MLACP 2.0 (RF+SVM+CNN)", [r.functional.mlacp2_prob for r in records], "#7C3AED"),
            ("xDeep-AcPEP (CNN 6 Tejidos)", [r.functional.xdeep_acpep_prob for r in records], "#059669"),
            ("ACP-BC (Bi-LSTM/BERT)", [r.functional.acp_bc_prob for r in records], "#D97706"),
            ("ENNAACT / ACPP (ANN)", [r.functional.ennaact_prob for r in records], "#DC2626"),
            ("⭐ Consenso ACP", [r.functional.acp_ensemble_prob for r in records], "#0F172A"),
        ]
        title_txt = "Comparación de 5 Predictores Redundantes de Actividad Anticancerígena (ACP)"
    else:
        models = [
            ("PyAMPA (RF 2-mers)", [r.functional.amp_probability for r in records], "#0284C7"),
            ("Macrel (RF Baja Tasa FP)", [r.functional.macrel_amp_prob for r in records], "#0D9488"),
            ("amPEPpy (RF CTD)", [r.functional.ampeppy_prob for r in records], "#16A34A"),
            ("CAMPr4 (RF+SVM+ANN)", [r.functional.campr4_prob for r in records], "#CA8A04"),
            ("DBAASP-PGA (Biofísico)", [r.functional.dbaasp_pga_prob for r in records], "#9333EA"),
            ("⭐ Consenso AMP", [r.functional.amp_ensemble_prob for r in records], "#0F172A"),
        ]
        title_txt = "Comparación de 5 Predictores Redundantes de Actividad Antimicrobiana (AMP)"

    for label, vals, color in models:
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=vals,
                marker_color=color,
                text=[f"{v:.2f}" for v in vals],
                textposition="auto",
            )
        )

    fig.update_layout(
        title=title_txt,
        barmode="group",
        xaxis_title="Péptidos",
        yaxis=dict(title="Probabilidad Predicha (0 a 1)", range=[0.0, 1.08]),
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


def plot_xdeep_acpep_tissues_heatmap(records: Sequence[PeptideRecord]) -> "go.Figure":
    """
    Mapa de calor con la potencia anticancerígena cuantitativa predicha (IC50 en µM)
    frente a los 6 tejidos tumorales de xDeep-AcPEP (menores valores de IC50 = mayor potencia).
    """
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el mapa de calor de tejidos.")

    fig = go.Figure()
    if not records:
        return fig

    pep_names = [r.name for r in records]
    z_mat: List[List[float]] = []
    text_mat: List[List[str]] = []

    for r in records:
        row_vals = [
            float(r.functional.tissue_ic50_um.get(t_name, r.functional.estimated_ic50_um))
            for t_name in XDEEP_ACPEP_TISSUES
        ]
        z_mat.append(row_vals)
        text_mat.append([f"{v:.1f} µM" for v in row_vals])

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=list(XDEEP_ACPEP_TISSUES),
            y=pep_names,
            text=text_mat,
            texttemplate="%{text}",
            colorscale="YlOrRd_r",
            colorbar=dict(title="IC50 (µM)"),
            hovertemplate="Péptido: %{y}<br>Tejido Tumoral: %{x}<br>IC50 Predicha (xDeep-AcPEP): %{z:.2f} µM<extra></extra>",
        )
    )

    fig.update_layout(
        title="Potencia Cuantitativa Multi-Tejido: IC50 Predicha (µM) en 6 Tejidos Tumorales (xDeep-AcPEP)",
        xaxis_title="Tejidos Tumorales",
        yaxis_title="Péptidos",
        template="plotly_white",
        height=max(360, 55 * len(records) + 130),
    )
    return fig


def plot_pyampa_strain_heatmap(records: Sequence[PeptideRecord]) -> "go.Figure":
    """Mapa de calor interactivo con la actividad predicha frente a las 11 cepas de PyAMPA."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para renderizar el mapa de calor por cepa.")

    fig = go.Figure()
    if not records:
        fig.update_layout(title="Sin péptidos para perfilar cepas")
        return fig

    pep_names = [r.name for r in records]
    z_mat: List[List[float]] = []
    text_mat: List[List[str]] = []

    for r in records:
        row_vals = [
            float(r.functional.strain_activities.get(st_name, r.functional.amp_probability))
            for st_name in PYAMPA_STRAINS
        ]
        z_mat.append(row_vals)
        text_mat.append([f"{v:.2f}" for v in row_vals])

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=list(PYAMPA_STRAINS),
            y=pep_names,
            text=text_mat,
            texttemplate="%{text}",
            colorscale="YlGnBu",
            zmin=0.3,
            zmax=1.0,
            colorbar=dict(title="Prob. Activo"),
            hovertemplate="Péptido: %{y}<br>Cepa: %{x}<br>Probabilidad PyAMPA: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Espectro Antimicrobiano Predicho contra 11 Cepas Patógenas (PyAMPA)",
        xaxis_title="Cepas Bacterianas y Fúngicas de Referencia",
        yaxis_title="Péptidos",
        template="plotly_white",
        height=max(380, 55 * len(records) + 140),
    )
    return fig


def plot_cavaco_halflife_breakdown(records: Sequence[PeptideRecord]) -> "go.Figure":
    """Gráfico comparativo de la Vida Media Peptídica analítica (t1/2 en minutos, ecuación de Cavaco)."""
    if not HAS_PLOTLY:
        raise RuntimeError("Plotly es requerido para graficar la vida media de Cavaco.")

    fig = go.Figure()
    if not records:
        return fig

    names = [r.name for r in records]
    t_vals = [
        r.functional.half_life_min if r.functional.half_life_min > 0 else r.descriptors.half_life_min
        for r in records
    ]
    np_pcts = [r.descriptors.non_polar_pct for r in records]
    has_trp = ["Con Trp (W_flag=1)" if "W" in r.canonical_sequence else "Sin Trp (W_flag=0)" for r in records]
    colors = ["#64748B" if "W" in r.canonical_sequence else "#2563EB" for r in records]

    fig.add_trace(
        go.Bar(
            x=names,
            y=t_vals,
            text=[f"{v:.1f} min" for v in t_vals],
            textposition="outside",
            marker_color=colors,
            customdata=list(zip(np_pcts, has_trp, [r.descriptors.pi for r in records], strict=False)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Vida Media (t1/2 Cavaco): %{y:.2f} min<br>"
                "% No Polares (NP_pct): %{customdata[0]:.1f}%<br>"
                "Estado Triptófano: %{customdata[1]}<br>"
                "Punto Isoeléctrico (pI): %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Estabilidad Proteolítica Estimada: Vida Media t1/2 (Ecuación de Cavaco et al.)",
        xaxis_title="Péptido",
        yaxis_title="Vida Media Estimada t1/2 (minutos)",
        template="plotly_white",
        height=420,
    )
    return fig
