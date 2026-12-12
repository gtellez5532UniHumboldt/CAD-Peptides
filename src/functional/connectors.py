"""Conectores locales QSAR, ecuación analítica de Cavaco y guardia anti-reward-hacking."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.developability import PROTEASE_BLOCKING_NNAAS
from src.models import (
    DevelopabilityReport,
    HelicalVectorResult,
    PhysicochemicalDescriptors,
)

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

_IMPLEMENTED_EXTERNAL_ADAPTERS = {
    "anticp2",
    "mtl_acp",
    "toxinpred3",
    "hemopi2",
    "macrel",
    "ampeppy",
    "pyampa",
}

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


def compute_cavaco_half_life_detailed(
    sequence: str,
    pi_value: float,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    has_d_amino_acids: bool = False,
    non_natural_positions: Optional[Dict[int, str]] = None,
    proteolysis_protection_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Calcula la vida media peptídica analítica (t1/2 en minutos) mediante ecuación de Cavaco + estabilización."""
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
        d_count = sum(1 for mod in nnaas.values() if str(mod).lower().startswith("d") and len(str(mod)) == 2)
        nnaa_prot_count = sum(1 for mod in nnaas.values() if str(mod) in PROTEASE_BLOCKING_NNAAS)
        if d_count > 0:
            stab_factor *= 1.0 + 2.5 * min(1.0, d_count / length) + 0.10 * min(d_count, 3) / 3.0
        if nnaa_prot_count > 0:
            stab_factor *= 1.0 + 1.15 * min(1.0, nnaa_prot_count / length)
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
    return [m for m in MERCI_ACP_MOTIFS if m in seq], [m for m in MERCI_NON_ACP_MOTIFS if m in seq]


def _compute_anti_reward_hack_penalty(
    sequence: str,
    descriptors: PhysicochemicalDescriptors,
    helical: HelicalVectorResult,
    developability: Optional[DevelopabilityReport] = None,
) -> float:
    """Penalización biofísica anti-reward-hacking en `[0, 0.60]` para candidatos inviables."""
    seq = sequence.strip().upper()
    n = max(descriptors.length, len(seq), 1)
    penalty = 0.0

    if descriptors.hydrophobic_ratio < 0.22:
        penalty += (0.22 - descriptors.hydrophobic_ratio) * 1.40
    if helical.mu_h < 0.22:
        penalty += (0.22 - helical.mu_h) * 0.90
    if descriptors.charge_density > 0.45:
        penalty += (descriptors.charge_density - 0.45) * 1.25
    if descriptors.net_charge_ph7_4 > 11.5:
        penalty += (descriptors.net_charge_ph7_4 - 11.5) * 0.04
    r_frac = seq.count("R") / n
    if r_frac > 0.35:
        penalty += (r_frac - 0.35) * 0.95
    if descriptors.hydrophobic_ratio > 0.65:
        penalty += (descriptors.hydrophobic_ratio - 0.65) * 1.10

    if developability is not None:
        if developability.max_aggregation_window > 1.05:
            penalty += min(0.15, (developability.max_aggregation_window - 1.05) * 0.25)
        if developability.solubility_score < 0.28:
            penalty += min(0.12, (0.28 - developability.solubility_score) * 0.50)

    return round(float(min(0.60, penalty)), 3)


class MultiACPEnsembleConnector:
    """Suite de 5 canales de Actividad Anticancerígena (ACP)."""

    @staticmethod
    def predict_all(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        cli_prob_override: Optional[float] = None,
        anticp2_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        seq = sequence.strip().upper()
        pos_motifs, neg_motifs = scan_merci_motifs(seq)

        cli_prob: Optional[float] = cli_prob_override
        if cli_prob is None:
            if anticp2_batch_fn is None:
                from src.functional_mod2 import run_anticp2_batch as default_anticp2_batch

                batch_res = default_anticp2_batch([seq], timeout_sec=15)
            else:
                batch_res = anticp2_batch_fn([seq], timeout_sec=15)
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
            len_pen = (
                0.0
                if 12 <= length <= 24
                else ((12 - length) * 0.045 if length < 12 else (length - 24) * 0.055)
            )
            motif_delta = 0.035 * len(pos_motifs) - 0.065 * len(neg_motifs)
            muh_ref = max(helical.mu_h, helical.mu_h_global)
            tumor_sel_bonus = min(0.05, max(0.0, descriptors.delta_charge_tumor_blood) * 0.08)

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
        tissue_ic50 = {t_name: round(float(max(2.2, base_ic50 * factor)), 2) for t_name, factor in tissue_factors.items()}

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
    """Suite de 5 canales de Actividad Antimicrobiana (AMP)."""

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
                np.clip(0.27 + 0.34 * charge_term + 0.29 * muh_term + 0.10 * helix_term - anti_reward_hack_penalty, 0.05, 0.99)
            )
            cpp_p = float(
                np.clip(0.24 + 1.25 * min(kr_density, 0.50) + 0.30 * muh_term - 0.4 * anti_reward_hack_penalty, 0.05, 0.98)
            )
            macrel_p = float(
                np.clip(
                    0.24 + 0.35 * charge_term + 0.28 * muh_term + 0.08 * (1.0 if 10 <= descriptors.length <= 32 else 0.25) - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )
            ampeppy_p = float(
                np.clip(
                    0.26 + 0.35 * muh_term + 0.30 * charge_term + 0.07 * min(descriptors.aliphatic_index / 90.0, 1.2) - anti_reward_hack_penalty,
                    0.05,
                    0.99,
                )
            )
            campr4_p = float(
                np.clip(0.29 + 0.33 * charge_term + 0.30 * muh_term + 0.06 * helix_term - anti_reward_hack_penalty, 0.05, 0.99)
            )
            dbaasp_p = float(
                np.clip(
                    0.25 + 0.34 * charge_term + 0.31 * muh_term + 0.06 * (1.0 - abs(descriptors.hydrophobic_ratio - 0.44) * 2.0) - anti_reward_hack_penalty,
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
        strain_scores = {
            strain: round(float(np.clip(pyampa_p + base_offset + hr_weight * hr_factor, 0.05, 0.99)), 3)
            for strain, (base_offset, hr_weight) in strain_mods.items()
        }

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
    """Conector para ToxinPred 3.0 (CLI batch o QSAR local con guardia anti-poli-Arg)."""

    @staticmethod
    def predict(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        cli_prob_override: Optional[float] = None,
        toxinpred3_batch_fn: Optional[Callable[..., Dict[str, float]]] = None,
    ) -> Tuple[float, str, bool]:
        _ = helical
        seq = sequence.strip().upper()

        cli_prob: Optional[float] = cli_prob_override
        if cli_prob is None:
            if toxinpred3_batch_fn is None:
                from src.functional_mod2 import run_toxinpred3_batch as default_tp3_batch

                batch_res = default_tp3_batch([seq], timeout_sec=15)
            else:
                batch_res = toxinpred3_batch_fn([seq], timeout_sec=15)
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
        polycat_tox = max(0.0, descriptors.charge_density - 0.42) * 0.85 + 0.35 * anti_reward_hack_penalty
        tox_prob = float(np.clip(0.10 + hr_excess + len_excess + cys_penalty + instab_factor + polycat_tox, 0.04, 0.95))
        return tox_prob, "Heurística QSAR Local (ToxinPred3)", False


class HemoPI2Connector:
    """Conector para HemoPI 2.0 (QSAR local con techo en Boman y ajuste diastereomérico)."""

    @staticmethod
    def predict(
        sequence: str,
        descriptors: PhysicochemicalDescriptors,
        helical: HelicalVectorResult,
        use_experimental_reference: bool = False,
        anti_reward_hack_penalty: float = 0.0,
        non_natural_positions: Optional[Dict[int, str]] = None,
    ) -> Tuple[float, float, str]:
        _ = helical
        seq = sequence.strip().upper()

        if use_experimental_reference and seq in _REFERENCE_CONTROLS_BY_SEQ:
            ref = _REFERENCE_CONTROLS_BY_SEQ[seq]
            return float(ref["hemo_prob"]), float(ref["hc50_um"]), "Referencia Interna de Calibración (Controles)"

        hr_delta = descriptors.hydrophobic_ratio - 0.36
        ai_delta = max(0.0, descriptors.aliphatic_index - 80.0)
        w_frac = seq.count("W") / max(1, len(seq))
        trp_excess_pen = max(0.0, w_frac - 0.15) * 420.0
        mismatch_penalty = max(0, descriptors.length - 23) * 20.0
        boman_bonus = min(55.0, max(0.0, descriptors.boman_index - 0.10) * 65.0)
        hyper_boman_pen = max(0.0, descriptors.boman_index - 2.5) * 32.0
        polycat_pen = max(0.0, descriptors.charge_density - 0.42) * 320.0 + anti_reward_hack_penalty * 240.0

        nnaas = non_natural_positions or {}
        chiral_n = sum(1 for aa in seq if aa != "G")
        d_count = sum(1 for mod in nnaas.values() if str(mod).lower().startswith("d") and len(str(mod)) == 2)
        diastereomer_hc50_bonus = 28.0 * min(d_count, 3) if (0 < d_count < chiral_n) else 0.0

        hc50_est = (
            292.0
            - (720.0 * max(-0.08, hr_delta))
            - (1.35 * ai_delta)
            - trp_excess_pen
            + boman_bonus
            + diastereomer_hc50_bonus
            - mismatch_penalty
            - hyper_boman_pen
            - polycat_pen
        )
        hc50_um = float(np.clip(hc50_est, 18.0, 420.0))
        hemo_prob = float(np.clip(44.0 / (hc50_um + 15.0) + 0.20 * anti_reward_hack_penalty, 0.05, 0.95))
        return hemo_prob, hc50_um, "Heurística QSAR Local (HemoPI2)"
