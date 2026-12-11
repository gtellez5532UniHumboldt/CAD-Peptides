"""Modelos de configuración, resultados y validación química para Autopilot DBTL."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.models import FilterConfig, PeptideRecord
from src.mutator.alphabet import compute_mutations_list

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CAMPAIGNS_ROOT = PROJECT_ROOT / "data" / "campaigns"


@dataclass
class ChemicalSpaceOptions:
    """Casillas independientes de espacio químico permitido en las mutaciones del agente."""

    allow_canonical_l: bool = True
    allow_c_term_amidation: bool = True
    allow_conditional_d_aa: bool = True
    d_aa_trigger_mode: str = "conditional_bottleneck"  # 'conditional_bottleneck' | 'always'
    allow_n_term_acetylation: bool = False
    allow_nnaas: bool = False
    allowed_nnaa_codes: List[str] = field(default_factory=lambda: ["Orn", "Aib", "Dab", "Nle"])

    def should_use_d_aa(self, diagnosis: Optional["SeedDiagnosisReport"] = None) -> bool:
        if not self.allow_conditional_d_aa:
            return False
        if self.d_aa_trigger_mode == "always":
            return True
        if diagnosis is None:
            return False
        hemo_r = float(diagnosis.bottlenecks.get("hemolysis_risk", 0.0))
        prot_r = float(diagnosis.bottlenecks.get("proteolysis_vulnerability", 0.0))
        return (hemo_r >= 0.25) or (prot_r >= 0.25)

    def resolve_motor_b_alphabet_mode(self, diagnosis: Optional["SeedDiagnosisReport"] = None) -> str:
        if self.allow_nnaas:
            return "d_aa_and_nnaa"
        if self.should_use_d_aa(diagnosis):
            return "d_aa"
        return "canonical"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AutopilotConfig:
    """Configuración completa para ejecutar una ronda automática del agente DBTL."""

    seed_raw_sequence: str
    seed_name: str = "Seed_Peptide"
    campaign_id: str = ""
    round_num: int = 1
    locked_positions: List[int] = field(default_factory=list)
    targeting_mode: str = "AMP_FOCUSED"  # AMP_FOCUSED (default) | MIXED_DUAL | ACP_FOCUSED
    batch_size: int = 8
    include_seed_control: bool = True
    exploit_fraction: float = 0.62
    max_mutations: int = 5
    chemical_space: ChemicalSpaceOptions = field(default_factory=ChemicalSpaceOptions)
    enable_truncation: bool = True
    enable_published_models: bool = True
    enable_3d_validation: bool = True
    structure_3d_backend: str = "esmfold_local"  # 'esmfold_local' | 'auto' | 'idealized'
    motor_b_pop_size: int = 24
    motor_b_generations: int = 8
    campaigns_root: Path = DEFAULT_CAMPAIGNS_ROOT
    family_calibrator_path: Optional[Path] = None
    random_seed: int = 42
    filter_cfg: Optional[FilterConfig] = None

    def normalized_filter_cfg(self) -> FilterConfig:
        base = self.filter_cfg or FilterConfig(targeting_mode=self.targeting_mode)
        return FilterConfig(
            min_acp_score=base.min_acp_score,
            min_amp_prob=base.min_amp_prob,
            max_tox_hemo_sum=base.max_tox_hemo_sum,
            min_hc50_um=base.min_hc50_um,
            targeting_mode=self.targeting_mode or base.targeting_mode,
            exclude_out_of_domain=base.exclude_out_of_domain,
        )


@dataclass
class SeedDiagnosisReport:
    """Diagnóstico cuantitativo multiobjetivo de cuellos de botella de la secuencia semilla."""

    seed_name: str
    raw_sequence: str
    canonical_sequence: str
    length: int
    targeting_mode: str
    bottlenecks: Dict[str, float]
    primary_bottlenecks: List[str]
    planned_actions: List[str]
    nearest_vault_hits: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchMemberSpec:
    """Miembro seleccionado del lote experimental de síntesis con su rol DBTL."""

    role: str  # 'SEED_CONTROL' | 'EXPLOIT_TOP' | 'EXPLORE_UNCERTAIN'
    batch_rank: int
    record: PeptideRecord
    mutations_from_seed: List[str] = field(default_factory=list)
    hamming_to_seed: int = 0
    engine_source: str = ""
    selection_rationale: str = ""
    structure_3d_summary: Optional[Dict[str, Any]] = None


@dataclass
class AutopilotRoundResult:
    """Resultado integral y artefactos persistidos de una ronda automática DBTL."""

    campaign_id: str
    round_num: int
    config: AutopilotConfig
    diagnosis: SeedDiagnosisReport
    seed_record: PeptideRecord
    batch_members: List[BatchMemberSpec]
    all_funnel_candidates: List[PeptideRecord]
    round_dir: Path
    exported_files: Dict[str, Path]
    calibrator_used: bool = False
    calibrator_summary: Dict[str, Any] = field(default_factory=dict)
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _slugify_campaign_seed(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "seed").strip()).strip("_")
    return (clean or "seed")[:24].lower()


def _generate_campaign_id(seed_name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    return f"camp_{_slugify_campaign_seed(seed_name)}_{stamp}_{uuid.uuid4().hex[:4]}"


def _describe_chemical_diff(
    seed_record: PeptideRecord,
    cand: PeptideRecord,
) -> Tuple[List[str], int, List[str], List[int]]:
    """
    Calcula diferencias completas (canónicas + caps terminales + D-aa/NNAAs) frente a la semilla.
    Devuelve `(diff_labels, canonical_hamming, added_nnaa_codes, canonical_edited_positions_1based)`.
    """
    s_seq = seed_record.canonical_sequence
    c_seq = cand.canonical_sequence
    diffs: List[str] = []
    added_mods: List[str] = []
    edited_pos: List[int] = []
    can_ham = 0

    if len(s_seq) == len(c_seq):
        muts, pos_list = compute_mutations_list(s_seq, c_seq)
        diffs.extend(muts)
        edited_pos.extend(pos_list)
        can_ham = len(muts)
    else:
        diffs.append(f"LEN:{len(s_seq)}->{len(c_seq)}")
        can_ham = abs(len(s_seq) - len(c_seq))

    s_n = seed_record.chem_info.n_term_mod or ""
    c_n = cand.chem_info.n_term_mod or ""
    if s_n != c_n:
        diffs.append(f"N:{s_n or 'Free'}->{c_n or 'Free'}")

    s_c = seed_record.chem_info.c_term_mod or ""
    c_c = cand.chem_info.c_term_mod or ""
    if s_c != c_c:
        diffs.append(f"C:{s_c or 'Free'}->{c_c or 'Free'}")

    s_nn = seed_record.chem_info.non_natural_positions or {}
    c_nn = cand.chem_info.non_natural_positions or {}
    for pos1, mod_code in sorted(c_nn.items()):
        if s_nn.get(pos1) != mod_code:
            diffs.append(f"pos{pos1}:[{mod_code}]")
            added_mods.append(str(mod_code))
            edited_pos.append(int(pos1))

    return diffs, can_ham, added_mods, sorted(set(edited_pos))


def _terminal_caps_allowed(
    rec: PeptideRecord,
    seed_record: PeptideRecord,
    chem_space: ChemicalSpaceOptions,
) -> bool:
    s_n = seed_record.chem_info.n_term_mod or ""
    c_n = rec.chem_info.n_term_mod or ""
    if c_n != s_n and c_n and c_n.lower() == "ac" and not chem_space.allow_n_term_acetylation:
        return False

    s_c = seed_record.chem_info.c_term_mod or ""
    c_c = rec.chem_info.c_term_mod or ""
    if c_c != s_c and c_c and c_c.upper() == "NH2" and not chem_space.allow_c_term_amidation:
        return False
    return True


def record_respects_chemical_space(
    rec: PeptideRecord,
    seed_record: PeptideRecord,
    chem_space: ChemicalSpaceOptions,
    d_aa_allowed_now: bool,
    locked_positions: Sequence[int],
    max_mutations: int,
) -> bool:
    """Valida que el candidato cumpla casillas químicas, bloqueos manuales y cota <= 5 mutaciones."""
    diffs, can_ham, added_mods, edited_pos = _describe_chemical_diff(seed_record, rec)
    locked_set = {int(p) for p in locked_positions}

    if locked_set.intersection(set(edited_pos)):
        return False

    # Conteo estricto de mutaciones (sustituciones canónicas + ediciones D-aa/NNAAs nuevas sin doble conteo)
    s_seq = seed_record.canonical_sequence
    c_seq = rec.canonical_sequence
    if len(s_seq) == len(c_seq):
        if len(set(edited_pos)) > max_mutations:
            return False
    elif abs(len(s_seq) - len(c_seq)) == 0:
        return False

    if not _terminal_caps_allowed(rec, seed_record, chem_space):
        return False

    allowed_nnaa_low = {c.lower() for c in chem_space.allowed_nnaa_codes}
    for mod in added_mods:
        is_d = mod.lower().startswith("d") and len(mod) == 2
        if is_d and not d_aa_allowed_now:
            return False
        if not is_d and (not chem_space.allow_nnaas or mod.lower() not in allowed_nnaa_low):
            return False

    _ = (diffs, can_ham)
    return True
