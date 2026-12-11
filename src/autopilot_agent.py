"""
Agente Automático de Diseño Peptídico desde Semilla — Autopilot DBTL (src/autopilot_agent.py).

Orquesta de forma reproducible e independiente de Streamlit una ronda completa de diseño:
  - Etapa 0: Auditoría de la semilla (M1 + Desarrollabilidad + M2 multi-fidelidad + M3 AD).
  - Etapa 1: Planificación adaptativa y generación controlada por casillas químicas
             (Truncamiento opcional + Motor A + Motor B AD-guarded + caps terminales).
  - Etapa 2: Embudo multi-fidelidad (Biofísica -> PLM Conformal -> Modelos Publicados -> 3D Top-N)
             con integración automática del `FamilyCalibrator` en rondas R2+.
  - Etapa 3: Compositor de lote experimental estructurado (`SEED_CONTROL` + `EXPLOIT_TOP`
             diverso MaxMin + `EXPLORE_UNCERTAIN`).
  - Etapa 4: Exportación reproducible del paquete de campaña con snapshot congelado.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.active_learning import (
    ActiveLearningCandidate,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
)
from src.database_mod3 import PeptideVaultDB, find_nearest_neighbors
from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import (
    evaluate_pool_with_external_predictors,
    evaluate_pool_with_plm_conformal,
    fuse_functional_predictions,
)
from src.ingest_panel0 import (
    deduplicate_records_by_chemistry,
    format_modified_sequence,
    load_monomer_dictionary,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.mutator.alphabet import HAS_PYMOO, compute_mutations_list
from src.mutator.infill_nsga import run_infill_mutator_nsga2
from src.mutator.intention_engine import run_physicochemical_intention_mutator
from src.structure_3d import Structure3DReport, attach_structure_3d_to_record, predict_structure_3d

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
        n_subst = len(set(edited_pos))
        if n_subst > max_mutations:
            return False
    elif abs(len(s_seq) - len(c_seq)) == 0:
        return False

    s_n = seed_record.chem_info.n_term_mod or ""
    c_n = rec.chem_info.n_term_mod or ""
    if c_n != s_n and c_n:
        if c_n.lower() == "ac" and not chem_space.allow_n_term_acetylation:
            return False

    s_c = seed_record.chem_info.c_term_mod or ""
    c_c = rec.chem_info.c_term_mod or ""
    if c_c != s_c and c_c:
        if c_c.upper() == "NH2" and not chem_space.allow_c_term_amidation:
            return False

    allowed_nnaa_low = {c.lower() for c in chem_space.allowed_nnaa_codes}
    for mod in added_mods:
        is_d = mod.lower().startswith("d") and len(mod) == 2
        if is_d:
            if not d_aa_allowed_now:
                return False
        else:
            if not chem_space.allow_nnaas or mod.lower() not in allowed_nnaa_low:
                return False

    _ = (diffs, can_ham)
    return True


def diagnose_seed_bottlenecks(
    seed_record: PeptideRecord,
    filter_cfg: FilterConfig,
    vault_df: Optional[pd.DataFrame] = None,
) -> SeedDiagnosisReport:
    """Cuantifica los cuellos de botella de la secuencia semilla en [0, 1] y propone acciones."""
    d = seed_record.descriptors
    h = seed_record.helical
    f = seed_record.functional
    dev = seed_record.developability
    mode = getattr(filter_cfg, "targeting_mode", "AMP_FOCUSED")

    amp_val = f.amp_ensemble_prob if f.amp_ensemble_prob > 0 else f.amp_probability
    len_bad = 0.0
    if d.length > 24:
        len_bad = min(1.0, (d.length - 23) / 10.0)
    elif d.length < 12:
        len_bad = min(1.0, (12 - d.length) / 6.0)

    hemo_risk = float(
        np.clip(
            max(0.0, (filter_cfg.min_hc50_um - f.hc50_um) / max(40.0, filter_cfg.min_hc50_um))
            + 0.25 * max(0.0, (f.tox_hemo_sum - filter_cfg.max_tox_hemo_sum) / 0.6),
            0.0,
            1.0,
        )
    )
    tox_risk = float(np.clip((f.toxicity_prob - 0.30) / 0.50, 0.0, 1.0))
    low_amp = float(np.clip((filter_cfg.min_amp_prob - amp_val) / 0.45, 0.0, 1.0))
    low_acp = float(np.clip((filter_cfg.min_acp_score - f.acp_score) / 1.4, 0.0, 1.0))
    low_muh = float(np.clip((0.55 - h.mu_h) / 0.35, 0.0, 1.0))
    agg_hot = float(np.clip((dev.max_aggregation_window - 0.70) / 0.70, 0.0, 1.0))
    hl_min = f.half_life_min or d.half_life_min
    hl_risk = float(np.clip((15.0 - hl_min) / 15.0, 0.0, 1.0))
    dens_risk = float(np.clip((dev.proteolysis_density_per_10aa - 3.2) / 3.5, 0.0, 1.0)) * (
        1.0 - dev.proteolysis_protection_pct / 100.0
    )
    prot_vuln = float(np.clip(max(hl_risk, 0.60 * hl_risk + 0.40 * dens_risk), 0.0, 1.0))
    ood_risk = 1.0 if f.ad_status == "Out-of-Domain" else (0.4 if f.ad_status == "Borderline" else 0.0)

    bottlenecks = {
        "length_mismatch": round(len_bad, 3),
        "hemolysis_risk": round(hemo_risk, 3),
        "toxicity_risk": round(tox_risk, 3),
        "low_amp_potency": round(low_amp, 3),
        "low_acp_potency": round(low_acp, 3),
        "low_amphipathicity": round(low_muh, 3),
        "aggregation_hotspot": round(agg_hot, 3),
        "proteolysis_vulnerability": round(prot_vuln, 3),
        "out_of_domain": round(ood_risk, 3),
    }

    # Ordenar cuellos primarios ponderando relevancia al modo objetivo
    def _rank_key(item: Tuple[str, float]) -> float:
        k, v = item
        if k == "low_acp_potency" and mode == "AMP_FOCUSED":
            return v * 0.35
        if k == "low_amp_potency" and mode == "ACP_FOCUSED":
            return v * 0.35
        return v

    primary = [k for k, v in sorted(bottlenecks.items(), key=_rank_key, reverse=True) if v >= 0.20]

    actions: List[str] = []
    if bottlenecks["length_mismatch"] >= 0.25:
        actions.append("Evaluar truncamiento racional por ventana deslizante (20–23 aa / 12–18 aa).")
    if bottlenecks["hemolysis_risk"] >= 0.25:
        actions.append("Modular hidrofobicidad apolar (Motor A/B) para elevar HC50 > 120 µM.")
    if (mode in ("AMP_FOCUSED", "MIXED_DUAL") and bottlenecks["low_amp_potency"] >= 0.20) or (
        mode in ("ACP_FOCUSED", "MIXED_DUAL") and bottlenecks["low_acp_potency"] >= 0.20
    ):
        actions.append("Incrementar cationicidad en cara polar preservando momento hidrofóbico (μH).")
    if bottlenecks["low_amphipathicity"] >= 0.25:
        actions.append("Maximizar segregación anfipática en rueda helicoidal (100°/residuo).")
    if bottlenecks["proteolysis_vulnerability"] >= 0.25:
        actions.append("Reforzar vida media (t1/2 Cavaco), amidación -NH2 o D-aa puntuales en sitios lábiles.")
    if bottlenecks["aggregation_hotspot"] >= 0.25:
        actions.append("Reducir hotspots de agregación AGGRESCAN y mejorar solubilidad acuosa.")
    if not actions:
        actions.append("Semilla bien balanceada: optimizar selectividad Pareto y explorar vecindario diverso.")

    hits_out: List[Dict[str, Any]] = []
    if vault_df is not None and not vault_df.empty:
        try:
            hits = find_nearest_neighbors(seed_record, vault_df, k=3)
            for nh in hits:
                hits_out.append(
                    {
                        "db_id": nh.db_id,
                        "name": nh.neighbor_name,
                        "source_db": nh.source_db,
                        "activity_category": nh.activity_category,
                        "identity_pct": nh.sequence_identity_pct,
                        "descriptor_dist": nh.descriptor_distance,
                        "reported_mic_um": nh.reported_mic_um,
                        "reported_hc50_um": nh.reported_hc50_um,
                    }
                )
        except Exception:
            logger.debug("Búsqueda de vecinos para diagnóstico semilla omitida", exc_info=True)

    return SeedDiagnosisReport(
        seed_name=seed_record.name,
        raw_sequence=seed_record.raw_sequence or seed_record.canonical_sequence,
        canonical_sequence=seed_record.canonical_sequence,
        length=d.length,
        targeting_mode=mode,
        bottlenecks=bottlenecks,
        primary_bottlenecks=primary,
        planned_actions=actions,
        nearest_vault_hits=hits_out,
    )


def _create_cap_variant(
    base_rec: PeptideRecord,
    n_term: Optional[str],
    c_term: Optional[str],
    name_suffix: str,
    monomer_dict: Dict[str, Any],
    filter_cfg: FilterConfig,
) -> Optional[PeptideRecord]:
    raw_seq = format_modified_sequence(
        canonical_sequence=base_rec.canonical_sequence,
        n_term_mod=n_term,
        c_term_mod=c_term,
        non_natural_positions=base_rec.chem_info.non_natural_positions,
    )
    can_seq, chem_info = parse_modified_sequence_string(raw_seq, monomer_dict=monomer_dict)
    if not can_seq:
        return None
    rec = PeptideRecord(
        id=f"auto_{uuid.uuid4().hex[:8]}",
        name=f"{base_rec.name}_{name_suffix}",
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        parent_id=base_rec.id,
        generation=base_rec.generation + 1,
        origin_module="Autopilot_TerminalMod",
        locked_positions=list(base_rec.locked_positions),
        chem_info=chem_info,
        notes=f"Variante terminal controlada ({name_suffix})",
    )
    enrich_peptide_record(rec, monomer_dict=monomer_dict, filter_cfg=filter_cfg)
    return rec


def _generate_adaptive_candidates(
    seed_record: PeptideRecord,
    diagnosis: SeedDiagnosisReport,
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    monomer_dict: Dict[str, Any],
    vault_df: Optional[pd.DataFrame],
    conformal_suite: Optional[Any],
    plm_engine: Optional[Any],
) -> List[PeptideRecord]:
    """Etapa 1: genera variantes desde la semilla respetando bloqueos, <=5 mutaciones y casillas químicas."""
    chem = config.chemical_space
    max_mut = max(1, min(5, int(config.max_mutations)))
    locked = list(config.locked_positions)
    d_aa_allowed_now = chem.should_use_d_aa(diagnosis)

    raw_pool: List[PeptideRecord] = []
    working_seeds: List[PeptideRecord] = [seed_record]

    # 1. Truncamiento opcional si la cadena es larga y no hay bloqueos conflictivos
    if config.enable_truncation and seed_record.descriptors.length > 24 and not locked:
        for mode_tr in ("transmembrane_pore", "carpet_surface"):
            tr_cands = sliding_window_truncation(
                seed_record,
                mechanism_mode=mode_tr,
                monomer_dict=monomer_dict,
            )
            if tr_cands:
                best_tr = tr_cands[0]
                c_s, ci = parse_modified_sequence_string(best_tr.raw_subsequence, monomer_dict=monomer_dict)
                tr_rec = PeptideRecord(
                    id=f"auto_{uuid.uuid4().hex[:8]}",
                    name=f"{seed_record.name}_Tr_{best_tr.start_pos}_{best_tr.end_pos}",
                    raw_sequence=best_tr.raw_subsequence,
                    canonical_sequence=c_s,
                    parent_id=seed_record.id,
                    generation=seed_record.generation + 1,
                    origin_module="Autopilot_Truncation",
                    locked_positions=[],
                    chem_info=ci,
                    notes=best_tr.rationale,
                )
                enrich_peptide_record(tr_rec, monomer_dict=monomer_dict, filter_cfg=filter_cfg)
                raw_pool.append(tr_rec)
                if mode_tr == "transmembrane_pore":
                    working_seeds.append(tr_rec)

    # 2. Motor A dirigido al diagnóstico
    motor_a_modes: List[str] = ["increase_cationicity_polar", "modulate_apolar_hydrophobicity"]
    if diagnosis.bottlenecks.get("low_amphipathicity", 0.0) >= 0.25:
        motor_a_modes.append("maximize_amphipathicity_muh")
    if diagnosis.bottlenecks.get("proteolysis_vulnerability", 0.0) >= 0.25:
        motor_a_modes.append("extend_half_life_cavaco")
    if d_aa_allowed_now:
        motor_a_modes.append("diastereomeric_d_scan_apolar")
    if plm_engine is not None and getattr(plm_engine, "backend_mode", "") != "AA_Composition_Fallback":
        motor_a_modes.append("esm2_evolutionary_guided")

    for w_seed in working_seeds[:2]:
        eff_locks = locked if w_seed.id == seed_record.id else []
        for intent in motor_a_modes:
            try:
                cands_a: List[MutantCandidate] = run_physicochemical_intention_mutator(
                    seed_record=w_seed,
                    intention_mode=intent,
                    max_mutations=max_mut,
                    locked_positions=eff_locks,
                    max_candidates=10,
                    monomer_dict=monomer_dict,
                    filter_cfg=filter_cfg,
                    plm_engine=plm_engine if intent == "esm2_evolutionary_guided" else None,
                )
                for mc in cands_a:
                    raw_pool.append(mc.record)
            except Exception:
                logger.debug("Fallo en Motor A (%s)", intent, exc_info=True)

    # 3. Motor B (SMS-EMOA / NSGA-II con guardia AD y casillas químicas)
    bo_target = None
    if vault_df is not None and len(vault_df) >= 10:
        try:
            bo_res = suggest_bayesian_descriptor_targets(
                vault_df=vault_df,
                targeting_mode=config.targeting_mode,
                n_trials=24,
                n_suggestions=2,
                random_seed=config.random_seed,
            )
            if bo_res.get("suggestions"):
                bo_target = bo_res["suggestions"][0].target_descriptors
        except Exception:
            logger.debug("Fallback en obtención de blancos BO", exc_info=True)

    algo_choice = "sms_emoa" if HAS_PYMOO else "nsga2"
    alpha_mode = chem.resolve_motor_b_alphabet_mode(diagnosis)
    ad_guarded = bool(conformal_suite is not None and getattr(conformal_suite, "is_fitted", False))

    runs_b_specs: List[Tuple[str, float, float]] = [("pareto_free_3obj", 8.0, 0.75)]
    if bo_target is not None:
        runs_b_specs.append(
            (
                "infill_3obj",
                float(bo_target.get("net_charge_ph7_4", 8.0)),
                float(bo_target.get("mu_h", 0.75)),
            )
        )

    for obj_mode, tx, ty in runs_b_specs:
        try:
            res_b = run_infill_mutator_nsga2(
                seed_record=seed_record,
                x_col="net_charge_ph7_4",
                y_col="mu_h",
                target_x=tx,
                target_y=ty,
                max_mutations=max_mut,
                locked_positions=locked,
                pop_size=int(config.motor_b_pop_size),
                n_generations=int(config.motor_b_generations),
                random_seed=int(config.random_seed),
                monomer_dict=monomer_dict,
                filter_cfg=filter_cfg,
                conformal_suite=conformal_suite,
                ad_guarded=ad_guarded,
                plm_engine=plm_engine,
                algorithm=algo_choice,
                objective_mode=obj_mode,
                use_esm2_llr=(plm_engine is not None),
                chemical_alphabet_mode=alpha_mode,
                max_non_canonical_edits=min(2, max_mut),
            )
            for mc in res_b.get("all_candidates", [])[:20]:
                raw_pool.append(mc.record)
        except Exception:
            logger.debug("Fallo en Motor B (%s)", obj_mode, exc_info=True)

    # 4. Variantes terminales (-NH2 / Ac-) controladas por casillas sobre semilla y Top-5
    if chem.allow_c_term_amidation or chem.allow_n_term_acetylation:
        base_for_caps = [seed_record] + sorted(
            [r for r in raw_pool if r.canonical_sequence != seed_record.canonical_sequence],
            key=lambda r: -r.functional.desirability_score,
        )[:5]
        for b_rec in base_for_caps:
            if chem.allow_c_term_amidation and (b_rec.chem_info.c_term_mod or "").upper() != "NH2":
                v_nh2 = _create_cap_variant(
                    b_rec,
                    n_term=b_rec.chem_info.n_term_mod,
                    c_term="NH2",
                    name_suffix="NH2",
                    monomer_dict=monomer_dict,
                    filter_cfg=filter_cfg,
                )
                if v_nh2 is not None:
                    raw_pool.append(v_nh2)
            if chem.allow_n_term_acetylation and (b_rec.chem_info.n_term_mod or "").lower() != "ac":
                v_ac = _create_cap_variant(
                    b_rec,
                    n_term="Ac",
                    c_term=b_rec.chem_info.c_term_mod,
                    name_suffix="Ac",
                    monomer_dict=monomer_dict,
                    filter_cfg=filter_cfg,
                )
                if v_ac is not None:
                    raw_pool.append(v_ac)

    # 5. Filtro estricto de cumplimiento químico / bloqueos / mutaciones + deduplicación
    compliant: List[PeptideRecord] = []
    for cand in raw_pool:
        if len(cand.canonical_sequence) == len(seed_record.canonical_sequence):
            ok = record_respects_chemical_space(
                rec=cand,
                seed_record=seed_record,
                chem_space=chem,
                d_aa_allowed_now=d_aa_allowed_now,
                locked_positions=locked,
                max_mutations=max_mut,
            )
            if not ok:
                continue
        else:
            # Subsecuencias de truncamiento también deben respetar casillas químicas terminales/NNAA
            if cand.chem_info.n_term_mod == "Ac" and not chem.allow_n_term_acetylation:
                continue
            if cand.chem_info.c_term_mod == "NH2" and not chem.allow_c_term_amidation:
                continue
        compliant.append(cand)

    unique_pool, _ = deduplicate_records_by_chemistry([seed_record], compliant)
    return unique_pool


def _run_multifidelity_funnel(
    seed_record: PeptideRecord,
    candidates: Sequence[PeptideRecord],
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    conformal_suite: Optional[Any],
    plm_engine: Optional[Any],
    family_calibrator: Optional[Any],
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Tuple[List[PeptideRecord], Dict[str, Structure3DReport], List[str]]:
    """Etapa 2: Embudo multi-fidelidad (Tamiz biofísico -> Conformal PLM -> Modelos Publicados -> 3D Top-N)."""
    warnings: List[str] = []
    reports_3d: Dict[str, Structure3DReport] = {}

    # Nivel 1: Tamiz biofísico + anti-reward-hack
    filtered_l1 = [r for r in candidates if r.functional.anti_reward_hack_penalty <= 0.48]
    if not filtered_l1:
        filtered_l1 = list(candidates)
    filtered_l1.sort(
        key=lambda r: (
            r.functional.passes_exclusion_filters,
            r.developability.developability_pass,
            r.functional.desirability_score,
        ),
        reverse=True,
    )
    top_l1 = filtered_l1[:36]

    # Nivel 2: Conformal PLM 90% + AD sobre Top-36 + semilla
    eval_pool = [seed_record] + top_l1
    if conformal_suite is not None and getattr(conformal_suite, "is_fitted", False):
        if progress_cb:
            progress_cb("Etapa 2.2: Evaluando Conformal PLM 90% y Dominio de Aplicabilidad...", 0.45)
        try:
            evaluate_pool_with_plm_conformal(
                eval_pool,
                conformal_suite=conformal_suite,
                filter_cfg=filter_cfg,
                engine=plm_engine,
            )
        except Exception as exc:
            warnings.append(f"Conformal PLM omitido en embudo: {exc}")

    # Ordenar y seleccionar Top-20 para modelos publicados
    def _funnel_rank_key(r: PeptideRecord) -> float:
        d_nom = float(r.functional.desirability_score)
        d_con = float(r.functional.conservative_desirability or d_nom)
        return -(0.65 * d_nom + 0.35 * d_con)

    top_l2_cands = sorted(top_l1, key=_funnel_rank_key)[:20]

    # Nivel 3: Modelos Publicados Locales + Fusión + Calibrador de Familia
    stage3_pool = [seed_record] + top_l2_cands
    if config.enable_published_models:
        if progress_cb:
            progress_cb("Etapa 2.3: Ejecutando modelos publicados locales (Macrel/PyAMPA/MTL/HemoPI2/ToxinPred3)...", 0.62)
        try:
            evaluate_pool_with_external_predictors(
                stage3_pool,
                filter_cfg=filter_cfg,
                use_cache=True,
                family_calibrator=family_calibrator,
            )
        except Exception as exc:
            warnings.append(f"Modelos publicados locales fallaron ({exc}); usando PLM/QSAR.")

    if family_calibrator is not None and getattr(family_calibrator, "is_fitted", False):
        for rec in stage3_pool:
            if not rec.functional.calibrated_by_family_id:
                fuse_functional_predictions(
                    record=rec,
                    filter_cfg=filter_cfg,
                    family_calibrator=family_calibrator,
                )

    # Top-12 para validación 3D
    top_l3_cands = sorted(top_l2_cands, key=_funnel_rank_key)[:12]

    # Nivel 4: Validación estructural 3D Top-12 + semilla
    if config.enable_3d_validation:
        if progress_cb:
            progress_cb(f"Etapa 2.4: Validación estructural 3D Top-{len(top_l3_cands) + 1} ({config.structure_3d_backend})...", 0.78)
        for rec in [seed_record] + top_l3_cands:
            try:
                rep = predict_structure_3d(
                    record=rec,
                    backend=config.structure_3d_backend,
                    allow_network=(config.structure_3d_backend == "auto"),
                )
                attach_structure_3d_to_record(rec, rep)
                reports_3d[rec.id] = rep
            except Exception as exc:
                warnings.append(f"Plegamiento 3D falló para {rec.name} ({exc}); usando idealizado.")
                rep_fb = predict_structure_3d(record=rec, backend="idealized", allow_network=False)
                attach_structure_3d_to_record(rec, rep_fb)
                reports_3d[rec.id] = rep_fb

    return top_l2_cands, reports_3d, warnings


def _compose_experimental_batch(
    seed_record: PeptideRecord,
    candidates: Sequence[PeptideRecord],
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    reports_3d: Dict[str, Structure3DReport],
    plm_engine: Optional[Any],
) -> List[BatchMemberSpec]:
    """Etapa 3: selecciona el lote estructurado (Control + Explotación diversa + Exploración informativa)."""
    dedup_cands, _ = deduplicate_records_by_chemistry([seed_record], candidates)
    eff_total = max(1, int(config.batch_size))
    if not dedup_cands:
        rep_s = reports_3d.get(seed_record.id)
        return [
            BatchMemberSpec(
                role="SEED_CONTROL",
                batch_rank=1,
                record=seed_record,
                mutations_from_seed=[],
                hamming_to_seed=0,
                engine_source="Seed",
                selection_rationale="Control experimental obligatorio de la secuencia semilla.",
                structure_3d_summary=rep_s.to_summary_dict() if rep_s else None,
            )
        ]

    eff_total = min(eff_total, len(dedup_cands) + (1 if config.include_seed_control else 0))
    members: List[BatchMemberSpec] = []
    chosen_ids: set[str] = set()

    if config.include_seed_control:
        rep_s = reports_3d.get(seed_record.id)
        members.append(
            BatchMemberSpec(
                role="SEED_CONTROL",
                batch_rank=1,
                record=seed_record,
                mutations_from_seed=[],
                hamming_to_seed=0,
                engine_source="Seed_Reference",
                selection_rationale="Línea base experimental obligatoria de la semilla original.",
                structure_3d_summary=rep_s.to_summary_dict() if rep_s else None,
            )
        )
        chosen_ids.add(seed_record.id)

    rem_slots = max(0, eff_total - len(members))
    n_exploit = min(rem_slots, max(1, int(round(rem_slots * float(config.exploit_fraction)))))
    n_explore = max(0, rem_slots - n_exploit)

    rec_by_id = {r.id: r for r in dedup_cands}

    # Paso A: Lote de Explotación diversa MaxMin
    if n_exploit > 0:
        ranked_exp: List[ActiveLearningCandidate] = rank_candidates_active_learning(
            records=dedup_cands,
            batch_size=n_exploit,
            strategy="exploitation",
            targeting_mode=filter_cfg.targeting_mode,
            engine=plm_engine,
        )
        picked_exp = [c for c in ranked_exp if c.selected_for_batch][:n_exploit]
        for al_c in picked_exp:
            rec = rec_by_id[al_c.record_id]
            diffs, can_ham, _, _ = _describe_chemical_diff(seed_record, rec)
            rep_3d = reports_3d.get(rec.id)
            members.append(
                BatchMemberSpec(
                    role="EXPLOIT_TOP",
                    batch_rank=len(members) + 1,
                    record=rec,
                    mutations_from_seed=diffs,
                    hamming_to_seed=can_ham,
                    engine_source=rec.origin_module,
                    selection_rationale=f"Explotación MaxMin | {al_c.rationale}",
                    structure_3d_summary=rep_3d.to_summary_dict() if rep_3d else None,
                )
            )
            chosen_ids.add(rec.id)

    # Paso B: Sondas de Exploración / Incertidumbre sobre candidatos aún no elegidos
    remaining_cands = [r for r in dedup_cands if r.id not in chosen_ids]
    if n_explore > 0 and remaining_cands:
        ranked_expl = rank_candidates_active_learning(
            records=remaining_cands,
            batch_size=min(n_explore, len(remaining_cands)),
            strategy="exploration",
            targeting_mode=filter_cfg.targeting_mode,
            engine=plm_engine,
        )
        picked_expl = [c for c in ranked_expl if c.selected_for_batch][:n_explore]
        for al_c in picked_expl:
            rec = rec_by_id[al_c.record_id]
            diffs, can_ham, _, _ = _describe_chemical_diff(seed_record, rec)
            rep_3d = reports_3d.get(rec.id)
            members.append(
                BatchMemberSpec(
                    role="EXPLORE_UNCERTAIN",
                    batch_rank=len(members) + 1,
                    record=rec,
                    mutations_from_seed=diffs,
                    hamming_to_seed=can_ham,
                    engine_source=rec.origin_module,
                    selection_rationale=f"Sonda Exploración / Calibración | {al_c.rationale}",
                    structure_3d_summary=rep_3d.to_summary_dict() if rep_3d else None,
                )
            )
            chosen_ids.add(rec.id)

    return members


def _build_snapshot_row(spec: BatchMemberSpec) -> Dict[str, Any]:
    r = spec.record
    f = r.functional
    d = r.descriptors
    h = r.helical
    dev = r.developability
    return {
        "batch_rank": spec.batch_rank,
        "role": spec.role,
        "id": r.id,
        "name": r.name,
        "raw_sequence": r.raw_sequence or r.canonical_sequence,
        "canonical_sequence": r.canonical_sequence,
        "modification_signature": r.chem_info.modification_signature or "CANONICAL",
        "n_term_mod": r.chem_info.n_term_mod or "",
        "c_term_mod": r.chem_info.c_term_mod or "",
        "mutations_from_seed": "; ".join(spec.mutations_from_seed),
        "hamming_to_seed": spec.hamming_to_seed,
        "engine_source": spec.engine_source,
        "length": d.length,
        "mw_da": round(float(r.chem_info.exact_mw_atomic or d.mw), 2),
        "pi": round(d.pi, 2),
        "net_charge_ph7_4": round(d.net_charge_ph7_4, 2),
        "mu_h": round(h.mu_h, 3),
        "hydrophobic_ratio": round(d.hydrophobic_ratio, 3),
        "boman_index": round(d.boman_index, 3),
        "aliphatic_index": round(d.aliphatic_index, 2),
        "helix_propensity_pct": round(h.helix_propensity_pct, 1),
        "amp_ensemble_prob": round(f.amp_ensemble_prob, 4),
        "estimated_mic_um": round(f.estimated_mic_um, 2),
        "acp_score": round(f.acp_score, 3),
        "acp_ensemble_prob": round(f.acp_ensemble_prob, 4),
        "estimated_ic50_um": round(f.estimated_ic50_um, 2),
        "toxicity_prob": round(f.toxicity_prob, 4),
        "hemolysis_prob": round(f.hemolysis_prob, 4),
        "tox_hemo_sum": round(f.tox_hemo_sum, 3),
        "hc50_um": round(f.hc50_um, 2),
        "hc50_ci_low": round(f.hc50_ci_low, 1),
        "hc50_ci_high": round(f.hc50_ci_high, 1),
        "amp_ci_low": round(f.amp_ci_low, 3),
        "amp_ci_high": round(f.amp_ci_high, 3),
        "acp_ci_low": round(f.acp_ci_low, 3),
        "acp_ci_high": round(f.acp_ci_high, 3),
        "selectivity_index": round(f.selectivity_index, 2),
        "half_life_min": round(f.half_life_min or d.half_life_min, 2),
        "desirability_score": round(f.desirability_score, 3),
        "conservative_desirability": round(f.conservative_desirability, 3),
        "passes_exclusion_filters": bool(f.passes_exclusion_filters),
        "ad_status": f.ad_status,
        "ad_distance": round(f.ad_distance, 4),
        "epistemic_disagreement": round(f.epistemic_disagreement, 4),
        "prediction_source": f.prediction_source,
        "calibrated_by_family_id": f.calibrated_by_family_id,
        "family_calibration_deltas": dict(f.family_calibration_deltas),
        "channel_predictions": dict(f.channel_predictions),
        "chemistry_gap_flags": list(f.chemistry_gap_flags),
        "developability_score": round(dev.developability_score, 3),
        "developability_pass": bool(dev.developability_pass),
        "spps_difficulty_score": round(dev.spps_difficulty_score, 1),
        "mean_plddt_3d": h.mean_plddt_3d,
        "helix_content_3d_pct": h.helix_content_3d_pct,
        "hydrophobic_moment_3d": h.hydrophobic_moment_3d,
        "structure_3d_backend": h.structure_3d_backend,
        "structure_3d_is_fallback": h.structure_3d_is_fallback,
        "selection_rationale": spec.selection_rationale,
    }


def export_campaign_round_bundle(
    result_without_files: AutopilotRoundResult,
) -> Dict[str, Path]:
    """Etapa 4: exporta manifiesto, snapshot congelado, orden de síntesis, plantilla wet-lab y reporte."""
    round_dir = result_without_files.round_dir
    round_dir.mkdir(parents=True, exist_ok=True)
    cid = result_without_files.campaign_id
    rnum = int(result_without_files.round_num)
    mode = result_without_files.config.targeting_mode

    snap_rows = [_build_snapshot_row(m) for m in result_without_files.batch_members]
    snap_json_path = round_dir / "prediction_snapshot.json"
    snap_json_path.write_text(json.dumps(snap_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    snap_csv_path = round_dir / "prediction_snapshot.csv"
    df_snap = pd.DataFrame(snap_rows)
    df_snap.to_csv(snap_csv_path, index=False, encoding="utf-8")

    # Orden de síntesis
    synth_cols = [
        "batch_rank",
        "role",
        "name",
        "raw_sequence",
        "canonical_sequence",
        "modification_signature",
        "mw_da",
        "pi",
        "net_charge_ph7_4",
        "spps_difficulty_score",
        "mutations_from_seed",
        "estimated_mic_um",
        "hc50_um",
        "estimated_ic50_um",
        "chemistry_gap_flags",
        "selection_rationale",
    ]
    synth_df = df_snap[[c for c in synth_cols if c in df_snap.columns]].copy()
    synth_path = round_dir / "synthesis_order_sheet.csv"
    synth_df.to_csv(synth_path, index=False, encoding="utf-8")

    # Plantilla Wet-Lab en formato largo (AMP + HC50 + CC50 PBMCs + bloque ACP paralelo si aplica)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "campaign_id",
            "round_num",
            "batch_id",
            "name",
            "raw_sequence",
            "assay_type",
            "target_name",
            "value",
            "unit",
            "notes",
        ]
    )
    batch_tag = f"{cid}-R{rnum}"
    mic_targets = ("E. coli ATCC 25922", "S. aureus ATCC 29213", "P. aeruginosa PAO1")
    for m in result_without_files.batch_members:
        seq_str = m.record.raw_sequence or m.record.canonical_sequence
        for org in mic_targets:
            writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "MIC", org, "", "uM", f"Role={m.role} | Microdilución MH"])
        writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "HC50", "hRBC", "", "uM", f"Role={m.role} | Eritrocitos humanos"])
        writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "CC50_HEALTHY", "PBMCs", "", "uM", f"Role={m.role} | Células sanas"])
        if mode != "AMP_FOCUSED":
            for t_cell in ("MCF-7", "HeLa"):
                writer.writerow([cid, rnum, batch_tag, m.record.name, seq_str, "IC50_TUMOR", t_cell, "", "uM", f"Role={m.role} | Viabilidad tumoral"])
    tpl_path = round_dir / f"wetlab_template_round_{rnum}.csv"
    tpl_path.write_text(buf.getvalue(), encoding="utf-8")

    # Manifiesto de campaña y ronda
    manifest = {
        "campaign_id": cid,
        "round_num": rnum,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_name": result_without_files.config.seed_name,
        "seed_raw_sequence": result_without_files.config.seed_raw_sequence,
        "seed_canonical_sequence": result_without_files.seed_record.canonical_sequence,
        "targeting_mode": mode,
        "batch_size": len(result_without_files.batch_members),
        "max_mutations": result_without_files.config.max_mutations,
        "locked_positions": list(result_without_files.config.locked_positions),
        "chemical_space": result_without_files.config.chemical_space.to_dict(),
        "calibrator_used": result_without_files.calibrator_used,
        "calibrator_summary": result_without_files.calibrator_summary,
        "diagnosis": result_without_files.diagnosis.to_dict(),
        "stage_timings_sec": result_without_files.stage_timings_sec,
        "warnings": result_without_files.warnings,
    }
    manifest_path = round_dir / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Reporte Markdown legible
    diag = result_without_files.diagnosis
    md_lines = [
        f"# Reporte Autopilot DBTL — Campaña `{cid}` (Ronda {rnum})",
        "",
        f"- **Semilla:** `{diag.seed_name}` (`{diag.raw_sequence}`, {diag.length} aa)",
        f"- **Modo de direccionamiento:** `{mode}` (canal ACP guardado en paralelo en snapshot)",
        f"- **Calibrador de familia activo:** `{'Sí' if result_without_files.calibrator_used else 'No (R1 base)'}`",
        "",
        "## Diagnóstico de Cuellos de Botella de la Semilla",
    ]
    for bk, val in sorted(diag.bottlenecks.items(), key=lambda x: -x[1]):
        md_lines.append(f"- **{bk}:** {val:.2f}")
    md_lines.append("")
    md_lines.append("## Acciones Planificadas")
    for act in diag.planned_actions:
        md_lines.append(f"- {act}")
    md_lines.append("")
    md_lines.append("## Lote Experimental Seleccionado")
    md_lines.append("| Rank | Rol | Nombre | Secuencia | Mutaciones | Est. MIC (µM) | Est. HC50 (µM) | Est. IC50 ACP (µM) | AD |")
    md_lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in snap_rows:
        md_lines.append(
            f"| {row['batch_rank']} | {row['role']} | {row['name']} | `{row['raw_sequence']}` | "
            f"{row['mutations_from_seed'] or '-'} | {row['estimated_mic_um']:.1f} | {row['hc50_um']:.1f} | "
            f"{row['estimated_ic50_um']:.1f} | {row['ad_status']} |"
        )
    if mode == "AMP_FOCUSED":
        md_lines.extend(
            [
                "",
                "> **Nota de canal paralelo ACP:** Este paquete se generó en modo `AMP_FOCUSED`, pero "
                "`prediction_snapshot.json` congeló las predicciones tumorales (`estimated_ic50_um`, `acp_score`) "
                "para todos los candidatos. Para activar validación y calibración ACP más adelante, basta añadir "
                "filas con `assay_type = IC50_TUMOR` al CSV experimental.",
            ]
        )
    report_path = round_dir / "round_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "manifest": manifest_path,
        "prediction_snapshot_json": snap_json_path,
        "prediction_snapshot_csv": snap_csv_path,
        "synthesis_order_sheet": synth_path,
        "wetlab_template": tpl_path,
        "round_report": report_path,
    }


def run_autopilot_round(
    config: AutopilotConfig,
    vault_db: Optional[PeptideVaultDB] = None,
    conformal_suite: Optional[Any] = None,
    plm_engine: Optional[Any] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> AutopilotRoundResult:
    """
    Ejecuta de punta a punta una ronda autónoma DBTL a partir de una secuencia semilla.
    """
    timings: Dict[str, float] = {}
    warnings: List[str] = []
    monomer_dict = load_monomer_dictionary()
    filter_cfg = config.normalized_filter_cfg()

    campaign_id = config.campaign_id.strip() or _generate_campaign_id(config.seed_name)
    config.campaign_id = campaign_id
    round_dir = Path(config.campaigns_root) / campaign_id / f"round_{int(config.round_num)}"

    # Cargar calibrador de familia automáticamente si existe en la carpeta de campaña (R2+)
    from src.exceptions import ArtifactIntegrityError
    from src.wetlab_calibration import FamilyCalibrator, resolve_campaign_calibrator_path

    calibrator = None
    cal_path = config.family_calibrator_path or resolve_campaign_calibrator_path(
        Path(config.campaigns_root) / campaign_id
    )
    if cal_path is not None and Path(cal_path).exists():
        try:
            calibrator = FamilyCalibrator.load(Path(cal_path))
        except ArtifactIntegrityError as exc:
            warnings.append(f"Error de integridad al verificar FamilyCalibrator ({exc}); omitiendo calibrador.")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f"No se pudo cargar FamilyCalibrator ({exc}); continuando sin calibrador previo.")

    # Etapa 0: Auditoría de la semilla
    t0 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 0: Ingestando y auditando secuencia semilla...", 0.08)

    can_seq, chem_info = parse_modified_sequence_string(
        config.seed_raw_sequence, monomer_dict=monomer_dict
    )
    if not can_seq:
        raise ValueError(f"Secuencia semilla inválida o vacía: '{config.seed_raw_sequence}'")

    seed_rec = PeptideRecord(
        id=f"seed_{uuid.uuid4().hex[:8]}",
        name=config.seed_name,
        raw_sequence=config.seed_raw_sequence.strip(),
        canonical_sequence=can_seq,
        parent_id=None,
        generation=max(0, int(config.round_num) - 1),
        origin_module="Autopilot_Seed",
        locked_positions=sorted({int(p) for p in config.locked_positions if 1 <= int(p) <= len(can_seq)}),
        chem_info=chem_info,
    )
    enrich_peptide_record(seed_rec, monomer_dict=monomer_dict, filter_cfg=filter_cfg)

    vault_df: Optional[pd.DataFrame] = None
    if vault_db is not None:
        try:
            vault_df = vault_db.load_dataframe()
        except Exception:
            logger.debug("No se pudo cargar PeptideVaultDB en Autopilot", exc_info=True)

    if conformal_suite is not None and getattr(conformal_suite, "is_fitted", False):
        try:
            evaluate_pool_with_plm_conformal(
                [seed_rec], conformal_suite=conformal_suite, filter_cfg=filter_cfg, engine=plm_engine
            )
        except Exception as exc:
            warnings.append(f"Conformal PLM en semilla omitido: {exc}")

    if config.enable_published_models:
        try:
            evaluate_pool_with_external_predictors(
                [seed_rec], filter_cfg=filter_cfg, use_cache=True, family_calibrator=calibrator
            )
        except Exception as exc:
            warnings.append(f"Modelos publicados en semilla omitidos: {exc}")

    if calibrator is not None and getattr(calibrator, "is_fitted", False) and not seed_rec.functional.calibrated_by_family_id:
        fuse_functional_predictions(seed_rec, filter_cfg=filter_cfg, family_calibrator=calibrator)

    diagnosis = diagnose_seed_bottlenecks(seed_rec, filter_cfg=filter_cfg, vault_df=vault_df)
    timings["stage0_seed_audit"] = round(time.perf_counter() - t0, 3)

    # Etapa 1: Generación adaptativa
    t1 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 1: Generando candidatos con Motor A + Motor B bajo casillas químicas...", 0.24)
    gen_cands = _generate_adaptive_candidates(
        seed_record=seed_rec,
        diagnosis=diagnosis,
        config=config,
        filter_cfg=filter_cfg,
        monomer_dict=monomer_dict,
        vault_df=vault_df,
        conformal_suite=conformal_suite,
        plm_engine=plm_engine,
    )
    if not gen_cands:
        warnings.append("La generación adaptativa no produjo candidatos válidos distintos de la semilla.")
    timings["stage1_generation"] = round(time.perf_counter() - t1, 3)

    # Etapa 2: Embudo multi-fidelidad
    t2 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 2: Ejecutando embudo multi-fidelidad (PLM -> Modelos Publicados -> 3D)...", 0.42)
    funnel_cands, reports_3d, funnel_warns = _run_multifidelity_funnel(
        seed_record=seed_rec,
        candidates=gen_cands,
        config=config,
        filter_cfg=filter_cfg,
        conformal_suite=conformal_suite,
        plm_engine=plm_engine,
        family_calibrator=calibrator,
        progress_cb=progress_callback,
    )
    warnings.extend(funnel_warns)
    timings["stage2_funnel"] = round(time.perf_counter() - t2, 3)

    # Etapa 3: Compositor de lote experimental
    t3 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 3: Componiendo lote estructurado MaxMin (Control + Explotación + Exploración)...", 0.88)
    batch_members = _compose_experimental_batch(
        seed_record=seed_rec,
        candidates=funnel_cands if funnel_cands else gen_cands,
        config=config,
        filter_cfg=filter_cfg,
        reports_3d=reports_3d,
        plm_engine=plm_engine,
    )
    # Garantizar validación 3D en 100% de los miembros finales del lote (incl. EXPLORE_UNCERTAIN)
    if config.enable_3d_validation:
        for m in batch_members:
            if m.record.id not in reports_3d:
                try:
                    rep = predict_structure_3d(
                        record=m.record,
                        backend=config.structure_3d_backend,
                        allow_network=(config.structure_3d_backend == "auto"),
                    )
                except Exception as exc:
                    warnings.append(f"Plegamiento 3D falló para {m.record.name} ({exc}); usando idealizado.")
                    rep = predict_structure_3d(record=m.record, backend="idealized", allow_network=False)
                attach_structure_3d_to_record(m.record, rep)
                reports_3d[m.record.id] = rep
                m.structure_3d_summary = rep.to_summary_dict()
    timings["stage3_batch_compose"] = round(time.perf_counter() - t3, 3)

    # Etapa 4: Exportación reproducible
    t4 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 4: Exportando paquete de campaña y snapshot pre-experimental...", 0.96)
    cal_used = bool(calibrator is not None and getattr(calibrator, "is_fitted", False))
    cal_summary = calibrator.get_summary_dict() if calibrator is not None else {}

    result = AutopilotRoundResult(
        campaign_id=campaign_id,
        round_num=int(config.round_num),
        config=config,
        diagnosis=diagnosis,
        seed_record=seed_rec,
        batch_members=batch_members,
        all_funnel_candidates=funnel_cands,
        round_dir=round_dir,
        exported_files={},
        calibrator_used=cal_used,
        calibrator_summary=cal_summary,
        stage_timings_sec=timings,
        warnings=warnings,
    )
    exported = export_campaign_round_bundle(result)
    timings["stage4_export"] = round(time.perf_counter() - t4, 3)
    result.exported_files = exported
    # Reescribir manifiesto con el tiempo exacto de etapa 4
    manifest_p = exported["manifest"]
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest_data["stage_timings_sec"] = dict(timings)
    manifest_p.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_callback:
        progress_callback(f"Ronda {config.round_num} completada ✅ ({len(batch_members)} péptidos).", 1.0)
    return result


def list_campaigns(campaigns_root: Path = DEFAULT_CAMPAIGNS_ROOT) -> List[Dict[str, Any]]:
    """Lista las campañas DBTL guardadas en disco con sus rondas y calibrador activo."""
    root = Path(campaigns_root)
    if not root.exists():
        return []
    from src.wetlab_calibration import resolve_campaign_calibrator_path

    items: List[Dict[str, Any]] = []
    for c_dir in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not c_dir.is_dir():
            continue
        round_dirs = sorted(
            [r for r in c_dir.glob("round_*") if r.is_dir()],
            key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0,
        )
        if not round_dirs:
            continue
        latest_manifest: Dict[str, Any] = {}
        man_path = round_dirs[-1] / "campaign_manifest.json"
        if man_path.exists():
            try:
                latest_manifest = json.loads(man_path.read_text(encoding="utf-8"))
            except Exception:
                latest_manifest = {}
        rounds = [
            int(r.name.split("_")[-1]) for r in round_dirs if r.name.split("_")[-1].isdigit()
        ]
        validated_rounds = [
            rn for rn in rounds if (c_dir / f"round_{rn}" / f"validation_round_{rn}.json").exists()
        ]
        items.append(
            {
                "campaign_id": c_dir.name,
                "campaign_dir": c_dir,
                "rounds": rounds,
                "validated_rounds": validated_rounds,
                "latest_round": rounds[-1] if rounds else 1,
                "seed_name": latest_manifest.get("seed_name", c_dir.name),
                "seed_raw_sequence": latest_manifest.get("seed_raw_sequence", ""),
                "targeting_mode": latest_manifest.get("targeting_mode", "AMP_FOCUSED"),
                "has_calibrator": resolve_campaign_calibrator_path(c_dir) is not None,
            }
        )
    return items


def load_campaign_round(campaign_dir: Path, round_num: int) -> Dict[str, Any]:
    """Carga los artefactos JSON persistidos de una ronda específica de campaña."""
    c_dir = Path(campaign_dir)
    r_dir = c_dir / f"round_{int(round_num)}"
    out: Dict[str, Any] = {
        "campaign_id": c_dir.name,
        "round_num": int(round_num),
        "round_dir": r_dir,
        "manifest": {},
        "snapshot": [],
        "validation": None,
        "calibration_audit": [],
    }
    man_p = r_dir / "campaign_manifest.json"
    if man_p.exists():
        out["manifest"] = json.loads(man_p.read_text(encoding="utf-8"))
    snap_p = r_dir / "prediction_snapshot.json"
    if snap_p.exists():
        out["snapshot"] = json.loads(snap_p.read_text(encoding="utf-8"))
    val_p = r_dir / f"validation_round_{int(round_num)}.json"
    if val_p.exists():
        out["validation"] = json.loads(val_p.read_text(encoding="utf-8"))
    aud_p = c_dir / "calibration_audit.json"
    if aud_p.exists():
        out["calibration_audit"] = json.loads(aud_p.read_text(encoding="utf-8"))
    return out
