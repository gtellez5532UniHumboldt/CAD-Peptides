"""Etapas internas del agente Autopilot DBTL (diagnóstico, generación, embudo y composición)."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.active_learning import (
    ActiveLearningCandidate,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
)
from src.autopilot.models import (
    AutopilotConfig,
    BatchMemberSpec,
    SeedDiagnosisReport,
    _describe_chemical_diff,
    record_respects_chemical_space,
)
from src.database_mod3 import find_nearest_neighbors
from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import (
    evaluate_pool_with_external_predictors,
    evaluate_pool_with_plm_conformal,
    fuse_functional_predictions,
)
from src.ingest_panel0 import (
    deduplicate_records_by_chemistry,
    format_modified_sequence,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.mutator.alphabet import HAS_PYMOO
from src.mutator.infill_nsga import run_infill_mutator_nsga2
from src.mutator.intention_engine import run_physicochemical_intention_mutator
from src.structure_3d import Structure3DReport, attach_structure_3d_to_record, predict_structure_3d

logger = logging.getLogger(__name__)


def _compute_seed_bottlenecks(
    seed_record: PeptideRecord,
    filter_cfg: FilterConfig,
) -> Dict[str, float]:
    d = seed_record.descriptors
    h = seed_record.helical
    f = seed_record.functional
    dev = seed_record.developability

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

    return {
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


def _plan_seed_actions(bottlenecks: Dict[str, float], mode: str) -> List[str]:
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
    return actions


def _fetch_nearest_vault_hits(
    seed_record: PeptideRecord,
    vault_df: Optional[pd.DataFrame],
) -> List[Dict[str, Any]]:
    hits_out: List[Dict[str, Any]] = []
    if vault_df is None or vault_df.empty:
        return hits_out
    try:
        for nh in find_nearest_neighbors(seed_record, vault_df, k=3):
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
    return hits_out


def diagnose_seed_bottlenecks(
    seed_record: PeptideRecord,
    filter_cfg: FilterConfig,
    vault_df: Optional[pd.DataFrame] = None,
) -> SeedDiagnosisReport:
    """Cuantifica los cuellos de botella de la secuencia semilla en [0, 1] y propone acciones."""
    d = seed_record.descriptors
    mode = getattr(filter_cfg, "targeting_mode", "AMP_FOCUSED")
    bottlenecks = _compute_seed_bottlenecks(seed_record, filter_cfg)

    def _rank_key(item: Tuple[str, float]) -> float:
        k, v = item
        if k == "low_acp_potency" and mode == "AMP_FOCUSED":
            return v * 0.35
        if k == "low_amp_potency" and mode == "ACP_FOCUSED":
            return v * 0.35
        return v

    primary = [k for k, v in sorted(bottlenecks.items(), key=_rank_key, reverse=True) if v >= 0.20]
    actions = _plan_seed_actions(bottlenecks, mode)
    hits_out = _fetch_nearest_vault_hits(seed_record, vault_df)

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


def _collect_truncation_candidates(
    seed_record: PeptideRecord,
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    monomer_dict: Dict[str, Any],
) -> Tuple[List[PeptideRecord], List[PeptideRecord]]:
    raw_pool: List[PeptideRecord] = []
    working_seeds: List[PeptideRecord] = [seed_record]
    if not (config.enable_truncation and seed_record.descriptors.length > 24 and not config.locked_positions):
        return raw_pool, working_seeds

    for mode_tr in ("transmembrane_pore", "carpet_surface"):
        tr_cands = sliding_window_truncation(
            seed_record,
            mechanism_mode=mode_tr,
            monomer_dict=monomer_dict,
        )
        if not tr_cands:
            continue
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
    return raw_pool, working_seeds


def _collect_motor_a_candidates(
    seed_record: PeptideRecord,
    working_seeds: Sequence[PeptideRecord],
    diagnosis: SeedDiagnosisReport,
    locked: Sequence[int],
    max_mut: int,
    d_aa_allowed_now: bool,
    filter_cfg: FilterConfig,
    monomer_dict: Dict[str, Any],
    plm_engine: Optional[Any],
) -> List[PeptideRecord]:
    motor_a_modes: List[str] = ["increase_cationicity_polar", "modulate_apolar_hydrophobicity"]
    if diagnosis.bottlenecks.get("low_amphipathicity", 0.0) >= 0.25:
        motor_a_modes.append("maximize_amphipathicity_muh")
    if diagnosis.bottlenecks.get("proteolysis_vulnerability", 0.0) >= 0.25:
        motor_a_modes.append("extend_half_life_cavaco")
    if d_aa_allowed_now:
        motor_a_modes.append("diastereomeric_d_scan_apolar")
    if plm_engine is not None and getattr(plm_engine, "backend_mode", "") != "AA_Composition_Fallback":
        motor_a_modes.append("esm2_evolutionary_guided")

    collected: List[PeptideRecord] = []
    for w_seed in working_seeds[:2]:
        eff_locks = list(locked) if w_seed.id == seed_record.id else []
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
                collected.extend(mc.record for mc in cands_a)
            except Exception:
                logger.debug("Fallo en Motor A (%s)", intent, exc_info=True)
    return collected


def _collect_motor_b_candidates(
    seed_record: PeptideRecord,
    diagnosis: SeedDiagnosisReport,
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    monomer_dict: Dict[str, Any],
    vault_df: Optional[pd.DataFrame],
    conformal_suite: Optional[Any],
    plm_engine: Optional[Any],
    max_mut: int,
) -> List[PeptideRecord]:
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
    alpha_mode = config.chemical_space.resolve_motor_b_alphabet_mode(diagnosis)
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

    collected: List[PeptideRecord] = []
    for obj_mode, tx, ty in runs_b_specs:
        try:
            res_b = run_infill_mutator_nsga2(
                seed_record=seed_record,
                x_col="net_charge_ph7_4",
                y_col="mu_h",
                target_x=tx,
                target_y=ty,
                max_mutations=max_mut,
                locked_positions=list(config.locked_positions),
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
            collected.extend(mc.record for mc in res_b.get("all_candidates", [])[:20])
        except Exception:
            logger.debug("Fallo en Motor B (%s)", obj_mode, exc_info=True)
    return collected


def _collect_terminal_cap_candidates(
    seed_record: PeptideRecord,
    raw_pool: Sequence[PeptideRecord],
    chem: Any,
    monomer_dict: Dict[str, Any],
    filter_cfg: FilterConfig,
) -> List[PeptideRecord]:
    if not (chem.allow_c_term_amidation or chem.allow_n_term_acetylation):
        return []
    base_for_caps = [seed_record] + sorted(
        [r for r in raw_pool if r.canonical_sequence != seed_record.canonical_sequence],
        key=lambda r: -r.functional.desirability_score,
    )[:5]
    cap_variants: List[PeptideRecord] = []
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
                cap_variants.append(v_nh2)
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
                cap_variants.append(v_ac)
    return cap_variants


def _filter_chemical_compliant(
    raw_pool: Sequence[PeptideRecord],
    seed_record: PeptideRecord,
    chem: Any,
    d_aa_allowed_now: bool,
    locked: Sequence[int],
    max_mut: int,
) -> List[PeptideRecord]:
    compliant: List[PeptideRecord] = []
    for cand in raw_pool:
        if len(cand.canonical_sequence) == len(seed_record.canonical_sequence):
            if record_respects_chemical_space(
                rec=cand,
                seed_record=seed_record,
                chem_space=chem,
                d_aa_allowed_now=d_aa_allowed_now,
                locked_positions=locked,
                max_mutations=max_mut,
            ):
                compliant.append(cand)
        else:
            if cand.chem_info.n_term_mod == "Ac" and not chem.allow_n_term_acetylation:
                continue
            if cand.chem_info.c_term_mod == "NH2" and not chem.allow_c_term_amidation:
                continue
            compliant.append(cand)
    return compliant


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

    raw_pool, working_seeds = _collect_truncation_candidates(
        seed_record=seed_record,
        config=config,
        filter_cfg=filter_cfg,
        monomer_dict=monomer_dict,
    )
    raw_pool.extend(
        _collect_motor_a_candidates(
            seed_record=seed_record,
            working_seeds=working_seeds,
            diagnosis=diagnosis,
            locked=locked,
            max_mut=max_mut,
            d_aa_allowed_now=d_aa_allowed_now,
            filter_cfg=filter_cfg,
            monomer_dict=monomer_dict,
            plm_engine=plm_engine,
        )
    )
    raw_pool.extend(
        _collect_motor_b_candidates(
            seed_record=seed_record,
            diagnosis=diagnosis,
            config=config,
            filter_cfg=filter_cfg,
            monomer_dict=monomer_dict,
            vault_df=vault_df,
            conformal_suite=conformal_suite,
            plm_engine=plm_engine,
            max_mut=max_mut,
        )
    )
    raw_pool.extend(
        _collect_terminal_cap_candidates(
            seed_record=seed_record,
            raw_pool=raw_pool,
            chem=chem,
            monomer_dict=monomer_dict,
            filter_cfg=filter_cfg,
        )
    )

    compliant = _filter_chemical_compliant(
        raw_pool=raw_pool,
        seed_record=seed_record,
        chem=chem,
        d_aa_allowed_now=d_aa_allowed_now,
        locked=locked,
        max_mut=max_mut,
    )
    unique_pool, _ = deduplicate_records_by_chemistry([seed_record], compliant)
    return unique_pool


def _fold_3d_record_with_fallback(
    rec: PeptideRecord,
    backend: str,
    warnings: List[str],
) -> Structure3DReport:
    try:
        rep = predict_structure_3d(
            record=rec,
            backend=backend,
            allow_network=(backend == "auto"),
        )
    except Exception as exc:
        warnings.append(f"Plegamiento 3D falló para {rec.name} ({exc}); usando idealizado.")
        rep = predict_structure_3d(record=rec, backend="idealized", allow_network=False)
    attach_structure_3d_to_record(rec, rep)
    return rep


def _run_3d_validation_stage(
    records: Sequence[PeptideRecord],
    config: AutopilotConfig,
    reports_3d: Dict[str, Structure3DReport],
    warnings: List[str],
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> None:
    if not config.enable_3d_validation:
        return
    if progress_cb:
        progress_cb(
            f"Etapa 2.4: Validación estructural 3D Top-{len(records)} ({config.structure_3d_backend})...",
            0.78,
        )
    for rec in records:
        reports_3d[rec.id] = _fold_3d_record_with_fallback(rec, config.structure_3d_backend, warnings)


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

    filtered_l1 = [r for r in candidates if r.functional.anti_reward_hack_penalty <= 0.48] or list(candidates)
    filtered_l1.sort(
        key=lambda r: (
            r.functional.passes_exclusion_filters,
            r.developability.developability_pass,
            r.functional.desirability_score,
        ),
        reverse=True,
    )
    top_l1 = filtered_l1[:36]

    eval_pool = [seed_record] + top_l1
    if conformal_suite is not None and getattr(conformal_suite, "is_fitted", False):
        if progress_cb:
            progress_cb("Etapa 2.2: Evaluando Conformal PLM 90% y Dominio de Aplicabilidad...", 0.45)
        try:
            evaluate_pool_with_plm_conformal(
                eval_pool, conformal_suite=conformal_suite, filter_cfg=filter_cfg, engine=plm_engine
            )
        except Exception as exc:
            warnings.append(f"Conformal PLM omitido en embudo: {exc}")

    def _funnel_rank_key(r: PeptideRecord) -> float:
        d_nom = float(r.functional.desirability_score)
        d_con = float(r.functional.conservative_desirability or d_nom)
        return -(0.65 * d_nom + 0.35 * d_con)

    top_l2_cands = sorted(top_l1, key=_funnel_rank_key)[:20]
    stage3_pool = [seed_record] + top_l2_cands
    if config.enable_published_models:
        if progress_cb:
            progress_cb("Etapa 2.3: Ejecutando modelos publicados locales (Macrel/PyAMPA/MTL/HemoPI2/ToxinPred3)...", 0.62)
        try:
            evaluate_pool_with_external_predictors(
                stage3_pool, filter_cfg=filter_cfg, use_cache=True, family_calibrator=family_calibrator
            )
        except Exception as exc:
            warnings.append(f"Modelos publicados locales fallaron ({exc}); usando PLM/QSAR.")

    if family_calibrator is not None and getattr(family_calibrator, "is_fitted", False):
        for rec in stage3_pool:
            if not rec.functional.calibrated_by_family_id:
                fuse_functional_predictions(record=rec, filter_cfg=filter_cfg, family_calibrator=family_calibrator)

    top_l3_cands = sorted(top_l2_cands, key=_funnel_rank_key)[:12]
    _run_3d_validation_stage([seed_record] + top_l3_cands, config, reports_3d, warnings, progress_cb=progress_cb)
    return top_l2_cands, reports_3d, warnings


def _select_al_batch_role(
    pool: Sequence[PeptideRecord],
    n_slots: int,
    strategy: str,
    role_name: str,
    rationale_prefix: str,
    seed_record: PeptideRecord,
    rec_by_id: Dict[str, PeptideRecord],
    reports_3d: Dict[str, Structure3DReport],
    filter_cfg: FilterConfig,
    plm_engine: Optional[Any],
    start_rank: int,
    chosen_ids: set[str],
) -> List[BatchMemberSpec]:
    if n_slots <= 0 or not pool:
        return []
    ranked: List[ActiveLearningCandidate] = rank_candidates_active_learning(
        records=pool,
        batch_size=min(n_slots, len(pool)),
        strategy=strategy,
        targeting_mode=filter_cfg.targeting_mode,
        engine=plm_engine,
    )
    picked = [c for c in ranked if c.selected_for_batch][:n_slots]
    specs: List[BatchMemberSpec] = []
    for offset, al_c in enumerate(picked):
        rec = rec_by_id[al_c.record_id]
        diffs, can_ham, _, _ = _describe_chemical_diff(seed_record, rec)
        rep_3d = reports_3d.get(rec.id)
        specs.append(
            BatchMemberSpec(
                role=role_name,
                batch_rank=start_rank + offset,
                record=rec,
                mutations_from_seed=diffs,
                hamming_to_seed=can_ham,
                engine_source=rec.origin_module,
                selection_rationale=f"{rationale_prefix} | {al_c.rationale}",
                structure_3d_summary=rep_3d.to_summary_dict() if rep_3d else None,
            )
        )
        chosen_ids.add(rec.id)
    return specs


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

    members.extend(
        _select_al_batch_role(
            pool=dedup_cands,
            n_slots=n_exploit,
            strategy="exploitation",
            role_name="EXPLOIT_TOP",
            rationale_prefix="Explotación MaxMin",
            seed_record=seed_record,
            rec_by_id=rec_by_id,
            reports_3d=reports_3d,
            filter_cfg=filter_cfg,
            plm_engine=plm_engine,
            start_rank=len(members) + 1,
            chosen_ids=chosen_ids,
        )
    )
    remaining_cands = [r for r in dedup_cands if r.id not in chosen_ids]
    members.extend(
        _select_al_batch_role(
            pool=remaining_cands,
            n_slots=n_explore,
            strategy="exploration",
            role_name="EXPLORE_UNCERTAIN",
            rationale_prefix="Sonda Exploración / Calibración",
            seed_record=seed_record,
            rec_by_id=rec_by_id,
            reports_3d=reports_3d,
            filter_cfg=filter_cfg,
            plm_engine=plm_engine,
            start_rank=len(members) + 1,
            chosen_ids=chosen_ids,
        )
    )
    return members
