"""Orquestador principal `run_autopilot_round` del flujo DBTL."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.autopilot.campaign_io import export_campaign_round_bundle
from src.autopilot.models import (
    AutopilotConfig,
    AutopilotRoundResult,
    BatchMemberSpec,
    _generate_campaign_id,
)
from src.autopilot.stages import (
    _compose_experimental_batch,
    _fold_3d_record_with_fallback,
    _generate_adaptive_candidates,
    _run_multifidelity_funnel,
    diagnose_seed_bottlenecks,
)
from src.database_mod3 import PeptideVaultDB
from src.descriptors_mod1 import enrich_peptide_record
from src.functional_mod2 import (
    evaluate_pool_with_external_predictors,
    evaluate_pool_with_plm_conformal,
    fuse_functional_predictions,
)
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import FilterConfig, PeptideRecord
from src.structure_3d import Structure3DReport

logger = logging.getLogger(__name__)


def _load_campaign_calibrator(
    config: AutopilotConfig,
    campaign_id: str,
    warnings: List[str],
) -> Optional[Any]:
    from src.exceptions import ArtifactIntegrityError
    from src.wetlab_calibration import FamilyCalibrator, resolve_campaign_calibrator_path

    cal_path = config.family_calibrator_path or resolve_campaign_calibrator_path(
        Path(config.campaigns_root) / campaign_id
    )
    if cal_path is None or not Path(cal_path).exists():
        return None
    try:
        return FamilyCalibrator.load(Path(cal_path), require_manifest=True)
    except ArtifactIntegrityError as exc:
        warnings.append(f"Error de integridad al verificar FamilyCalibrator ({exc}); omitiendo calibrador.")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        warnings.append(f"No se pudo cargar FamilyCalibrator ({exc}); continuando sin calibrador previo.")
    return None


def _audit_seed_record(
    config: AutopilotConfig,
    filter_cfg: FilterConfig,
    monomer_dict: Dict[str, Any],
    vault_db: Optional[PeptideVaultDB],
    conformal_suite: Optional[Any],
    plm_engine: Optional[Any],
    calibrator: Optional[Any],
    warnings: List[str],
) -> Tuple[PeptideRecord, Optional[pd.DataFrame], Any]:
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
    return seed_rec, vault_df, diagnosis


def _ensure_batch_3d_folded(
    batch_members: Sequence[BatchMemberSpec],
    reports_3d: Dict[str, Structure3DReport],
    config: AutopilotConfig,
    warnings: List[str],
) -> None:
    if not config.enable_3d_validation:
        return
    for m in batch_members:
        if m.record.id not in reports_3d:
            rep = _fold_3d_record_with_fallback(m.record, config.structure_3d_backend, warnings)
            reports_3d[m.record.id] = rep
            m.structure_3d_summary = rep.to_summary_dict()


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
    calibrator = _load_campaign_calibrator(config, campaign_id, warnings)

    t0 = time.perf_counter()
    if progress_callback:
        progress_callback("Etapa 0: Ingestando y auditando secuencia semilla...", 0.08)
    seed_rec, vault_df, diagnosis = _audit_seed_record(
        config=config,
        filter_cfg=filter_cfg,
        monomer_dict=monomer_dict,
        vault_db=vault_db,
        conformal_suite=conformal_suite,
        plm_engine=plm_engine,
        calibrator=calibrator,
        warnings=warnings,
    )
    timings["stage0_seed_audit"] = round(time.perf_counter() - t0, 3)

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
    _ensure_batch_3d_folded(batch_members, reports_3d, config, warnings)
    timings["stage3_batch_compose"] = round(time.perf_counter() - t3, 3)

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
    manifest_p = exported["manifest"]
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest_data["stage_timings_sec"] = dict(timings)
    manifest_p.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_callback:
        progress_callback(f"Ronda {config.round_num} completada ✅ ({len(batch_members)} péptidos).", 1.0)
    return result
