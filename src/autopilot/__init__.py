"""Paquete modular del Agente Automático Autopilot DBTL (`src/autopilot/`)."""

from __future__ import annotations

from src.autopilot.campaign_io import (
    _build_snapshot_row,
    export_campaign_round_bundle,
    list_campaigns,
    load_campaign_round,
)
from src.autopilot.models import (
    DEFAULT_CAMPAIGNS_ROOT,
    PROJECT_ROOT,
    AutopilotConfig,
    AutopilotRoundResult,
    BatchMemberSpec,
    ChemicalSpaceOptions,
    SeedDiagnosisReport,
    _describe_chemical_diff,
    _generate_campaign_id,
    _slugify_campaign_seed,
    record_respects_chemical_space,
)
from src.autopilot.runner import run_autopilot_round
from src.autopilot.stages import (
    _compose_experimental_batch,
    _create_cap_variant,
    _generate_adaptive_candidates,
    _run_multifidelity_funnel,
    diagnose_seed_bottlenecks,
)

__all__ = [
    "DEFAULT_CAMPAIGNS_ROOT",
    "PROJECT_ROOT",
    "AutopilotConfig",
    "AutopilotRoundResult",
    "BatchMemberSpec",
    "ChemicalSpaceOptions",
    "SeedDiagnosisReport",
    "_build_snapshot_row",
    "_compose_experimental_batch",
    "_create_cap_variant",
    "_describe_chemical_diff",
    "_generate_adaptive_candidates",
    "_generate_campaign_id",
    "_run_multifidelity_funnel",
    "_slugify_campaign_seed",
    "diagnose_seed_bottlenecks",
    "export_campaign_round_bundle",
    "list_campaigns",
    "load_campaign_round",
    "record_respects_chemical_space",
    "run_autopilot_round",
]
