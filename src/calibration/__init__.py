"""Paquete modular de validación experimental y calibración wet-lab específica de familia."""

from __future__ import annotations

from src.calibration.calibrator import (
    EndpointCalibrationState,
    FamilyCalibrator,
    _collect_campaign_matched_pairs,
    ingest_campaign_wetlab_results,
)
from src.calibration.metrics import (
    DEFAULT_CALIBRATOR_FILENAME,
    ENDPOINT_CHANNEL_KEYS,
    FAMILY_CALIBRATOR_SCHEMA_VERSION,
    LEGACY_CALIBRATOR_FILENAME,
    SEED_DELTA_FEATURE_NAMES,
    censored_log10_abs_error,
    censored_log10_signed_residual,
    censored_spearman,
    channel_value_to_log10_um,
    check_conformal_coverage,
    ic50_um_to_acp_score,
    mic_um_to_prob,
    prob_to_ic50_um,
    prob_to_mic_um,
    resolve_campaign_calibrator_path,
)
from src.calibration.scorecard import (
    FamilyValidationScorecard,
    _build_seed_delta_vector,
    _consolidate_peptide_assays,
    _extract_seed_features_dict,
    _match_snapshot_and_observations,
    _record_to_snapshot_like,
    evaluate_family_validation_scorecard,
)

__all__ = [
    "DEFAULT_CALIBRATOR_FILENAME",
    "ENDPOINT_CHANNEL_KEYS",
    "FAMILY_CALIBRATOR_SCHEMA_VERSION",
    "LEGACY_CALIBRATOR_FILENAME",
    "SEED_DELTA_FEATURE_NAMES",
    "EndpointCalibrationState",
    "FamilyCalibrator",
    "FamilyValidationScorecard",
    "_build_seed_delta_vector",
    "_collect_campaign_matched_pairs",
    "_consolidate_peptide_assays",
    "_extract_seed_features_dict",
    "_match_snapshot_and_observations",
    "_record_to_snapshot_like",
    "censored_log10_abs_error",
    "censored_log10_signed_residual",
    "censored_spearman",
    "channel_value_to_log10_um",
    "check_conformal_coverage",
    "evaluate_family_validation_scorecard",
    "ic50_um_to_acp_score",
    "ingest_campaign_wetlab_results",
    "mic_um_to_prob",
    "prob_to_ic50_um",
    "prob_to_mic_um",
    "resolve_campaign_calibrator_path",
]
