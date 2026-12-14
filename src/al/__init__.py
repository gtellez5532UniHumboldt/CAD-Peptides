"""Paquete modular de Active Learning multiobjetivo, bitácora wet-lab y Optuna BO."""

from __future__ import annotations

from src.al.acquisition import plot_active_learning_pareto, rank_candidates_active_learning
from src.al.bayesian_bo import HAS_OPTUNA, suggest_bayesian_descriptor_targets
from src.al.csv_ingest import (
    _geometric_mean,
    _infer_category_from_assays,
    _normalize_assay_type,
    _parse_censored_value,
    apply_wetlab_evidence_to_pool,
    generate_wetlab_assay_template_csv,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    summarize_wetlab_by_peptide,
)
from src.al.excel_template import (
    HAS_OPENPYXL,
    build_wetlab_example_workbook_bytes,
    excel_bytes_to_csv_text,
)
from src.al.wetlab_log import (
    _WETLAB_EXTRA_COLUMNS,
    _WETLAB_MIGRATIONS,
    AL_STRATEGIES,
    BAYESIAN_TARGET_FEATURES,
    DEFAULT_WETLAB_DB_PATH,
    HAS_DUCKDB,
    PROJECT_ROOT,
    ActiveLearningCandidate,
    BayesianTargetSuggestion,
    WetLabAssayLog,
    WetLabAssayRecord,
)

__all__ = [
    "AL_STRATEGIES",
    "BAYESIAN_TARGET_FEATURES",
    "DEFAULT_WETLAB_DB_PATH",
    "HAS_DUCKDB",
    "HAS_OPENPYXL",
    "HAS_OPTUNA",
    "PROJECT_ROOT",
    "_WETLAB_EXTRA_COLUMNS",
    "_WETLAB_MIGRATIONS",
    "ActiveLearningCandidate",
    "BayesianTargetSuggestion",
    "WetLabAssayLog",
    "WetLabAssayRecord",
    "_geometric_mean",
    "_infer_category_from_assays",
    "_normalize_assay_type",
    "_parse_censored_value",
    "apply_wetlab_evidence_to_pool",
    "build_wetlab_example_workbook_bytes",
    "excel_bytes_to_csv_text",
    "generate_wetlab_assay_template_csv",
    "ingest_wetlab_results_to_vault",
    "parse_wetlab_assay_csv",
    "plot_active_learning_pareto",
    "rank_candidates_active_learning",
    "suggest_bayesian_descriptor_targets",
    "summarize_wetlab_by_peptide",
]
