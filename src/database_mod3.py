"""
Módulo 3: Bases de Datos Públicas, Caché Analítico Local y Topología del Espacio Químico (src/database_mod3.py).

Fachada de compatibilidad sobre el paquete modular `src.vault`.
"""

from __future__ import annotations

from src.vault.chemspace import (
    _GLOBAL_IDENTITY_ALIGNER,
    HAS_MINISOM,
    HAS_UMAP,
    _compute_experimental_evidence_weight,
    _stratified_subsample_vault_df,
    compute_2d_manifold_projection,
    compute_kde_embedding_hotspots,
    compute_levenshtein_distance,
    compute_pairwise_identity_pct,
    compute_som_grid_analysis,
    find_nearest_neighbors,
)
from src.vault.plots import (
    plot_chemical_space_manifold_2d,
    plot_kde_chemical_space_hotspots,
    plot_knn_distance_comparison,
    plot_som_kohonen_map,
)
from src.vault.store_duckdb import (
    _VAULT_COLUMNS,
    ACTIVITY_CATEGORY_COLORS,
    CLEAN_AA_SET,
    DB_DESCRIPTOR_COLUMNS,
    DBS_RAW_DIR,
    DEFAULT_DUCKDB_PATH,
    DEFAULT_KNN_FEATURES,
    DEFAULT_SQLITE_PATH,
    HAS_DUCKDB,
    PROJECT_ROOT,
    PeptideVaultDB,
    _clean_canonical_sequence,
    _extract_sequence_and_mod_signature,
    _safe_float,
    compute_entry_m1_descriptors,
    normalize_activity_category,
)
from src.vault.sync_clients import (
    _CANCER_TARGET_HINTS,
    HAS_HTTPX,
    AsyncDatabaseSyncClient,
    _format_dbaasp_sequence,
    parse_dbaasp_peptide_card,
)

__all__ = [
    "ACTIVITY_CATEGORY_COLORS",
    "AsyncDatabaseSyncClient",
    "CLEAN_AA_SET",
    "DB_DESCRIPTOR_COLUMNS",
    "DBS_RAW_DIR",
    "DEFAULT_DUCKDB_PATH",
    "DEFAULT_KNN_FEATURES",
    "DEFAULT_SQLITE_PATH",
    "HAS_DUCKDB",
    "HAS_HTTPX",
    "HAS_MINISOM",
    "HAS_UMAP",
    "PROJECT_ROOT",
    "PeptideVaultDB",
    "_CANCER_TARGET_HINTS",
    "_GLOBAL_IDENTITY_ALIGNER",
    "_VAULT_COLUMNS",
    "_clean_canonical_sequence",
    "_compute_experimental_evidence_weight",
    "_extract_sequence_and_mod_signature",
    "_format_dbaasp_sequence",
    "_safe_float",
    "_stratified_subsample_vault_df",
    "compute_2d_manifold_projection",
    "compute_entry_m1_descriptors",
    "compute_kde_embedding_hotspots",
    "compute_levenshtein_distance",
    "compute_pairwise_identity_pct",
    "compute_som_grid_analysis",
    "find_nearest_neighbors",
    "normalize_activity_category",
    "parse_dbaasp_peptide_card",
    "plot_chemical_space_manifold_2d",
    "plot_kde_chemical_space_hotspots",
    "plot_knn_distance_comparison",
    "plot_som_kohonen_map",
]
