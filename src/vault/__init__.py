"""Paquete modular del Módulo 3 (Bóveda DuckDB/SQLite, clientes HTTP, espacio químico y gráficos)."""

from __future__ import annotations

from src.vault.chemspace import (
    HAS_MINISOM,
    HAS_UMAP,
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
    compute_entry_m1_descriptors,
    normalize_activity_category,
)
from src.vault.sync_clients import (
    HAS_HTTPX,
    AsyncDatabaseSyncClient,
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
