"""Utilidades compartidas de almacenamiento versionado, migraciones e integridad de artefactos."""

from __future__ import annotations

from src.storage.artifacts import (
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    compute_file_sha256,
    load_verified_joblib,
    manifest_path_for,
    save_verified_joblib,
    validate_path_within_root,
    verify_artifact_manifest,
    write_artifact_manifest,
)
from src.storage.migrations import (
    Migration,
    apply_migrations,
    build_in_placeholders,
    ensure_schema_version_table,
    get_current_schema_version,
    safe_add_columns,
    validate_sql_identifier,
)

__all__ = [
    "ARTIFACT_MANIFEST_SCHEMA_VERSION",
    "Migration",
    "apply_migrations",
    "build_in_placeholders",
    "compute_file_sha256",
    "ensure_schema_version_table",
    "get_current_schema_version",
    "load_verified_joblib",
    "manifest_path_for",
    "safe_add_columns",
    "save_verified_joblib",
    "validate_path_within_root",
    "validate_sql_identifier",
    "verify_artifact_manifest",
    "write_artifact_manifest",
]
