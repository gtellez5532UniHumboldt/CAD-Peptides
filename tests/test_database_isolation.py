"""
Pruebas de DuckDB real, migración desde SQLite heredado, aislamiento de producción,
parseo numérico/categorías y no-fuga en k-NN / UMAP (tests/test_database_isolation.py).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.database_mod3 import (
    DEFAULT_DUCKDB_PATH,
    DEFAULT_SQLITE_PATH,
    AsyncDatabaseSyncClient,
    PeptideVaultDB,
    _safe_float,
    compute_2d_manifold_projection,
    compute_pairwise_identity_pct,
    find_nearest_neighbors,
    normalize_activity_category,
)
from src.ingest_panel0 import get_reference_control_records


def test_real_duckdb_engine_and_zero_prod_pollution(tmp_path):
    prod_sqlite_mtime = DEFAULT_SQLITE_PATH.stat().st_mtime if DEFAULT_SQLITE_PATH.exists() else None
    prod_duck_mtime = DEFAULT_DUCKDB_PATH.stat().st_mtime if DEFAULT_DUCKDB_PATH.exists() else None

    vault_path = tmp_path / "isolated_vault.duckdb"
    vault = PeptideVaultDB(db_path=vault_path)
    assert vault.backend_name == "DuckDB"
    assert vault.use_duckdb is True
    n = vault.ensure_populated()
    assert n >= 50

    # Verificar que el archivo en disco NO es SQLite3 camuflado
    assert vault_path.read_bytes()[:16] != b"SQLite format 3\x00"

    # Verificar cero contaminación de archivos productivos
    if prod_sqlite_mtime is not None:
        assert DEFAULT_SQLITE_PATH.stat().st_mtime == prod_sqlite_mtime
    if prod_duck_mtime is not None:
        assert DEFAULT_DUCKDB_PATH.stat().st_mtime == prod_duck_mtime


def test_legacy_sqlite_named_duckdb_auto_migrates_with_backup(tmp_path):
    legacy_path = tmp_path / "legacy_vault.duckdb"
    conn = sqlite3.connect(str(legacy_path))
    try:
        conn.execute(
            """
            CREATE TABLE reference_peptides (
                sequence TEXT PRIMARY KEY, db_id TEXT, name TEXT, source_db TEXT,
                activity_category TEXT, target_organisms TEXT,
                reported_mic_um REAL, reported_ic50_um REAL, reported_hc50_um REAL
            );
            """
        )
        conn.execute(
            "INSERT INTO reference_peptides VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("GFLKAIKHVGKAVGKAALKAVKK", "LEG_1", "LegacyN4", "DBAASP", "Dual AMP+ACP", "E. coli", 4.0, 8.0, 145.0),
        )
        conn.commit()
    finally:
        conn.close()
    assert legacy_path.read_bytes()[:16] == b"SQLite format 3\x00"

    vault = PeptideVaultDB(db_path=legacy_path)
    bak_path = legacy_path.with_suffix(".legacy_sqlite.bak")
    assert bak_path.exists()
    assert legacy_path.read_bytes()[:16] != b"SQLite format 3\x00"
    df = vault.load_dataframe()
    assert "LegacyN4" in set(df["name"])


def test_modification_aware_deduplication_and_activity_numeric_parsing(tmp_path):
    assert normalize_activity_category("low hemolysis AMP") == "AMP"
    assert normalize_activity_category("non-toxic ACP") == "ACP"
    assert normalize_activity_category("strong hemolytic peptide") == "Hemolytic/Toxic"
    assert _safe_float("5-10 uM") == pytest.approx(7.5, abs=1e-3)
    assert _safe_float("> 120 uM") == pytest.approx(120.0, abs=1e-3)
    assert _safe_float("10 ug/mL", mw_da=2000.0) == pytest.approx(5.0, abs=1e-3)

    vault = PeptideVaultDB(db_path=tmp_path / "mod_dedup.duckdb")
    added = vault.ingest_raw_records(
        [
            {"db_id": "A1", "name": "Native", "sequence": "GFLKAIKHVGKAVGKAALKAVKK", "source_db": "TEST", "activity_category": "AMP"},
            {"db_id": "A2", "name": "Amidated", "sequence": "Ac-GFLKAIKHVGKAVGKAALKAVKK-NH2", "source_db": "TEST", "activity_category": "AMP"},
        ]
    )
    assert added == 2
    df = vault.load_dataframe()
    assert len(df[df["sequence"] == "GFLKAIKHVGKAVGKAALKAVKK"]) == 2


def test_db_fit_umap_coordinates_are_invariant_to_active_pool(tmp_path):
    vault = PeptideVaultDB(db_path=tmp_path / "umap_inv.duckdb")
    df_db = vault.load_dataframe()
    ctrls = get_reference_control_records()

    proj_a, lbl_a = compute_2d_manifold_projection(df_db, ctrls[:1], method="umap", random_state=42)
    proj_b, lbl_b = compute_2d_manifold_projection(df_db, ctrls, method="umap", random_state=42)

    assert "UMAP" in lbl_a and "UMAP" in lbl_b
    coords_a = proj_a[~proj_a["is_pool"]][["proj_x", "proj_y"]].to_numpy()
    coords_b = proj_b[~proj_b["is_pool"]][["proj_x", "proj_y"]].to_numpy()
    assert np.allclose(coords_a, coords_b, atol=1e-6)


def test_true_aligned_identity_and_mocked_dbaasp_v3_sync(tmp_path, monkeypatch):
    # Identidad exacta en 2 mutaciones de 23 aa = 21/23 = 91.3%
    assert compute_pairwise_identity_pct("GFLKAIKHVGKAVGKAALKAVKK", "GFLKVPKHVGKAVGKAALKAVKK") == pytest.approx(91.3, abs=0.2)

    vault = PeptideVaultDB(db_path=tmp_path / "live_mock.duckdb")
    client = AsyncDatabaseSyncClient(vault, timeout_sec=2.0)

    async def _mock_dbaasp(http_client, limit=25):
        return (
            [
                {
                    "db_id": "DBAASP_777",
                    "name": "MockAMP",
                    "sequence": "KLAKLAKKFLKLLKKV",
                    "source_db": "DBAASP",
                    "activity_category": "AMP",
                    "target_organisms": "Gram-",
                }
            ],
            "DBAASP REST v3 OK (1 secuencias recibidas)",
        )

    monkeypatch.setattr(client, "_fetch_dbaasp_async", _mock_dbaasp)
    res = client.sync_all_blocking(max_remote_records=5)
    assert res["used_fallback"] is False
    assert res["remote_live_count"] == 1
    df = vault.load_dataframe()
    row = df[df["name"] == "MockAMP"].iloc[0]
    assert row["activity_category"] == "AMP"
