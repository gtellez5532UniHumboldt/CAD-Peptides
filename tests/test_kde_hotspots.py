"""
Pruebas aisladas para Fase 3 — Espacio Químico Robusto KDE + Convex Hull AD (src/database_mod3.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from src.database_mod3 import (
    PeptideVaultDB,
    compute_kde_embedding_hotspots,
    plot_kde_chemical_space_hotspots,
)
from src.embeddings_plm import PLMEmbeddingEngine
from src.ingest_panel0 import get_reference_control_records


def _make_isolated_vault(tmp_path: Path) -> PeptideVaultDB:
    vault = PeptideVaultDB(db_path=tmp_path / "vault_kde.duckdb")
    vault.ensure_populated()
    return vault


def test_kde_hotspots_strictly_inside_convex_hull_and_leak_free(tmp_path: Path) -> None:
    vault = _make_isolated_vault(tmp_path)
    df_db = vault.load_dataframe()
    controls = get_reference_control_records()

    res_a = compute_kde_embedding_hotspots(
        db_df=df_db,
        pool_records=controls[:2],
        method="pca",
        use_plm_embeddings=False,
        targeting_mode="MIXED_DUAL",
        grid_resolution=28,
        min_neighbors=3,
        max_hotspots=6,
        random_state=42,
    )
    res_b = compute_kde_embedding_hotspots(
        db_df=df_db,
        pool_records=controls,
        method="pca",
        use_plm_embeddings=False,
        targeting_mode="MIXED_DUAL",
        grid_resolution=28,
        min_neighbors=3,
        max_hotspots=6,
        random_state=42,
    )

    proj_a = res_a["proj_df"]
    proj_b = res_b["proj_df"]
    db_a = proj_a[~proj_a["is_pool"]].reset_index(drop=True)
    db_b = proj_b[~proj_b["is_pool"]].reset_index(drop=True)

    # Cero fuga de datos: las coordenadas de DB deben ser idénticas sin importar el pool
    assert np.allclose(db_a["proj_x"].to_numpy(), db_b["proj_x"].to_numpy(), atol=1e-6)
    assert np.allclose(db_a["proj_y"].to_numpy(), db_b["proj_y"].to_numpy(), atol=1e-6)

    # Todos los hotspots detectados deben quedar estrictamente dentro del Convex Hull de DB
    db_pts = db_a[["proj_x", "proj_y"]].to_numpy(dtype=float)
    hull = ConvexHull(db_pts)
    del_hull = Delaunay(db_pts[hull.vertices])

    hotspots = res_b["hotspots"]
    assert len(hotspots) >= 1
    for hs in hotspots:
        pt = np.array([[hs.proj_x, hs.proj_y]], dtype=float)
        assert int(del_hull.find_simplex(pt)[0]) >= 0
        assert 0.45 <= hs.potential_score <= 1.0
        assert "net_charge_ph7_4" in hs.target_descriptors
        assert "mu_h" in hs.target_descriptors
        assert len(hs.nearest_known_peptides) >= 1

    fig = plot_kde_chemical_space_hotspots(res_b, surface_mode="potential")
    assert len(fig.data) >= 4


def test_kde_hotspots_with_plm_embeddings_isolated_cache(tmp_path: Path) -> None:
    vault = _make_isolated_vault(tmp_path)
    df_db = vault.load_dataframe().head(24).copy()
    controls = get_reference_control_records()[:2]

    engine = PLMEmbeddingEngine(cache_path=tmp_path / "esm2_kde_test.duckdb")

    res = compute_kde_embedding_hotspots(
        db_df=df_db,
        pool_records=controls,
        method="umap",
        use_plm_embeddings=True,
        engine=engine,
        targeting_mode="ACP_FOCUSED",
        grid_resolution=24,
        min_neighbors=3,
        max_hotspots=5,
        random_state=42,
    )
    assert res["used_plm"] is True
    assert "KDE/ConvexHull" in res["method_label"]
    assert not res["proj_df"].empty
    assert res["hull_xy"].shape[0] >= 4
