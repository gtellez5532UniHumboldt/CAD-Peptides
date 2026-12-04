"""
Pruebas para sincronización de bases de datos públicas (`DBAASP v3`, `APD3`, `CancerPPD 2.0`),
preservación de datos Wet-Lab, muestreo estratificado M3 y enmascaramiento real de HC50.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pandas as pd

from src.database_mod3 import (
    AsyncDatabaseSyncClient,
    PeptideVaultDB,
    _stratified_subsample_vault_df,
    compute_2d_manifold_projection,
    parse_dbaasp_peptide_card,
)
from src.ml_predictors_mod2 import ConformalPLMPredictorSuite


def test_parse_dbaasp_peptide_card_extracts_mic_ic50_hc50_and_mods() -> None:
    card = {
        "id": 11,
        "dbaaspId": "DBAASPR_11",
        "name": "Test-Dermaseptin",
        "sequence": "ALwKTLLKKVLKAAAK",
        "complexity": {"name": "Monomer"},
        "nTerminus": {"name": "ACT"},
        "cTerminus": {"name": "AMD"},
        "targetGroups": [{"name": "Gram+"}, {"name": "Cancer"}],
        "targetActivities": [
            {
                "activity": 4.0,
                "activityMeasureGroup": {"name": "MIC"},
                "activityMeasureValue": "MIC",
                "targetSpecies": {"name": "Staphylococcus aureus"},
            },
            {
                "activity": 12.5,
                "activityMeasureGroup": {"name": "IC50"},
                "activityMeasureValue": "IC50",
                "targetSpecies": {"name": "HeLa cancer cells"},
            },
        ],
        "hemoliticCytotoxicActivities": [
            {
                "activity": 140.0,
                "activityMeasureForLysisGroup": {"name": "50% Hemolysis"},
                "activityMeasureForLysisValue": "50% Hemolysis",
                "targetCell": {"name": "Human erythrocytes"},
            }
        ],
    }
    parsed = parse_dbaasp_peptide_card(card)
    assert parsed is not None
    assert parsed["sequence"] == "Ac-AL[dW]KTLLKKVLKAAAK-NH2"
    assert parsed["activity_category"] == "Dual AMP+ACP"
    assert parsed["reported_mic_um"] == 4.0
    assert parsed["reported_ic50_um"] == 12.5
    assert parsed["reported_hc50_um"] == 140.0

    multimer = dict(card, complexity={"name": "Multimer"})
    assert parse_dbaasp_peptide_card(multimer) is None


def test_vault_preserves_wetlab_and_enriches_quant_without_overwriting(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    vault = PeptideVaultDB(
        db_path=tmp_path / "vault.duckdb",
        raw_dir=raw_dir,
    )
    vault.ingest_raw_records(
        [
            {
                "db_id": "WL_01",
                "name": "LabLead-1",
                "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                "source_db": "WetLab_DBTL-R1",
                "activity_category": "Dual AMP+ACP",
                "reported_mic_um": 3.5,
                "reported_ic50_um": 7.0,
                "reported_hc50_um": 180.0,
            },
            {
                "db_id": "APD_01",
                "name": "Magainin-like",
                "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
                "source_db": "APD3",
                "activity_category": "AMP",
            },
        ]
    )
    # Intento de actualización pública sobre la misma secuencia WetLab + enriquecimiento de APD_01
    vault.ingest_raw_records(
        [
            {
                "db_id": "DBAASP_999",
                "name": "PublicAlias",
                "sequence": "GFLKAIKHVGKAVGKAALKAVKK",
                "source_db": "DBAASP",
                "activity_category": "AMP",
            },
            {
                "db_id": "CancerPPD_88",
                "name": "Magainin-ACP",
                "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
                "source_db": "CancerPPD",
                "activity_category": "ACP",
                "reported_ic50_um": 14.0,
                "reported_hc50_um": 210.0,
            },
        ],
        enrich_existing=True,
    )
    df = vault.load_dataframe()
    row_wl = df[df["sequence"] == "GFLKAIKHVGKAVGKAALKAVKK"].iloc[0]
    assert row_wl["source_db"] == "WetLab_DBTL-R1"
    assert row_wl["name"] == "LabLead-1"
    assert float(row_wl["reported_hc50_um"]) == 180.0

    row_apd = df[df["sequence"] == "GIGKFLHSAKKFGKAFVGEIMNS"].iloc[0]
    assert row_apd["activity_category"] == "Dual AMP+ACP"
    assert float(row_apd["reported_hc50_um"]) == 210.0


def test_async_fetch_apd3_and_cancerppd_filters_summary_headers(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    vault = PeptideVaultDB(
        db_path=tmp_path / "vault.duckdb",
        raw_dir=raw_dir,
    )
    client_helper = AsyncDatabaseSyncClient(vault)

    apd_fasta = (
        ">Your search led to 2 peptides\n"
        ">AP00001\nGLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV\n"
        ">AP00002\nYVPLPNVPQPGRR\n"
    )
    cp_fasta = ">1001\nFLPLLAGLAANFLPTIICKISYKC\n>1002\nFAKKFAKKFKKFAKKFAKFAFAF\n"

    def _handler(req: httpx.Request) -> httpx.Response:
        if "aps.unmc.edu" in str(req.url):
            return httpx.Response(200, text=apd_fasta)
        if "cancerppd2" in str(req.url):
            return httpx.Response(200, text=cp_fasta)
        return httpx.Response(404)

    async def _run() -> None:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            apd_recs, _ = await client_helper._fetch_apd3_async(client)
            cp_recs, _ = await client_helper._fetch_cancerppd2_async(client)
            assert len(apd_recs) == 2
            assert all(r["source_db"] == "APD3" for r in apd_recs)
            assert len(cp_recs) == 2
            assert all(r["source_db"] == "CancerPPD" and r["activity_category"] == "ACP" for r in cp_recs)

    asyncio.run(_run())


def test_stratified_subsample_and_real_hc50_masking() -> None:
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    rows = []
    for i in range(40):
        seq = aas[i // 20] + aas[i % 20] + "".join(aas[(i + j * 3) % 20] for j in range(16))
        rows.append(
            {
                "entry_key": f"{seq}::CANONICAL",
                "db_id": f"DB_{i}",
                "name": f"Pep_{i}",
                "sequence": seq,
                "source_db": "DBAASP",
                "activity_category": "Hemolytic/Toxic" if i < 15 else "Dual AMP+ACP",
                "reported_mic_um": 4.0 + (i % 5),
                "reported_ic50_um": 10.0 + (i % 6),
                "reported_hc50_um": float(20 + i * 6),  # 40 HC50 reales -> activa strict_vault_masking
                "net_charge_ph7_4": 4.0,
                "mu_h": 0.55,
                "hydrophobic_ratio": 0.45,
                "aliphatic_index": 90.0,
                "boman_index": 0.5,
                "gravy": 0.1,
                "helix_propensity_pct": 70.0,
                "aromaticity": 0.1,
            }
        )
    for i in range(40, 120):
        seq = aas[(i // 20) + 5] + aas[i % 20] + "".join(aas[(i * 3 + j * 7) % 20] for j in range(14))
        rows.append(
            {
                "entry_key": f"{seq}::CANONICAL",
                "db_id": f"APD_{i}",
                "name": f"APD_{i}",
                "sequence": seq,
                "source_db": "APD3",
                "activity_category": "AMP",
                "reported_mic_um": None,
                "reported_ic50_um": None,
                "reported_hc50_um": None,
                "net_charge_ph7_4": 5.0,
                "mu_h": 0.60,
                "hydrophobic_ratio": 0.42,
                "aliphatic_index": 85.0,
                "boman_index": 0.3,
                "gravy": 0.0,
                "helix_propensity_pct": 65.0,
                "aromaticity": 0.08,
            }
        )
    df = pd.DataFrame(rows)
    sub = _stratified_subsample_vault_df(df, max_rows=50, random_state=42)
    assert len(sub) == 50
    # Priorizó las 40 filas con HC50/MIC/IC50 reales
    assert int(sub["reported_hc50_um"].notna().sum()) >= 32

    proj_df, _ = compute_2d_manifold_projection(df, [], method="pca", max_db_points=50)
    assert len(proj_df) == 50

    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    meta = suite.fit_from_dataframe(df)
    # strict_vault_masking excluye las 80 filas solo-FASTA (APD3 sin HC50) del regressor HC50
    assert meta["n_train_hc50"] < 60
    assert meta["n_train_amp"] >= meta["n_train_hc50"]
