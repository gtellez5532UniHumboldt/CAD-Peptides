"""
Actualiza la bóveda local `data/peptide_vault.duckdb` desde las fuentes públicas vivas:
  1. DBAASP v3 (`/peptides` + fichas `/peptides/{id}`): 600 monómeros (350 Mammalian Cell + 250 Cancer)
     con valores experimentales MIC, IC50 y HC50 en µM.
  2. APD3 / APD6 (`naturalAMPs_APD2024a.fasta`, ~3,306 AMPs naturales).
  3. CancerPPD 2.0 (`natural.fasta`, ~5,397 ACPs naturales).
  4. DRAMP (intento con degradación elegante si `dramp.cpu-bioinfor.org` tiene timeout).

Preserva registros `WetLab_*` intactos, guarda respaldo en `data/dbs_raw/` y reentrena la
Suite Conformal (`data/models/plm_conformal_suite.joblib`) aprovechando los HC50 reales.

Uso:
    python scripts/update_peptide_vault.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database_mod3 import AsyncDatabaseSyncClient, PeptideVaultDB
from src.embeddings_plm import get_default_plm_engine
from src.ml_predictors_mod2 import get_or_train_conformal_suite


async def _fetch_all_sources(vault: PeptideVaultDB, raw_dir: Path) -> Dict[str, Any]:
    client_helper = AsyncDatabaseSyncClient(vault, timeout_sec=20.0)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dbaasp_records: List[Dict[str, Any]] = []
    seen_dbaasp_ids: set[str] = set()

    print("1/4 Descargando 600 fichas completas de DBAASP v3 (Mammalian Cell + Cancer)...", flush=True)
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        batches = [
            ("Mammalian Cell", 0, 100),
            ("Mammalian Cell", 100, 100),
            ("Mammalian Cell", 200, 100),
            ("Mammalian Cell", 300, 50),
            ("Cancer", 0, 100),
            ("Cancer", 100, 100),
            ("Cancer", 200, 50),
        ]
        for tg, offset, lim in batches:
            recs, msg = await client_helper._fetch_dbaasp_async(
                client,
                limit=lim,
                offset=offset,
                target_group=tg,
                fetch_cards=True,
                max_concurrency=6,
            )
            print(f"    DBAASP [{tg} offset={offset} limit={lim}]: {msg}", flush=True)
            for rec in recs:
                did = str(rec.get("db_id", ""))
                if did not in seen_dbaasp_ids:
                    seen_dbaasp_ids.add(did)
                    dbaasp_records.append(rec)

        (raw_dir / "dbaasp_v3_snapshot.json").write_text(
            json.dumps(dbaasp_records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("2/4 Descargando APD3/APD6 (`naturalAMPs_APD2024a.fasta`)...", flush=True)
        r_apd = await client.get(client_helper.APD3_FASTA_URL, headers={"Accept": "*/*"})
        apd_records: List[Dict[str, Any]] = []
        if r_apd.status_code == 200 and ">" in r_apd.text[:500]:
            (raw_dir / "apd3_natural_2024a.fasta").write_text(r_apd.text, encoding="utf-8")
            apd_records = [
                r
                for r in vault.parse_file_content(
                    content=r_apd.text,
                    filename="apd3_natural_2024a.fasta",
                    default_source="APD3",
                    default_category="AMP",
                )
                if r.get("sequence") and not str(r.get("db_id", "")).lower().startswith("your search")
            ]
        print(f"    APD3 parseados: {len(apd_records)}", flush=True)

        print("3/4 Descargando CancerPPD 2.0 (`natural.fasta`)...", flush=True)
        r_cp = await client.get(client_helper.CANCERPPD2_NATURAL_URL, headers={"User-Agent": "Mozilla/5.0"})
        cp_records: List[Dict[str, Any]] = []
        if r_cp.status_code == 200 and ">" in r_cp.text[:500]:
            (raw_dir / "cancerppd2_natural.fasta").write_text(r_cp.text, encoding="utf-8")
            cp_records = vault.parse_file_content(
                content=r_cp.text,
                filename="cancerppd2_natural.fasta",
                default_source="CancerPPD",
                default_category="ACP",
            )
        print(f"    CancerPPD 2.0 parseados: {len(cp_records)}", flush=True)

        print("4/4 Verificando DRAMP...", flush=True)
        dramp_client = AsyncDatabaseSyncClient(vault, timeout_sec=8.0)
        dramp_records, dramp_msg = await dramp_client._fetch_dramp_async(client, limit=200)
        print(f"    DRAMP: {dramp_msg}", flush=True)

    return {
        "dbaasp": dbaasp_records,
        "apd3": apd_records,
        "cancerppd": cp_records,
        "dramp": dramp_records,
        "dramp_msg": dramp_msg,
    }


def main() -> int:
    vault = PeptideVaultDB()
    snapshots_dir = PROJECT_ROOT / "data" / "dbs_snapshots"

    fetched = asyncio.run(_fetch_all_sources(vault, snapshots_dir))
    print("\nIngestando registros y precalculando descriptores M1 en DuckDB...", flush=True)
    # Ingestar APD3 y CancerPPD primero, luego DBAASP con enrich_existing=True para enriquecer MIC/IC50/HC50
    n_apd = vault.ingest_raw_records(fetched["apd3"], force_recalculate=False, enrich_existing=False)
    n_cp = vault.ingest_raw_records(fetched["cancerppd"], force_recalculate=False, enrich_existing=False)
    n_dr = vault.ingest_raw_records(fetched["dramp"], force_recalculate=False, enrich_existing=False)
    n_db = vault.ingest_raw_records(fetched["dbaasp"], force_recalculate=False, enrich_existing=True)
    print(f"    Upserts aplicados -> APD3={n_apd}, CancerPPD={n_cp}, DRAMP={n_dr}, DBAASP={n_db}", flush=True)

    df_vault = vault.load_dataframe()
    print("\n=== Auditoría final de la bóveda ===", flush=True)
    print("Total entradas:", len(df_vault), flush=True)
    print("Por source_db:", df_vault["source_db"].value_counts().to_dict(), flush=True)
    print("Por activity_category:", df_vault["activity_category"].value_counts().to_dict(), flush=True)
    print(
        "Evidencia experimental (µM): MIC=",
        int(df_vault["reported_mic_um"].notna().sum()),
        "| IC50=",
        int(df_vault["reported_ic50_um"].notna().sum()),
        "| HC50=",
        int(df_vault["reported_hc50_um"].notna().sum()),
        flush=True,
    )

    print("\nReentrenando ConformalPLMPredictorSuite con HC50 reales + benchmarks ACP...", flush=True)
    eng = get_default_plm_engine()
    suite = get_or_train_conformal_suite(
        vault=vault,
        engine=eng,
        force_retrain=True,
        include_acp_benchmarks=True,
    )
    print(json.dumps(suite.metadata, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
