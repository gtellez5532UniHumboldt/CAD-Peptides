"""
Script de configuración y reentrenamiento en vivo para:
  1. Predictor ACP moderno local (`tuankg1028/MTL-Peptide-Classifier`, ESM-2 650M + Transformer + CNN).
  2. Descarga de benchmarks curados ACP (`mACPpred2` + `AntiCP2`) en `data/benchmarks/`.
  3. Reentrenamiento de la Suite Conformal local (`ESM-2 + Morgan + LightGBM + Split Conformal 90%`)
     con evaluación externa independiente sobre `mACPpred2 Independent.fasta`.

Uso:
    python scripts/setup_acp_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acp_benchmarks import download_acp_benchmarks, load_acp_benchmark_dataframes
from src.acp_mtl_predictor import download_mtl_acp_weights, run_mtl_acp_batch
from src.database_mod3 import PeptideVaultDB
from src.embeddings_plm import get_default_plm_engine
from src.ml_predictors_mod2 import get_or_train_conformal_suite


def main() -> int:
    print("1/4 Descargando pesos MTL-Peptide-Classifier + facebook/esm2_t33_650M_UR50D...", flush=True)
    mtl_dir = download_mtl_acp_weights()
    print(f"    Pesos listos en: {mtl_dir}", flush=True)

    print("2/4 Smoke-test inferencia MTL-Peptide ESM2-650M en GPU/CPU...", flush=True)
    smoke = run_mtl_acp_batch(["GFLKAIKHVGKAVGKAALKAVKK", "RPPGFSPFR"], use_cache=False)
    print("   ", json.dumps(smoke, ensure_ascii=False), flush=True)

    print("3/4 Descargando benchmarks curados (mACPpred2 + AntiCP2)...", flush=True)
    files = download_acp_benchmarks()
    tr_df, ho_df = load_acp_benchmark_dataframes()
    print(f"    Archivos: {len(files)} | train_acp={len(tr_df)} | holdout_indep={len(ho_df)}", flush=True)

    print("4/4 Reentrenando ConformalPLMPredictorSuite con GPU ESM-2 + Morgan + LightGBM...", flush=True)
    vault = PeptideVaultDB()
    eng = get_default_plm_engine()
    suite = get_or_train_conformal_suite(
        vault=vault,
        engine=eng,
        force_retrain=True,
        include_acp_benchmarks=True,
    )
    print("    Metadatos del modelo calibrado:", flush=True)
    print(json.dumps(suite.metadata, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
