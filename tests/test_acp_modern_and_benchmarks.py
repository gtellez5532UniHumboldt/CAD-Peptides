"""
Pruebas para el predictor ACP moderno (`MTL-Peptide-Classifier`), loader de benchmarks
(`mACPpred2` + `AntiCP2`), clustering bit-parallel LCS y entrenamiento multi-cabeza
enmascarado de `ConformalPLMPredictorSuite`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.acp_benchmarks import load_acp_benchmark_dataframes
from src.acp_mtl_predictor import clear_mtl_acp_cache, is_mtl_acp_installed, run_mtl_acp_batch
from src.database_mod3 import compute_pairwise_identity_pct
from src.descriptors_mod1 import enrich_peptide_record
from src.external_predictors import get_external_predictors_status
from src.functional_mod2 import evaluate_pool_with_external_predictors
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.ml_predictors_mod2 import ConformalPLMPredictorSuite, cluster_sequences_by_identity
from src.models import FilterConfig, PeptideRecord


def _naive_cluster_sequences(seqs: list[str], threshold: float = 40.0) -> list[int]:
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    cids = [-1] * len(seqs)
    reps: list[str] = []
    for idx in order:
        s = seqs[idx].strip().upper()
        found = -1
        for cid, r in enumerate(reps):
            if compute_pairwise_identity_pct(s, r) >= threshold:
                found = cid
                break
        if found == -1:
            found = len(reps)
            reps.append(s)
        cids[idx] = found
    return cids


def test_cluster_sequences_by_identity_matches_exact_pairwise_on_sample() -> None:
    seqs = [
        "GFLKAIKHVGKAVGKAALKAVKK",
        "GFLKAIKHVGKAVGKAALKAVKR",
        "GFLKVPKHVGKAVGKAALKAVKK",
        "RPPGFSPFR",
        "DRVYIHPF",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAR",
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "ILPWKWPWWPWRR",
        "CYIQNCPLG",
        "DSEAGSTDNQESAGTDNE",
        "FFGSVLKVAAKVLPAALCQIFKKC",
    ]
    assert cluster_sequences_by_identity(seqs, 40.0) == _naive_cluster_sequences(seqs, 40.0)


def test_masked_conformal_fit_does_not_poison_non_acp_heads() -> None:
    base_rows = [
        {"sequence": "GFLKAIKHVGKAVGKAALKAVKK", "activity_category": "Dual AMP+ACP", "reported_hc50_um": 180.0, "reported_ic50_um": 8.0, "reported_mic_um": 4.0},
        {"sequence": "GFLKVPKHVGKAVGKAALKAVKK", "activity_category": "Dual AMP+ACP", "reported_hc50_um": 195.0, "reported_ic50_um": 7.5, "reported_mic_um": 4.0},
        {"sequence": "GFLKHWKHLGKGLGKALKAFKK", "activity_category": "Dual AMP+ACP", "reported_hc50_um": 150.0, "reported_ic50_um": 9.0, "reported_mic_um": 6.0},
        {"sequence": "GIGKFLHSAKKFGKAFVGEIMNS", "activity_category": "AMP", "reported_hc50_um": 210.0, "reported_ic50_um": None, "reported_mic_um": 3.0},
        {"sequence": "ILPWKWPWWPWRR", "activity_category": "Hemolytic/Toxic", "reported_hc50_um": 25.0, "reported_ic50_um": None, "reported_mic_um": 8.0},
        {"sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ", "activity_category": "Hemolytic/Toxic", "reported_hc50_um": 12.0, "reported_ic50_um": 6.0, "reported_mic_um": 2.0},
        {"sequence": "KLAKLAKKLAKLAK", "activity_category": "ACP", "reported_hc50_um": 240.0, "reported_ic50_um": 11.0, "reported_mic_um": None},
        {"sequence": "FAKKFAKKFKKFAKKFAKFAFAF", "activity_category": "ACP", "reported_hc50_um": 165.0, "reported_ic50_um": 10.0, "reported_mic_um": None},
    ]
    extra_rows = [
        {"sequence": "KWKLFKKIGAVLKVL", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "bench"},
        {"sequence": "FAKLLAKLAKKLL", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "bench"},
        {"sequence": "LKKLLKKLKKLLK", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "bench"},
        {"sequence": "QGPWLEEEEEAYGWM", "is_acp": 0, "is_amp": 0, "is_tox": None, "hc50_um": None, "source": "bench"},
        {"sequence": "TTSSGGAAQQPPNNEE", "is_acp": 0, "is_amp": 0, "is_tox": None, "hc50_um": None, "source": "bench"},
        {"sequence": "DDDEEEAAAGGSSSTTT", "is_acp": 0, "is_amp": 0, "is_tox": None, "hc50_um": None, "source": "bench"},
    ]
    holdout_rows = [
        {"sequence": "KLLKLLLKLLKLLK", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "FLPLLAGLAANFLPTIIC", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "EEEEEEEEPPPPPPPP", "is_acp": 0, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "GGGGSSSSQQQQNNNN", "is_acp": 0, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "DDDDTTTTEEEEQQQQ", "is_acp": 0, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "KAAAKAAAKAAAKAAA", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "VAKLLAKLAKKVL", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "PPPPGGGGSSSSAAAA", "is_acp": 0, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "KKLLKKLLKKLLKK", "is_acp": 1, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
        {"sequence": "DDDDDDDDGGGGGGGG", "is_acp": 0, "is_amp": None, "is_tox": None, "hc50_um": None, "source": "holdout"},
    ]
    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=7)
    meta = suite.fit_from_dataframe(
        pd.DataFrame(base_rows),
        extra_acp_df=pd.DataFrame(extra_rows),
        holdout_acp_df=pd.DataFrame(holdout_rows),
    )
    assert meta["n_benchmark_added"] == 6
    assert meta["n_train_acp"] > meta["n_train_hc50"]
    assert meta["holdout_metrics"]["holdout_acp_n"] == 10
    assert 0.0 <= meta["holdout_metrics"]["holdout_acp_auroc"] <= 1.0


def test_mtl_acp_degrades_gracefully_when_weights_missing(tmp_path: Path) -> None:
    clear_mtl_acp_cache()
    missing = tmp_path / "missing_mtl"
    assert is_mtl_acp_installed(missing) is False
    assert run_mtl_acp_batch(["GFLKAIKHVGKAVGKAALKAVKK"], model_dir=missing, use_cache=False) == {}


def test_acp_benchmarks_loader_keeps_holdout_disjoint_if_downloaded() -> None:
    tr, ho = load_acp_benchmark_dataframes()
    if tr.empty or ho.empty:
        pytest.skip("Benchmarks ACP no descargados en data/benchmarks/.")
    assert set(tr["sequence"]).isdisjoint(set(ho["sequence"]))
    assert tr["is_tox"].isna().all()
    assert tr["hc50_um"].isna().all()


def test_mtl_acp_and_external_predictors_live_batch() -> None:
    status = get_external_predictors_status()
    required = ("mtl_acp", "macrel", "ampeppy", "pyampa", "toxinpred3", "hemopi2")
    if not all(status[k]["external_installed"] for k in required):
        pytest.skip("Algún predictor local no está instalado en el entorno actual.")

    mtl_res = run_mtl_acp_batch(["GFLKAIKHVGKAVGKAALKAVKK", "RPPGFSPFR"], use_cache=True)
    assert set(mtl_res.keys()) == {"GFLKAIKHVGKAVGKAALKAVKK", "RPPGFSPFR"}
    assert mtl_res["GFLKAIKHVGKAVGKAALKAVKK"]["acp_main_prob"] > mtl_res["RPPGFSPFR"]["acp_main_prob"]
    assert mtl_res["GFLKAIKHVGKAVGKAALKAVKK"]["tox_prob"] < mtl_res["RPPGFSPFR"]["tox_prob"]

    m = load_monomer_dictionary()
    can_s, ci = parse_modified_sequence_string("GFLKAIKHVGKAVGKAALKAVKK", monomer_dict=m)
    rec = PeptideRecord(
        id="mtl_test",
        name="AMP_ACP_Test",
        raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        canonical_sequence=can_s,
        chem_info=ci,
    )
    enrich_peptide_record(rec, monomer_dict=m)

    summary = evaluate_pool_with_external_predictors(
        [rec],
        filter_cfg=FilterConfig(targeting_mode="MIXED_DUAL"),
        use_cache=True,
    )
    assert set(required).issubset(set(summary["executed_connectors"]))
    assert rec.functional.prediction_source == "Published_Local_Models_Batch"
    assert rec.functional.is_heuristic_fallback is False
    assert "MTL-Peptide ESM2-650M" in rec.functional.connector_backends["mtl_acp"]
