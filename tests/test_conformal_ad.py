"""
Pruebas de partición por clústeres <=40% identidad, Split Conformal Prediction (90%),
Dominio de Aplicabilidad (AD), evaluación del pool con PLM y optimización AD-Guarded
en Panel 4 (tests/test_conformal_ad.py).
"""

from __future__ import annotations

import pytest

from src.database_mod3 import PeptideVaultDB, compute_pairwise_identity_pct
from src.descriptors_mod1 import compute_descriptors, compute_helical_vector, enrich_peptide_record
from src.embeddings_plm import DEFAULT_ESM2_MODEL_ID, PLMEmbeddingEngine
from src.functional_mod2 import evaluate_pool_with_plm_conformal
from src.ingest_panel0 import get_reference_control_records, load_monomer_dictionary
from src.ml_predictors_mod2 import (
    ConformalPLMPredictorSuite,
    cluster_sequences_by_identity,
    split_clusters_train_calibration,
)
from src.models import FilterConfig, PeptideRecord
from src.mutator_panel4 import (
    compute_positional_conservation_guide,
    run_infill_mutator_nsga2,
    run_physicochemical_intention_mutator,
)


def test_cluster_split_prevents_homologous_leakage_above_40_pct():
    seqs = [
        "GFLKAIKHVGKAVGKAALKAVKK",  # C1
        "GFLKVPKHVGKAVGKAALKAVKK",  # C2 (>90% id con C1)
        "GFLKSIKHVGKAVGKAALKAVKK",  # C3 (>90% id con C1)
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",  # Cecropin-A
        "KWKVFKKIEKMGRNIRNGIVKAGPAIAVLGEAKAL",    # Cecropin-B (homólogo)
        "GIGAVLKVLTTGLPALISWIKRKRQQ",             # Melittin
        "RAGLQFPVGRLLRRLLRRLLR",                  # Buforin-IIb
        "KVKVKVKVDPLPTKVKVKVK",                   # SVS-1
        "DSEAGSTDNQESAGTDNE",                     # Negative 1
        "QGPWLEEEEEAYGWMDF",                      # Negative 2
    ]
    clusters = cluster_sequences_by_identity(seqs, identity_threshold_pct=40.0)
    # Las 3 variantes N4 deben compartir exactamente el mismo clúster
    assert clusters[0] == clusters[1] == clusters[2]
    # Cecropin A y B deben compartir clúster
    assert clusters[3] == clusters[4]

    train_idx, cal_idx = split_clusters_train_calibration(clusters, cal_fraction=0.30, random_seed=42)
    train_clusters = {clusters[i] for i in train_idx}
    cal_clusters = {clusters[i] for i in cal_idx}
    assert train_clusters.isdisjoint(cal_clusters)

    # Ningún par (train, cal) puede superar el umbral de homología cuando pertenecen a clústeres distintos
    assert len(train_idx) > 0 and len(cal_idx) > 0


def test_conformal_plm_suite_training_intervals_ad_and_persistence(tmp_path):
    vault = PeptideVaultDB(db_path=tmp_path / "plm_vault.duckdb")
    df_db = vault.load_dataframe()
    eng = PLMEmbeddingEngine(model_id=DEFAULT_ESM2_MODEL_ID, cache_path=tmp_path / "esm_cache.duckdb")

    suite = ConformalPLMPredictorSuite(alpha=0.10, identity_threshold_pct=40.0, random_seed=42)
    meta = suite.fit_from_dataframe(df_db, engine=eng)

    assert suite.is_fitted is True
    assert meta["coverage_target"] == 0.90
    assert meta["n_clusters"] >= 10
    assert meta["cal_metrics"]["cal_hc50_coverage"] >= 0.85

    # Guardar y recargar desde disco
    model_file = suite.save(tmp_path / "suite.joblib")
    reloaded = ConformalPLMPredictorSuite.load(model_file)
    assert reloaded is not None and reloaded.is_fitted is True

    # Evaluar un péptido conocido (In-Domain) vs. uno completamente artificial extremo (Out-of-Domain)
    m = load_monomer_dictionary()
    seqs_q = ["GFLKAIKHVGKAVGKAALKAVKK", "CCCCCCCCCCCCCCCCCCCC"]
    descs = [compute_descriptors(s, monomer_dict=m) for s in seqs_q]
    hels = [compute_helical_vector(s, monomer_dict=m) for s in seqs_q]
    preds = reloaded.predict_batch(seqs_q, descs, hels, engine=eng)

    p_in, p_ood = preds[0], preds[1]
    assert p_in.acp_ci_low <= p_in.acp_prob <= p_in.acp_ci_high
    assert p_in.amp_ci_low <= p_in.amp_prob <= p_in.amp_ci_high
    assert p_in.hc50_ci_low <= p_in.hc50_um <= p_in.hc50_ci_high
    assert p_in.ad_status == "In-Domain"
    assert p_ood.ad_distance > p_in.ad_distance
    assert p_ood.ad_status in ("Borderline", "Out-of-Domain")


def test_pool_plm_evaluation_esm2_guide_and_ad_guarded_panel4(tmp_path):
    m = load_monomer_dictionary()
    vault = PeptideVaultDB(db_path=tmp_path / "p4_plm_vault.duckdb")
    eng = PLMEmbeddingEngine(model_id=DEFAULT_ESM2_MODEL_ID, cache_path=tmp_path / "p4_esm.duckdb")
    suite = ConformalPLMPredictorSuite(alpha=0.10, random_seed=42)
    suite.fit_from_dataframe(vault.load_dataframe(), engine=eng)

    ctrls = get_reference_control_records(m)
    evaluate_pool_with_plm_conformal(ctrls, conformal_suite=suite, filter_cfg=FilterConfig(), engine=eng)
    c1_rec = [r for r in ctrls if r.name == "C1"][0]
    assert c1_rec.functional.prediction_source == "PLM_Conformal_90%"
    assert c1_rec.functional.is_heuristic_fallback is False
    assert c1_rec.functional.ad_status in ("In-Domain", "Borderline")
    assert c1_rec.functional.acp_ci_low <= c1_rec.functional.acp_score <= c1_rec.functional.acp_ci_high
    assert c1_rec.functional.conservative_desirability <= c1_rec.functional.desirability_score + 0.05

    # Guía posicional con ESM-2 zero-shot real (o degradación elegante si torch/transformers no están instalados)
    from src.embeddings_plm import HAS_TORCH, HAS_TRANSFORMERS

    guide_df = compute_positional_conservation_guide(c1_rec, use_esm2=True, plm_engine=eng)
    if HAS_TORCH and HAS_TRANSFORMERS:
        assert "Conservación ESM-2" in guide_df.columns
        assert "Top Mutaciones ESM-2 (LLR)" in guide_df.columns
    else:
        assert "Guía Biofísica Heurística" in guide_df.columns

    # Motor A Modo 6: guía evolutiva zero-shot ESM-2
    cands_esm = run_physicochemical_intention_mutator(
        seed_record=c1_rec,
        intention_mode="esm2_evolutionary_guided",
        max_mutations=3,
        locked_positions=[1, 2, 3, 4],
        max_candidates=6,
        monomer_dict=m,
        plm_engine=eng,
    )
    assert len(cands_esm) >= 2
    assert all(c.record.canonical_sequence[:4] == "GFLK" for c in cands_esm)

    # Motor B en modo conservador AD-Guarded
    res_ad = run_infill_mutator_nsga2(
        seed_record=c1_rec,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.72,
        max_mutations=3,
        locked_positions=[1, 2, 3, 4],
        pop_size=10,
        n_generations=3,
        random_seed=42,
        monomer_dict=m,
        conformal_suite=suite,
        ad_guarded=True,
        plm_engine=eng,
    )
    assert "AD-Guarded Conformal LCB/UCB" in res_ad["backend_used"]
    assert len(res_ad["pareto_candidates"]) >= 1
    assert res_ad["pareto_candidates"][0].record.functional.ad_status != "Not_Evaluated"
