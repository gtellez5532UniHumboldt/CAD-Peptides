"""
Pruebas aisladas para Fase 3 — Active Learning Multiobjetivo, Wet-Lab DBTL y Optuna (src/active_learning.py).
"""

from __future__ import annotations

from pathlib import Path

from src.active_learning import (
    HAS_OPTUNA,
    WetLabAssayLog,
    generate_wetlab_assay_template_csv,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    plot_active_learning_pareto,
    rank_candidates_active_learning,
    suggest_bayesian_descriptor_targets,
    summarize_wetlab_by_peptide,
)
from src.database_mod3 import PeptideVaultDB
from src.embeddings_plm import PLMEmbeddingEngine
from src.functional_mod2 import evaluate_pool_with_plm_conformal
from src.ingest_panel0 import get_reference_control_records
from src.ml_predictors_mod2 import get_or_train_conformal_suite


def test_wetlab_csv_parsing_units_ranges_and_vault_recalibration(tmp_path: Path) -> None:
    csv_text = (
        "batch_id,name,raw_sequence,mic_um,ic50_um,hc50_um,target_organisms,notes\n"
        "DBTL-R1,WL_Cand1,Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2,4-8 uM,12 ug/mL,>160 uM,E. coli / MCF-7,Excelente\n"
        "DBTL-R1,WL_Cand2,KLAKLAKKFLKLLKKV,2.5,7.0,45.0,S. aureus,Hemolítico moderado\n"
        "DBTL-R1,BadRow,,1.0,2.0,100.0,None,Sin secuencia\n"
    )
    recs, warns = parse_wetlab_assay_csv(csv_text, default_batch_id="DBTL-R1")
    assert len(recs) == 2
    assert len(warns) >= 1  # Fila sin secuencia reportada sin crashear

    r1, r2 = recs[0], recs[1]
    assert r1.reported_mic_um == 6.0  # Promedio del rango 4-8 uM
    assert r1.reported_ic50_um is not None and 2.0 < r1.reported_ic50_um < 10.0  # 12 ug/mL convertido a uM
    assert r1.reported_hc50_um == 160.0
    assert r1.modification_signature != "CANONICAL"
    assert r1.activity_category == "Dual AMP+ACP"
    assert r2.activity_category == "Hemolytic/Toxic"

    vault = PeptideVaultDB(db_path=tmp_path / "vault_wl.duckdb")
    vault.ensure_populated()
    count_before = vault.count_entries()

    assay_log_path = tmp_path / "wetlab_assays.duckdb"
    model_path = tmp_path / "plm_suite_wl.joblib"
    engine = PLMEmbeddingEngine(cache_path=tmp_path / "esm2_wl.duckdb")

    res = ingest_wetlab_results_to_vault(
        assay_records=recs,
        vault=vault,
        assay_log_path=assay_log_path,
        retrain_suite=True,
        model_path=model_path,
        engine=engine,
    )
    assert res["logged_count"] == 2
    assert res["vault_inserted"] >= 2
    assert vault.count_entries() >= count_before + 2
    assert res["suite_retrained"] is True
    assert model_path.exists()

    log_df = WetLabAssayLog(db_path=assay_log_path).load_dataframe()
    assert len(log_df) == 2


def test_active_learning_batch_diversity_template_and_optuna_targets(tmp_path: Path) -> None:
    vault = PeptideVaultDB(db_path=tmp_path / "vault_al.duckdb")
    vault.ensure_populated()
    controls = get_reference_control_records()

    # Evaluar pool con suite conformal aislada
    engine = PLMEmbeddingEngine(cache_path=tmp_path / "esm2_al.duckdb")
    suite = get_or_train_conformal_suite(
        vault=vault,
        model_path=tmp_path / "suite_al.joblib",
        engine=engine,
        force_retrain=True,
    )
    evaluate_pool_with_plm_conformal(controls, conformal_suite=suite, engine=engine)

    # Forzar un registro como Out-of-Domain para verificar guardia AD en adquisición
    controls[-1].functional.ad_status = "Out-of-Domain"
    controls[-1].functional.ad_distance = 0.85

    ranked = rank_candidates_active_learning(
        records=controls,
        batch_size=3,
        strategy="balanced",
        targeting_mode="MIXED_DUAL",
    )
    assert len(ranked) == len(controls)
    selected = [c for c in ranked if c.selected_for_batch]
    assert len(selected) == 3
    assert [c.batch_rank for c in selected] == [1, 2, 3]

    # Verificar plantilla CSV descargable y round-trip básico
    tpl_csv = generate_wetlab_assay_template_csv(controls[:3], batch_id="DBTL-TEST")
    assert "batch_id,name,raw_sequence" in tpl_csv
    assert "DBTL-TEST" in tpl_csv

    fig_al = plot_active_learning_pareto(ranked)
    assert len(fig_al.data) >= 1

    # Optimización Bayesiana Multiobjetivo (Optuna NSGAIISampler)
    df_db = vault.load_dataframe()
    bo_res = suggest_bayesian_descriptor_targets(
        vault_df=df_db,
        targeting_mode="MIXED_DUAL",
        n_trials=30,
        n_suggestions=4,
        random_seed=42,
    )
    if HAS_OPTUNA:
        assert "Optuna NSGAIISampler" in bo_res["optimizer_backend"]
    sugs = bo_res["suggestions"]
    assert 1 <= len(sugs) <= 4
    for s in sugs:
        assert 0.0 <= s.predicted_potency <= 1.0
        assert 10.0 <= s.predicted_hc50_um <= 420.0
        assert "net_charge_ph7_4" in s.target_descriptors
        assert "mu_h" in s.target_descriptors


def test_multitarget_long_csv_mic_strains_pbmcs_and_hemolysis(tmp_path: Path) -> None:
    """
    Verifica ingesta multi-blanco (3 cepas MIC + 1 línea tumoral + PBMCs CC50 + hRBC HC50)
    para el mismo péptido sin sobrescritura, consolidación GM-MIC y techo de seguridad PBMCs/HC50.
    """
    long_csv = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,MIC,E. coli ATCC 25922,4.0,uM,MH\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,MIC,S. aureus ATCC 29213,8.0,uM,MH\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,MIC,P. aeruginosa PAO1,16.0,uM,MH\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,IC50_TUMOR,MCF-7,10.0,uM,MTT\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,CC50_HEALTHY,PBMCs,40.0,uM,Toxicidad en PBMCs\n"
        "DBTL-R2,Cand_Multi,KLAKLAKKFLKLLKKV,HC50,hRBC,180.0,uM,Baja hemólisis\n"
    )
    recs, warns = parse_wetlab_assay_csv(long_csv, default_batch_id="DBTL-R2")
    assert len(recs) == 6
    assert len(warns) == 0

    vault = PeptideVaultDB(db_path=tmp_path / "vault_multi.duckdb")
    vault.ensure_populated()
    log_path = tmp_path / "wetlab_multi.duckdb"

    res = ingest_wetlab_results_to_vault(
        assay_records=recs,
        vault=vault,
        assay_log_path=log_path,
        retrain_suite=False,
    )
    assert res["logged_count"] == 6
    assert res["consolidated_peptides"] == 1

    # Confirmar que las 6 mediciones coexisten sin sobrescribirse
    df_log = WetLabAssayLog(db_path=log_path).load_dataframe()
    assert len(df_log) == 6
    assert set(df_log["assay_type"].tolist()) == {"MIC", "IC50_TUMOR", "CC50_HEALTHY", "HC50"}

    # Confirmar consolidación GM-MIC = (4 * 8 * 16)^(1/3) = 8.0 uM y techo seguridad = min(40, 180) = 40 uM
    df_sum = summarize_wetlab_by_peptide(df_log)
    assert len(df_sum) == 1
    row = df_sum.iloc[0]
    assert abs(float(row["GM-MIC (µM)"]) - 8.0) < 0.05
    assert abs(float(row["GM-IC50 Tumor (µM)"]) - 10.0) < 0.05
    assert abs(float(row["CC50 Sanas/PBMCs (µM)"]) - 40.0) < 0.05
    assert abs(float(row["HC50 Hemólisis (µM)"]) - 180.0) < 0.05
    assert abs(float(row["Techo Seguridad (µM)"]) - 40.0) < 0.05
    assert abs(float(row["SI Experimental"]) - 5.0) < 0.05

    # En PeptideVaultDB el péptido debe quedar etiquetado Hemolytic/Toxic porque CC50_PBMCs=40 < 60
    df_vault = vault.load_dataframe()
    cand_row = df_vault[df_vault["sequence"] == "KLAKLAKKFLKLLKKV"].iloc[0]
    assert abs(float(cand_row["reported_mic_um"]) - 8.0) < 0.05
    assert abs(float(cand_row["reported_hc50_um"]) - 40.0) < 0.05
    assert str(cand_row["activity_category"]) == "Hemolytic/Toxic"

    # Verificar plantilla larga descargable
    controls = get_reference_control_records()[:2]
    long_tpl = generate_wetlab_assay_template_csv(controls, batch_id="DBTL-LONG", template_format="long")
    assert "assay_type,target_name,value,unit" in long_tpl
    assert "CC50_HEALTHY,PBMCs" in long_tpl
    assert "HC50,hRBC" in long_tpl

