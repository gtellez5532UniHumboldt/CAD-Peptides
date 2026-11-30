"""
Pruebas aisladas para gestión de pool (eliminar / bifurcar) y Reporte Global PDF + ZIP
(src/report_exporter.py, src/session_manager.py, src/database_mod3.py).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from src.active_learning import (
    WetLabAssayLog,
    ingest_wetlab_results_to_vault,
    parse_wetlab_assay_csv,
    rank_candidates_active_learning,
    summarize_wetlab_by_peptide,
)
from src.database_mod3 import (
    PeptideVaultDB,
    compute_kde_embedding_hotspots,
    compute_som_grid_analysis,
    find_nearest_neighbors,
    plot_som_kohonen_map,
)
from src.ingest_panel0 import get_reference_control_records
from src.models import FilterConfig
from src.report_exporter import HAS_REPORTLAB, build_global_report_bundle
from src.session_manager import delete_peptides_from_pool, fork_pool_from_selection
from src.structure_3d import predict_structure_3d


def test_pool_delete_and_fork_selection_helpers() -> None:
    controls = get_reference_control_records()
    assert len(controls) == 5

    # Eliminar 2 secuencias específicas
    drop_ids = [controls[0].id, controls[2].id]
    kept, n_del = delete_peptides_from_pool(controls, drop_ids)
    assert n_del == 2
    assert len(kept) == 3
    assert all(r.id not in set(drop_ids) for r in kept)

    # Bifurcar un nuevo pool desde 2 seleccionadas reiniciando a Gen_0
    controls[1].generation = 2
    controls[1].parent_id = controls[0].id
    sel_ids = [controls[1].id, controls[4].id]
    forked = fork_pool_from_selection(controls, sel_ids, reset_to_gen0=True)
    assert len(forked) == 2
    assert all(r.generation == 0 and r.parent_id is None for r in forked)
    # Verificar clon profundo: mutar el nombre en forked no altera el pool original
    forked[0].name = "Renombrado_Fork"
    assert controls[1].name != "Renombrado_Fork"


def test_som_plot_accepts_selected_ids_highlight(tmp_path: Path) -> None:
    vault = PeptideVaultDB(db_path=tmp_path / "vault_som_sel.duckdb")
    vault.ensure_populated()
    df_db = vault.load_dataframe()
    controls = get_reference_control_records()

    som_res = compute_som_grid_analysis(
        db_df=df_db,
        pool_records=controls,
        grid_size=(5, 5),
        targeting_mode="MIXED_DUAL",
    )
    fig = plot_som_kohonen_map(som_res, metric_mode="potential", selected_ids=[controls[1].id])
    assert len(fig.data) >= 2
    pool_trace = fig.data[1]
    assert any("⭐" in str(t) for t in pool_trace.text)


def test_global_pdf_and_zip_report_bundle_complete(tmp_path: Path) -> None:
    assert HAS_REPORTLAB is True

    controls = get_reference_control_records()
    cfg = FilterConfig(
        min_acp_score=2.5,
        min_amp_prob=0.75,
        max_tox_hemo_sum=0.7,
        min_hc50_um=120.0,
        targeting_mode="MIXED_DUAL",
    )

    vault = PeptideVaultDB(db_path=tmp_path / "vault_rep.duckdb")
    vault.ensure_populated()
    df_db = vault.load_dataframe()

    # Simular análisis realizados en M3, Panel 5 (3D, AL y Wet-Lab)
    knn_hits = find_nearest_neighbors(controls[1], df_db, k=5)
    kde_res = compute_kde_embedding_hotspots(
        db_df=df_db,
        pool_records=controls,
        method="pca",
        use_plm_embeddings=False,
        grid_resolution=20,
    )
    topo_cache = {
        "proj_df": kde_res["proj_df"],
        "used_method_label": kde_res["method_label"],
        "kde_res": kde_res,
    }
    rep_3d = predict_structure_3d(controls[1], backend="idealized", allow_network=False)
    struct_map = {controls[1].id: rep_3d}

    al_cands = rank_candidates_active_learning(controls, batch_size=3, strategy="balanced")

    wl_csv = (
        "batch_id,name,raw_sequence,assay_type,target_name,value,unit,notes\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,MIC,E. coli,4.0,uM,MH\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,CC50_HEALTHY,PBMCs,128.0,uM,MTT\n"
        "DBTL-R1,C1,GFLKAIKHVGKAVGKAALKAVKK,HC50,hRBC,148.0,uM,RBC\n"
    )
    wl_recs, _ = parse_wetlab_assay_csv(wl_csv)
    wl_db_path = tmp_path / "wl_rep.duckdb"
    ingest_wetlab_results_to_vault(wl_recs, vault=vault, assay_log_path=wl_db_path, retrain_suite=False)
    wl_sum_df = summarize_wetlab_by_peptide(WetLabAssayLog(db_path=wl_db_path).load_dataframe())

    pdf_bytes, zip_bytes, manifest = build_global_report_bundle(
        project_name="Campana_CAD_Peptides_2026",
        records=controls,
        filter_cfg=cfg,
        selected_ids=[controls[1].id, controls[4].id],
        topology_cache=topo_cache,
        knn_hits=knn_hits,
        structure_reports=struct_map,
        al_candidates=al_cands,
        wetlab_summary_df=wl_sum_df,
        include_interactive_html=True,
    )

    # Verificar PDF válido y no vacío
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 15_000

    # Verificar integridad y contenido del ZIP
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())

        assert any(n.endswith(".pdf") for n in names)
        assert "tablas/m1_descriptores_desarrollabilidad.csv" in names
        assert "tablas/m2_prediccion_funcional_conformal.csv" in names
        assert "tablas/m3_vecinos_knn.csv" in names
        assert "tablas/p5_metricas_3d.csv" in names
        assert "tablas/p5_active_learning.csv" in names
        assert "tablas/wetlab_consolidado.csv" in names
        assert "graficos_png/m1_chemical_space_2d.png" in names
        assert "graficos_png/m2_viability_quadrants.png" in names
        assert "graficos_png/m1_helical_wheels_grid.png" in names
        assert "graficos_png/m3_topology_2d.png" in names
        assert any(n.startswith("modelos_3d_pdb/") and n.endswith(".pdb") for n in names)
        assert "modelos_3d_pdb/resumen_3d.json" in names
        assert any(n.startswith("graficos_interactivos_html/") and n.endswith(".html") for n in names)
        # Verificar copias HTML offline por panel + plotly.min.js local en el ZIP
        assert "paneles_html/plotly.min.js" in names
        assert "paneles_html/index.html" in names
        assert "paneles_html/modulo_1_descriptores.html" in names
        assert "paneles_html/modulo_2_funcional.html" in names
        assert "paneles_html/modulo_3_topologia_knn.html" in names
        assert "paneles_html/panel_4_mutadores.html" in names
        assert "paneles_html/panel_5_3d_active_learning.html" in names
        m1_html = zf.read("paneles_html/modulo_1_descriptores.html").decode("utf-8")
        assert '<script src="plotly.min.js"></script>' in m1_html
        assert "cdn.plot.ly" not in m1_html
        assert "sesion_reproducible.json" in names
        assert "manifest_reporte.json" in names

        snap = json.loads(zf.read("sesion_reproducible.json").decode("utf-8"))
        assert snap["session_name"] == "Campana_CAD_Peptides_2026"
        assert len(snap["peptide_pool"]) == 5

    assert manifest["n_peptides"] == 5
    assert manifest["n_models_3d"] == 1
    assert manifest["n_panel_html"] == 6
    assert manifest["offline_plotlyjs_bundled"] is True


def test_enrich_peptide_record_forwards_filter_cfg() -> None:
    from src.descriptors_mod1 import enrich_peptide_record

    rec = get_reference_control_records()[1]  # C1
    lenient = FilterConfig(
        min_acp_score=1.0,
        min_amp_prob=0.1,
        max_tox_hemo_sum=1.9,
        min_hc50_um=10.0,
        targeting_mode="MIXED_DUAL",
    )
    enrich_peptide_record(rec, filter_cfg=lenient)
    assert rec.functional.passes_exclusion_filters is True

    strict = FilterConfig(
        min_acp_score=2.99,
        min_amp_prob=0.99,
        max_tox_hemo_sum=0.05,
        min_hc50_um=390.0,
        targeting_mode="MIXED_DUAL",
    )
    enrich_peptide_record(rec, filter_cfg=strict)
    assert rec.functional.passes_exclusion_filters is False

