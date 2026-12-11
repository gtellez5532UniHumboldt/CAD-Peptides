"""
Suite de pruebas unitarias y de integración para CAD-Peptides (tests/test_system_controls.py).

Verifica:
1. Exactitud numérica de todos los descriptores fisicoquímicos y estructurales sobre las
   controles internos del sistema: C0 (Control Negativo) y C1–C4.
2. Descomposición vectorial exacta del momento hidrofóbico de Eisenberg, catálogo ampliado de
   48 descriptores ploteables y coloración en GRIS de residuos hidrofóbicos y cara apolar.
3. Ingesta de modificaciones químicas (Ac-, -NH2, [Orn], [dK], BILN, HELM), truncamiento
   racional por ventana deslizante (20-23 aa) y biblioteca semilla (<= 5 mutaciones).
4. Módulo 2 (src/functional_mod2.py): ecuación analítica de vida media de Cavaco, batería de
   12 conectores redundantes (5 modelos ACP: AntiCP2, MLACP2, xDeep-AcPEP 6 tejidos, ACP-BC,
   ENNAACT + 5 modelos AMP: PyAMPA 11 cepas, Macrel, amPEPpy, CAMPr4, DBAASP-PGA + ToxinPred3
   + HemoPI2), Índice de Selectividad (SI), deseabilidad de Derringer-Suich y reglas de exclusión.
5. Generación de gráficos interactivos en Plotly (Módulo 1 y Módulo 2).
"""

from __future__ import annotations

import math

import pytest

from src.database_mod3 import (
    DB_DESCRIPTOR_COLUMNS,
    AsyncDatabaseSyncClient,
    PeptideVaultDB,
    compute_2d_manifold_projection,
    compute_levenshtein_distance,
    compute_pairwise_identity_pct,
    compute_som_grid_analysis,
    find_nearest_neighbors,
    plot_chemical_space_manifold_2d,
    plot_knn_distance_comparison,
    plot_som_kohonen_map,
)
from src.descriptors_mod1 import (
    CATEGORY_COLORS,
    PLOTTABLE_DESCRIPTOR_LABELS,
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    plot_response_surface_3d,
)
from src.functional_mod2 import (
    PYAMPA_STRAINS,
    XDEEP_ACPEP_TISSUES,
    apply_viability_filters_to_pool,
    compute_cavaco_half_life_detailed,
    get_connectors_status,
    plot_cavaco_halflife_breakdown,
    plot_multiobjective_radar,
    plot_pyampa_strain_heatmap,
    plot_redundant_predictors_comparison,
    plot_viability_quadrants,
    plot_xdeep_acpep_tissues_heatmap,
)
from src.ingest_panel0 import (
    generate_seed_library,
    get_reference_control_records,
    load_monomer_dictionary,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import FilterConfig
from src.mutator_panel4 import (
    build_cross_module_summary_df,
    compute_positional_conservation_guide,
    plot_infill_chemical_space_trajectory,
    plot_mutation_alignment_matrix,
    plot_pareto_front_tradeoff,
    reinject_mutants_into_pool,
    run_infill_mutator_nsga2,
    run_physicochemical_intention_mutator,
)


@pytest.fixture(scope="module")
def monomer_dict():
    return load_monomer_dictionary()


@pytest.fixture(scope="module")
def control_records(monomer_dict):
    return {r.name: r for r in get_reference_control_records(monomer_dict=monomer_dict)}


def test_c1_descriptors_exact(control_records):
    rec = control_records["C1"]
    d = rec.descriptors
    h = rec.helical

    assert rec.canonical_sequence == "GFLKAIKHVGKAVGKAALKAVKK"
    assert d.length == 23
    assert round(d.mw, 2) == pytest.approx(2362.98, abs=0.05)
    # pH 7.0 coincide al centésimo con la literatura (+7.09); pH 7.4 fisiológico (+7.03) y pH 6.4 tumoral (+7.28)
    assert round(d.net_charge_ph7_0, 2) == pytest.approx(7.09, abs=0.01)
    assert round(d.net_charge_ph7_4, 2) == pytest.approx(7.03, abs=0.02)
    assert d.net_charge_ph6_4 > d.net_charge_ph7_4
    assert d.delta_charge_tumor_blood > 0.20
    assert round(d.pi, 2) == pytest.approx(11.58, abs=0.02)
    assert round(d.boman_index, 2) == pytest.approx(0.08, abs=0.01)
    assert 0.65 <= h.mu_h <= 0.80
    assert h.mu_h_global > 0.50
    assert round(d.hydrophobic_ratio, 2) == pytest.approx(0.52, abs=0.01)
    assert round(d.aliphatic_index, 2) == pytest.approx(110.43, abs=0.02)


def test_c2_descriptors_exact(control_records):
    rec = control_records["C2"]
    d = rec.descriptors
    h = rec.helical

    assert rec.canonical_sequence == "GFLKVPKHVGKAVGKAALKAVKK"
    assert d.length == 23
    assert round(d.mw, 2) == pytest.approx(2374.99, abs=0.05)
    assert round(d.net_charge_ph7_0, 2) == pytest.approx(7.09, abs=0.01)
    assert round(d.net_charge_ph7_4, 2) == pytest.approx(7.03, abs=0.02)
    assert round(d.pi, 2) == pytest.approx(11.58, abs=0.02)
    assert round(d.boman_index, 2) == pytest.approx(0.19, abs=0.01)
    assert 0.60 <= h.mu_h <= 0.80
    assert any("Prolina interna" in w for w in h.conformational_warnings)
    assert round(d.hydrophobic_ratio, 2) == pytest.approx(0.48, abs=0.01)
    assert round(d.aliphatic_index, 2) == pytest.approx(101.74, abs=0.02)


def test_c3_descriptors_exact(control_records):
    rec = control_records["C3"]
    d = rec.descriptors
    h = rec.helical

    assert rec.canonical_sequence == "GFLKSIKHVGKAVGKAALKAVKK"
    assert d.length == 23
    assert round(d.mw, 2) == pytest.approx(2378.98, abs=0.05)
    assert round(d.net_charge_ph7_0, 2) == pytest.approx(7.09, abs=0.01)
    assert round(d.net_charge_ph7_4, 2) == pytest.approx(7.03, abs=0.02)
    assert round(d.pi, 2) == pytest.approx(11.58, abs=0.02)
    assert round(d.boman_index, 2) == pytest.approx(0.30, abs=0.01)
    assert 0.60 <= h.mu_h <= 0.80
    assert round(d.hydrophobic_ratio, 2) == pytest.approx(0.48, abs=0.01)
    assert round(d.aliphatic_index, 2) == pytest.approx(106.09, abs=0.02)


def test_c4_descriptors_exact(control_records):
    rec = control_records["C4"]
    d = rec.descriptors
    h = rec.helical

    assert rec.canonical_sequence == "GFLKHWKHLGKGLGKALKAFKK"
    assert d.length == 22
    assert round(d.mw, 2) == pytest.approx(2493.09, abs=0.05)
    assert round(d.net_charge_ph7_0, 2) == pytest.approx(7.18, abs=0.01)
    assert round(d.net_charge_ph7_4, 2) == pytest.approx(7.07, abs=0.02)
    assert d.delta_charge_tumor_blood >= 0.45  # 2 His -> alta selectividad pH tumor/sangre
    assert round(d.pi, 2) == pytest.approx(11.58, abs=0.02)
    assert round(d.boman_index, 2) == pytest.approx(0.58, abs=0.01)
    assert 0.62 <= h.mu_h <= 0.80
    assert round(d.hydrophobic_ratio, 2) == pytest.approx(0.36, abs=0.01)
    assert round(d.aliphatic_index, 2) == pytest.approx(80.00, abs=0.02)
    assert rec.functional.hc50_um > 120.0
    assert rec.functional.passes_exclusion_filters is True


def test_c0_negative_control_excluded_by_default(control_records):
    wt = control_records["C0 (Control Negativo)"]
    assert wt.descriptors.length == 27
    # Excluida de manera honesta por el modelo QSAR sin atajo de tabla
    assert wt.functional.acp_score < 2.5
    assert wt.functional.hc50_um < 120.0
    assert wt.functional.passes_exclusion_filters is False
    assert len(wt.functional.filter_reasons) >= 2
    assert wt.locked_positions == []
    # La referencia experimental publicada queda preservada en modo solo-lectura
    assert wt.functional.experimental_reference is not None
    assert wt.functional.experimental_reference["acp_score"] == pytest.approx(1.85, abs=0.01)
    assert wt.functional.experimental_reference["hc50_um"] == pytest.approx(85.4, abs=0.1)


def test_expanded_descriptors_and_grey_hydrophobic_wheel(control_records):
    """
    Verifica el menú ampliado de 48 variables fisicoquímicas y el color GRIS (#64748B)
    para los residuos hidrofóbicos y el arco de la cara apolar en la rueda helicoidal.
    """
    assert CATEGORY_COLORS["hydrophobic"] == "#64748B"
    assert len(PLOTTABLE_DESCRIPTOR_LABELS) >= 45

    n8 = control_records["C4"]
    flat = n8.to_flat_dict()
    for key in PLOTTABLE_DESCRIPTOR_LABELS:
        assert key in flat, f"Falta la variable {key} en to_flat_dict()"

    assert n8.descriptors.extinction_coeff_reduced == 5500.0  # 1 Trp en C4
    assert n8.descriptors.shannon_entropy > 2.0
    assert 0.90 <= n8.descriptors.flexibility_avg <= 1.10
    assert n8.descriptors.biosynthesis_energy_cost > 15.0


def test_eisenberg_vector_decomposition_and_phases(control_records):
    for name in ("C1", "C2", "C3", "C4"):
        hel = control_records[name].helical
        assert math.hypot(hel.mu_x, hel.mu_y) == pytest.approx(hel.mu_h, abs=1e-6)
        calc_apolar = math.degrees(math.atan2(hel.mu_y, hel.mu_x)) % 360.0
        assert hel.phi_apolar_deg == pytest.approx(calc_apolar, abs=1e-4)
        assert hel.phi_polar_deg == pytest.approx((hel.phi_apolar_deg + 180.0) % 360.0, abs=1e-4)

        for i, pt in enumerate(hel.wheel_points):
            assert pt.index == i + 1
            assert pt.angle_deg == pytest.approx((i * 100.0) % 360.0, abs=1e-4)
            assert 0.0 <= pt.delta_phi_polar_deg <= 180.0
            assert 0.0 <= pt.delta_phi_apolar_deg <= 180.0


def test_panel0_modifications_and_truncation(control_records, monomer_dict):
    mod_seq = "Ac-GFLK[Orn]IKHVGKAVGKAALKAV[dK]K-NH2"
    can_seq, chem_info = parse_modified_sequence_string(mod_seq, monomer_dict=monomer_dict)

    assert can_seq == "GFLKKIKHVGKAVGKAALKAVKK"
    assert chem_info.n_term_mod == "Ac"
    assert chem_info.c_term_mod == "NH2"
    assert chem_info.non_natural_positions[5] == "Orn"
    assert chem_info.non_natural_positions[22] == "dK"
    assert chem_info.exact_mw_atomic > 2000.0

    wt = control_records["C0 (Control Negativo)"]
    truncs = sliding_window_truncation(wt, mechanism_mode="transmembrane_pore", monomer_dict=monomer_dict)
    assert len(truncs) > 0
    assert all(20 <= c.length <= 23 for c in truncs)

    c1 = control_records["C1"]
    locked = [1, 2, 3, 4]
    seeds = generate_seed_library(
        c1, max_mutations=4, n_variants=6, locked_positions=locked, monomer_dict=monomer_dict
    )
    assert len(seeds) == 6
    for s in seeds:
        assert s.canonical_sequence[:4] == "GFLK"
        hamming = sum(1 for a, b in zip(c1.canonical_sequence, s.canonical_sequence, strict=False) if a != b)
        assert 1 <= hamming <= 4


def test_mod2_cavaco_half_life_equation(control_records):
    c1 = control_records["C1"]
    c4 = control_records["C4"]

    c_n4 = compute_cavaco_half_life_detailed(c1.canonical_sequence, pi_value=c1.descriptors.pi)
    c_n8 = compute_cavaco_half_life_detailed(c4.canonical_sequence, pi_value=c4.descriptors.pi)

    assert c_n4["w_flag"] == 0
    assert c_n4["y_flag"] == 0
    assert c_n4["ip_flag"] == 1
    expected_ln_n4 = 2.226 + 0.053 * (100.0 * 15 / 23) - 1.052
    assert c_n4["ln_t_half"] == pytest.approx(expected_ln_n4, abs=1e-4)

    assert c_n8["w_flag"] == 1
    assert c_n8["ip_flag"] == 1
    expected_ln_n8 = 2.226 + 0.053 * (100.0 * 13 / 22) - 1.515 - 1.052
    assert c_n8["ln_t_half"] == pytest.approx(expected_ln_n8, abs=1e-4)


def test_mod2_redundant_connectors_and_viability_filtering(control_records):
    """
    Verifica los 12 conectores redundantes (5 modelos ACP + 5 modelos AMP + ToxinPred3 + HemoPI2),
    el espectro de 11 cepas (PyAMPA), los 6 tejidos tumorales (xDeep-AcPEP) y los filtros.
    """
    status = get_connectors_status()
    expected_tools = {
        "anticp2", "mtl_acp", "mlacp2", "xdeep_acpep", "acp_bc", "ennaact",
        "pyampa", "macrel", "ampeppy", "campr4", "dbaasp_pga",
        "toxinpred3", "hemopi2",
    }
    assert set(status.keys()) == expected_tools

    records_list = list(control_records.values())
    cfg = FilterConfig(min_acp_score=2.5, max_tox_hemo_sum=0.7, min_hc50_um=120.0)
    viable, excluded = apply_viability_filters_to_pool(records_list, filter_cfg=cfg)

    assert {r.name for r in excluded} == {"C0 (Control Negativo)"}
    assert {r.name for r in viable} == {"C1", "C2", "C3", "C4"}

    c4 = control_records["C4"]
    f = c4.functional
    assert set(f.strain_activities.keys()) == set(PYAMPA_STRAINS)
    assert set(f.tissue_ic50_um.keys()) == set(XDEEP_ACPEP_TISSUES)
    assert 0.85 <= f.acp_ensemble_prob <= 1.0
    assert 0.85 <= f.amp_ensemble_prob <= 1.0
    assert f.mlacp2_prob > 0.80 and f.xdeep_acpep_prob > 0.80 and f.acp_bc_prob > 0.80 and f.ennaact_prob > 0.80
    assert f.macrel_amp_prob > 0.80 and f.ampeppy_prob > 0.80 and f.campr4_prob > 0.80 and f.dbaasp_pga_prob > 0.80


def test_mod1_and_mod2_plotly_visualizations(control_records):
    records_list = list(control_records.values())
    c1 = control_records["C1"]

    fig_wheel = plot_helical_wheel(c1)
    assert fig_wheel is not None and len(fig_wheel.data) >= 4

    fig_2d = plot_chemical_space_2d(records_list, x_col="shannon_entropy", y_col="flexibility_avg")
    assert fig_2d is not None and len(fig_2d.data) == 1

    fig_3d = plot_response_surface_3d(records_list)
    assert fig_3d is not None and any(trace.type == "surface" for trace in fig_3d.data)

    fig_clust = plot_hierarchical_clustering(records_list)
    assert fig_clust is not None and any(trace.type == "heatmap" for trace in fig_clust.data)

    fig_quad = plot_viability_quadrants(records_list)
    assert fig_quad is not None and len(fig_quad.data) == 1

    fig_radar = plot_multiobjective_radar(records_list)
    assert fig_radar is not None and len(fig_radar.data) == len(records_list)

    fig_red_acp = plot_redundant_predictors_comparison(records_list, domain="ACP")
    assert fig_red_acp is not None and len(fig_red_acp.data) == 6

    fig_red_amp = plot_redundant_predictors_comparison(records_list, domain="AMP")
    assert fig_red_amp is not None and len(fig_red_amp.data) == 6

    fig_tissues = plot_xdeep_acpep_tissues_heatmap(records_list)
    assert fig_tissues is not None and any(trace.type == "heatmap" for trace in fig_tissues.data)

    fig_strains = plot_pyampa_strain_heatmap(records_list)
    assert fig_strains is not None and any(trace.type == "heatmap" for trace in fig_strains.data)

    fig_cavaco = plot_cavaco_halflife_breakdown(records_list)
    assert fig_cavaco is not None and any(trace.type == "bar" for trace in fig_cavaco.data)


def test_mod3_peptide_vault_db_and_m1_precalculation(tmp_path):
    """
    Verifica la inicialización de la bóveda local, la ingesta automática de archivos en
    data/dbs_raw/ y el precálculo en lote de los descriptores del Módulo 1.
    """
    test_db_path = tmp_path / "test_vault.duckdb"
    vault = PeptideVaultDB(db_path=test_db_path)
    total = vault.ensure_populated()
    assert total >= 50

    df = vault.load_dataframe()
    assert len(df) == total
    for col in DB_DESCRIPTOR_COLUMNS:
        assert col in df.columns, f"Falta columna M1 precalculada {col} en PeptideVaultDB"

    cats = set(df["activity_category"].unique())
    assert {"Dual AMP+ACP", "ACP", "AMP", "Hemolytic/Toxic"}.issubset(cats)

    # Verificar parser FASTA en memoria
    fasta_sample = (
        ">TEST_001|TestAmpPep|Dual AMP+ACP|E. coli\n"
        "GFLKAIKHVGKAVGKAALKAVKK\n"
    )
    parsed = vault.parse_file_content(fasta_sample, filename="sample.fasta", default_source="DRAMP")
    assert len(parsed) == 1
    assert parsed[0]["name"] == "TestAmpPep"
    assert parsed[0]["activity_category"] == "Dual AMP+ACP"


def test_mod3_async_database_sync_client(tmp_path, monkeypatch):
    """
    Verifica el cliente asíncrono (AsyncDatabaseSyncClient) de forma aislada (sin red en vivo)
    con degradación elegante y reporte explícito `used_fallback`.
    """
    test_db_path = tmp_path / "test_async_vault.duckdb"
    vault = PeptideVaultDB(db_path=test_db_path)
    sync_client = AsyncDatabaseSyncClient(vault, timeout_sec=1.0)

    async def _fake_offline_dbaasp(client, limit=25):
        return [], "DBAASP API mock offline"

    monkeypatch.setattr(sync_client, "_fetch_dbaasp_async", _fake_offline_dbaasp)
    res = sync_client.sync_all_blocking(max_remote_records=10)

    assert res["status"] == "completed"
    assert res["used_fallback"] is True
    assert res["total_in_vault"] >= 55
    assert isinstance(res["messages"], list) and len(res["messages"]) >= 1


def test_mod3_knn_and_sequence_identity(control_records, tmp_path):
    """
    Verifica la búsqueda de vecinos más cercanos (k-NN) en el espacio de descriptores M1
    aislada en `tmp_path` junto con identidad global (Biopython) y Levenshtein.
    """
    vault = PeptideVaultDB(db_path=tmp_path / "knn_vault.duckdb")
    df_db = vault.load_dataframe()

    c1 = control_records["C1"]
    c11 = control_records["C2"]
    assert compute_levenshtein_distance(c1.canonical_sequence, c11.canonical_sequence) == 2
    ident = compute_pairwise_identity_pct(c1.canonical_sequence, c11.canonical_sequence)
    assert ident == pytest.approx(100.0 * 21 / 23, abs=0.5)

    hits = find_nearest_neighbors(c1, df_db, k=8)
    assert len(hits) == 8
    dists = [h.descriptor_distance for h in hits]
    assert dists == sorted(dists)
    assert any(h.activity_category == "Dual AMP+ACP" for h in hits[:4])

    fig_knn = plot_knn_distance_comparison(c1.name, hits)
    assert fig_knn is not None and len(fig_knn.data) >= 1


def test_mod3_manifold_2d_and_som_kohonen_hotspots(control_records, tmp_path):
    """
    Verifica la proyección 2D (UMAP real DB-fit congelado), el entrenamiento del Mapa
    Autoorganizado de Kohonen (MiniSom) y la detección de Hotspots químicos inexplorados.
    """
    vault = PeptideVaultDB(db_path=tmp_path / "manifold_vault.duckdb")
    df_db = vault.load_dataframe()
    pool_list = list(control_records.values())

    proj_df, method_lbl = compute_2d_manifold_projection(
        df_db, pool_list, method="umap"
    )
    assert len(proj_df) == len(df_db) + len(pool_list)
    assert "proj_x" in proj_df.columns and "proj_y" in proj_df.columns
    assert proj_df["is_pool"].sum() == len(pool_list)
    assert "UMAP" in method_lbl

    fig_manifold = plot_chemical_space_manifold_2d(proj_df, method_lbl)
    assert fig_manifold is not None and len(fig_manifold.data) >= 2

    som_res = compute_som_grid_analysis(df_db, pool_list, grid_size=(6, 6))
    assert som_res["occupancy_grid"].shape == (6, 6)
    assert som_res["potential_grid"].shape == (6, 6)
    assert int(som_res["occupancy_grid"].sum()) == len(df_db)
    assert len(som_res["pool_bmus"]) == len(pool_list)
    assert len(som_res["hotspots"]) >= 1

    first_hs = som_res["hotspots"][0]
    assert "net_charge_ph7_4" in first_hs.target_descriptors
    assert "mu_h" in first_hs.target_descriptors

    fig_som = plot_som_kohonen_map(som_res, metric_mode="potential")
    assert fig_som is not None and any(trace.type == "heatmap" for trace in fig_som.data)


def test_panel4_motor_a_polar_cationicity_mutator(control_records, monomer_dict):
    """
    Verifica que el Motor A ('increase_cationicity_polar'):
    - Respete la ausencia de bloqueos por defecto y los bloqueos manuales del usuario.
    - Mute exclusivamente hacia K/R en la cara polar (delta_phi_polar_deg <= 70°).
    - Respete el límite de 1 a 5 mutaciones simultáneas.
    - Incremente la carga neta preservando o mejorando la anfipaticidad (mu_h).
    """
    c1 = control_records["C1"]
    guide_df = compute_positional_conservation_guide(c1, polar_angle_limit_deg=70.0)
    assert len(guide_df) == 23
    assert all(s == "🔓 Libre" for s in guide_df["Estado Bloqueo Manual"])

    # Bloquear manualmente las posiciones 1..4 (GFLK) y ejecutar Motor A con máx. 4 mutaciones
    locked = [1, 2, 3, 4]
    polar_positions_70 = {
        pt.index for pt in c1.helical.wheel_points if pt.delta_phi_polar_deg <= 70.0
    }

    candidates = run_physicochemical_intention_mutator(
        seed_record=c1,
        intention_mode="increase_cationicity_polar",
        max_mutations=4,
        locked_positions=locked,
        polar_angle_limit_deg=70.0,
        cationic_preference="KR",
        max_candidates=12,
        monomer_dict=monomer_dict,
    )
    assert len(candidates) >= 3

    for cand in candidates:
        assert 1 <= cand.hamming_distance <= 4
        assert cand.record.canonical_sequence[:4] == "GFLK"
        # Todas las posiciones mutadas deben pertenecer a la cara polar y mutar hacia K o R
        for pos_mut in cand.mutated_positions:
            assert pos_mut not in locked
            assert pos_mut in polar_positions_70
            assert cand.record.canonical_sequence[pos_mut - 1] in ("K", "R")

    best_cand = candidates[0]
    assert best_cand.delta_charge > 0.0
    assert best_cand.record.helical.mu_h >= c1.helical.mu_h - 0.02


def test_panel4_motor_b_infill_mutator_nsga2(control_records, monomer_dict):
    """
    Verifica que el Motor B (Infill Mutator con NSGA-II) extrapole variantes desde la
    secuencia semilla hacia una coordenada vacía (X*, Y*) en el espacio químico 2D,
    respetando 1 <= d_Hamming <= 5 y las posiciones bloqueadas manualmente.
    """
    c1 = control_records["C1"]
    locked = [1, 2, 3, 4]

    # Definir un punto objetivo (X* = Carga +9.09, Y* = mu_h 0.80)
    target_x = 9.09
    target_y = 0.80
    res = run_infill_mutator_nsga2(
        seed_record=c1,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=target_x,
        target_y=target_y,
        tol_x=0.6,
        tol_y=0.05,
        max_mutations=4,
        locked_positions=locked,
        pop_size=24,
        n_generations=8,
        random_seed=42,
        monomer_dict=monomer_dict,
    )

    pareto = res["pareto_candidates"]
    assert len(pareto) >= 1
    for c in pareto:
        assert 1 <= c.hamming_distance <= 4
        assert c.record.canonical_sequence[:4] == "GFLK"
        assert c.record.generation == c1.generation + 1
        assert c.record.parent_id == c1.id

    # El mutante más cercano a (X*, Y*) debe reducir drásticamente la distancia respecto a la semilla
    closest = min(res["all_candidates"], key=lambda c: c.target_distance_xy)
    assert closest.target_distance_xy < 0.55


def test_panel4_cyclic_reinjection_lineage(control_records, monomer_dict, tmp_path):
    """
    Verifica el cierre del bucle cíclico (reinject_mutants_into_pool) hacia el Módulo 1
    actualizando Gen_N+1 y manteniendo la trazabilidad de linaje (aislado en tmp_path).
    """
    pool = [control_records["C1"], control_records["C4"]]
    vault = PeptideVaultDB(db_path=tmp_path / "cyclic_vault.duckdb")
    cross_df = build_cross_module_summary_df(pool, vault.load_dataframe())
    assert len(cross_df) == 2
    assert "nearest_db_peptide" in cross_df.columns

    cands = run_physicochemical_intention_mutator(
        seed_record=control_records["C1"],
        intention_mode="increase_cationicity_polar",
        max_mutations=3,
        max_candidates=4,
        monomer_dict=monomer_dict,
    )
    added = reinject_mutants_into_pool(pool, cands[:2])
    assert added == 2
    assert len(pool) == 4
    assert pool[-1].generation == control_records["C1"].generation + 1
    assert pool[-1].parent_id == control_records["C1"].id


def test_panel4_plotly_visualizations(control_records, monomer_dict):
    """Verifica la generación de las visualizaciones interactivas del Panel 4."""
    c1 = control_records["C1"]
    pool_list = list(control_records.values())

    infill_res = run_infill_mutator_nsga2(
        seed_record=c1,
        x_col="aliphatic_index",
        y_col="boman_index",
        target_x=98.0,
        target_y=0.35,
        max_mutations=3,
        pop_size=16,
        n_generations=4,
        monomer_dict=monomer_dict,
    )

    fig_traj = plot_infill_chemical_space_trajectory(c1, pool_list, infill_res)
    assert fig_traj is not None and len(fig_traj.data) >= 3

    fig_pareto = plot_pareto_front_tradeoff(infill_res["all_candidates"])
    assert fig_pareto is not None and len(fig_pareto.data) == 1

    fig_align = plot_mutation_alignment_matrix(c1, infill_res["pareto_candidates"])
    assert fig_align is not None and any(trace.type == "heatmap" for trace in fig_align.data)


def test_session_manager_save_and_load(tmp_path, control_records):
    """Verifica el guardado y la carga íntegra de sesiones en formato JSON."""
    from src.session_manager import (
        list_saved_sessions,
        load_session_from_file,
        save_session_to_file,
        serialize_session_state,
    )

    pool_list = list(control_records.values())
    cfg = FilterConfig(
        min_acp_score=2.6,
        min_amp_prob=0.80,
        max_tox_hemo_sum=0.65,
        min_hc50_um=130.0,
        targeting_mode="AMP_FOCUSED",
    )
    payload = serialize_session_state(
        session_name="Test Session 01",
        peptide_pool=pool_list,
        filter_config=cfg,
        active_generations={"Gen_0": True, "Gen_1": False},
        selected_peptide_ids=[pool_list[1].id],
        infill_target_point={"net_charge_ph7_4": 8.0, "mu_h": 0.78},
    )
    saved_path = save_session_to_file("Test Session 01", payload, sessions_dir=tmp_path)
    assert saved_path.exists()
    assert saved_path in list_saved_sessions(sessions_dir=tmp_path)

    restored = load_session_from_file(saved_path)
    assert restored["filter_config"].targeting_mode == "AMP_FOCUSED"
    assert restored["filter_config"].min_amp_prob == pytest.approx(0.80, abs=1e-6)
    assert restored["active_generations"] == {"Gen_0": True, "Gen_1": False}
    assert restored["selected_peptide_ids"] == [pool_list[1].id]
    assert len(restored["peptide_pool"]) == len(pool_list)
    assert restored["peptide_pool"][1].canonical_sequence == pool_list[1].canonical_sequence


def test_targeting_modes_amp_acp_mixed(control_records):
    """Verifica los tres planes de direccionamiento (AMP, ACP, Mixto) y el Decision Advisor."""
    from src.functional_mod2 import get_targeting_weights, suggest_next_best_action

    w_amp = get_targeting_weights("AMP_FOCUSED")
    w_acp = get_targeting_weights("ACP_FOCUSED")
    w_mix = get_targeting_weights("MIXED_DUAL")
    assert w_amp["amp"] > w_amp["acp"]
    assert w_acp["acp"] > w_acp["amp"]
    assert w_mix["acp"] == w_mix["amp"]

    recs = list(control_records.values())
    for mode in ("MIXED_DUAL", "AMP_FOCUSED", "ACP_FOCUSED"):
        cfg = FilterConfig(targeting_mode=mode)
        viable, excluded = apply_viability_filters_to_pool(recs, filter_cfg=cfg)
        assert {r.name for r in excluded} == {"C0 (Control Negativo)"}
        assert {r.name for r in viable} == {"C1", "C2", "C3", "C4"}

    adv_wt = suggest_next_best_action(control_records["C0 (Control Negativo)"])
    assert "Truncamiento" in adv_wt
    adv_n8 = suggest_next_best_action(control_records["C4"])
    assert "óptimo" in adv_n8


def test_selected_ids_highlighting_in_plots(control_records):
    """Verifica que el resaltado sincronizado (`selected_ids`) funcione en gráficas 2D, 3D y radar."""
    recs = list(control_records.values())
    sel_ids = [control_records["C1"].id, control_records["C4"].id]

    fig_2d = plot_chemical_space_2d(recs, selected_ids=sel_ids)
    assert any("⭐" in str(t) for t in fig_2d.data[0].text)

    fig_3d = plot_response_surface_3d(recs, selected_ids=sel_ids)
    scatter3d_trace = [tr for tr in fig_3d.data if tr.type == "scatter3d"][0]
    assert any("⭐" in str(t) for t in scatter3d_trace.text)

    fig_quad = plot_viability_quadrants(recs, selected_ids=sel_ids)
    assert any("⭐" in str(t) for t in fig_quad.data[0].text)

    fig_radar = plot_multiobjective_radar(recs, selected_ids=sel_ids)
    assert any("⭐" in str(tr.name) for tr in fig_radar.data)


def test_verify_system_controls_ok(monomer_dict):
    """Verifies real-time hidden system verification check returns 5/5 OK for C0 and C1-C4."""
    from src.ingest_panel0 import verify_system_controls

    status = verify_system_controls(monomer_dict=monomer_dict)
    assert status["all_ok"] is True
    assert status["passed_count"] == 5
    assert status["total_count"] == 5
    names = [row["Control"] for row in status["rows"]]
    assert names == ["C0 (Control Negativo)", "C1", "C2", "C3", "C4"]
    assert all(row["Verificación"] == "OK" for row in status["rows"])


def test_no_legacy_peptide_names_in_public_surfaces():
    """Ensures no Cruzioseptin/CZS5/N4/N8 strings remain in UI, src, manual, citations, or seed CSV."""
    import pathlib
    import re

    forbidden = re.compile(r"cruzioseptin|crucioseptin|czs5|n4[-_]\d+|n8[-_]\d+", re.I)
    root = pathlib.Path(__file__).resolve().parent.parent
    files_to_check = (
        [
            root / "app.py",
            root / "README.md",
            root / "CITATIONS.md",
            root / "docs" / "manual_usuario_y_calculos.md",
            root / "data" / "dbs_raw" / "curated_amp_acp_reference.csv",
            root / "data" / "dbs_raw" / "README.md",
        ]
        + sorted((root / "src").rglob("*.py"))
        + sorted((root / "ui").rglob("*.py"))
    )

    offenders = []
    for p in files_to_check:
        if not p.is_file():
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if forbidden.search(line):
                offenders.append(f"{p.relative_to(root)}:{lineno}: {line.strip()[:80]}")

    assert not offenders, "Legacy peptide references found:\n" + "\n".join(offenders)
