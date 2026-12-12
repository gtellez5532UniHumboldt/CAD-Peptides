"""
Suite de conformidad documental e integridad de infraestructura para:
Infraestructura Transversal, Sesiones, Reportes y Almacenamiento
(ref/07_infraestructura_sesiones_reportes_storage.md).

Discrepancias verificadas frente a ref/07 y la especificación de auditoría (documentadas sin modificar src/ ni ui/):
1. `src/exceptions.py:14` y `ref/07` (líneas 22, 33-37) definen la excepción raíz como
   `PepDesignError` (NO `CadPeptidesError`).
2. Ni `ui/session_schema.py` ni `app.py` definen una constante `PAGE_SPEC`; en su lugar,
   `app.py:48-57` declara la lista inline `pages = [st.Page(...), ...]` con las 8 páginas
   documentadas en `ref/07` (líneas 151-159).
3. En `src/session_manager.py:171-219`, `_reconstruct_peptide_record` omite los 7 campos de
   Fase 4 de `FunctionalPrediction` (`channel_predictions`, `estimated_mic_um`,
   `epistemic_disagreement`, `chemistry_gap_flags`, `calibrated_by_family_id`,
   `family_calibration_deltas`, `prediction_snapshot_pre_wetlab`) al deserializar sesiones v2.0,
   degradándolos silenciosamente a sus valores por defecto aunque `to_dict()` sí los serializa.
4. En `src/session_manager.py:137`, `int(hel_raw.get("mu_h_window_size", 11)) or 11`
   convierte `mu_h_window_size == 0` (ventana global) en `11` al reconstruir `wheel_points`.
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path
from typing import Any, Dict

import duckdb
import pytest

import src.exceptions as exc_mod
from src.active_learning import WetLabAssayLog
from src.descriptors_mod1 import enrich_peptide_record
from src.exceptions import (
    ArtifactIntegrityError,
    PepDesignError,
    PredictorUnavailableError,
    SchemaMigrationError,
    SequenceValidationError,
)
from src.ingest_panel0 import load_monomer_dictionary, parse_modified_sequence_string
from src.models import FilterConfig, PeptideRecord
from src.report_exporter import HAS_REPORTLAB, build_global_report_bundle
from src.session_manager import (
    SESSION_SCHEMA_VERSION,
    delete_peptides_from_pool,
    deserialize_session_state,
    fork_pool_from_selection,
    load_session_from_file,
    save_session_to_file,
    serialize_session_state,
)
from src.storage.artifacts import (
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    compute_file_sha256,
    load_verified_joblib,
    manifest_path_for,
    save_verified_joblib,
    validate_path_within_root,
    verify_artifact_manifest,
    write_artifact_manifest,
)
from src.storage.migrations import (
    DEFAULT_ALLOWED_SQL_TYPES,
    Migration,
    apply_migrations,
    build_in_placeholders,
    get_current_schema_version,
    safe_add_columns,
    validate_sql_identifier,
)
from src.structure_3d import predict_structure_3d
from src.vault.store_duckdb import PeptideVaultDB
from ui.session_schema import (
    DYNAMIC_WIDGET_EXACT_KEYS,
    DYNAMIC_WIDGET_PREFIXES,
    STATE_DEFAULT_FACTORIES,
    ActivePageContext,
    AppSessionState,
    get_app_state,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.unit
def test_peptide_record_lineage_filter_config_and_exceptions_hierarchy() -> None:
    # 1. PeptideRecord lineage defaults
    rec = PeptideRecord(
        id="pep_001",
        name="TestSeed",
        raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        canonical_sequence="GFLKAIKHVGKAVGKAALKAVKK",
    )
    assert rec.id == "pep_001"
    assert rec.parent_id is None
    assert rec.generation == 0
    assert rec.origin_module == "Panel0_Ingest"
    assert rec.locked_positions == []
    assert rec.notes == ""

    flat = rec.to_flat_dict()
    assert flat["id"] == "pep_001"
    assert flat["parent_id"] == "-"
    assert flat["generation"] == "Gen_0"
    assert flat["generation_num"] == 0
    assert flat["origin_module"] == "Panel0_Ingest"

    # 2. FilterConfig defaults (ref/07 §3)
    fcfg = FilterConfig()
    assert fcfg.min_acp_score == 2.5
    assert fcfg.min_amp_prob == 0.75
    assert fcfg.max_tox_hemo_sum == 0.7
    assert fcfg.min_hc50_um == 120.0
    assert fcfg.targeting_mode == "MIXED_DUAL"
    assert fcfg.exclude_out_of_domain is True

    # 3. Jerarquía de excepciones: PepDesignError (no CadPeptidesError)
    assert not hasattr(exc_mod, "CadPeptidesError")
    assert issubclass(PepDesignError, Exception)
    assert issubclass(SequenceValidationError, (PepDesignError, ValueError))
    assert issubclass(PredictorUnavailableError, (PepDesignError, RuntimeError))
    assert issubclass(ArtifactIntegrityError, (PepDesignError, ValueError))
    assert issubclass(SchemaMigrationError, (PepDesignError, RuntimeError))


@pytest.mark.unit
def test_storage_migrations_idempotent_schema_version_on_fresh_duckdb(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh_audit.duckdb"
    allowed_tables = ("sample_peptides",)

    def _m1(conn: Any, _is_duckdb: bool) -> None:
        conn.execute("CREATE TABLE IF NOT EXISTS sample_peptides (id TEXT PRIMARY KEY, seq TEXT NOT NULL);")

    def _m2(conn: Any, is_duckdb: bool) -> None:
        safe_add_columns(
            conn,
            "sample_peptides",
            [("score", "DOUBLE"), ("is_active", "BOOLEAN")],
            is_duckdb=is_duckdb,
            allowed_tables=allowed_tables,
        )

    migrations = (Migration(2, "add_score", _m2), Migration(1, "init_table", _m1))

    with duckdb.connect(str(db_path)) as conn:
        assert get_current_schema_version(conn) == 0
        applied_first = apply_migrations(conn, migrations, is_duckdb=True)
        assert applied_first == [1, 2]
        assert get_current_schema_version(conn) == 2

        # Re-ejecución idempotente: no aplica migraciones ni duplica filas
        applied_second = apply_migrations(conn, migrations, is_duckdb=True)
        assert applied_second == []
        assert get_current_schema_version(conn) == 2
        rows = conn.execute("SELECT version, name FROM schema_version ORDER BY version;").fetchall()
        assert rows == [(1, "init_table"), (2, "add_score")]

        # Guardias SQL
        assert validate_sql_identifier("sample_peptides", allowlist=allowed_tables) == "sample_peptides"
        assert build_in_placeholders(3) == "?, ?, ?"
        assert "DOUBLE" in DEFAULT_ALLOWED_SQL_TYPES
        with pytest.raises(SchemaMigrationError):
            validate_sql_identifier("sample_peptides; DROP TABLE schema_version;")
        with pytest.raises(SchemaMigrationError):
            safe_add_columns(
                conn,
                "sample_peptides",
                [("bad_col", "VARCHAR(999)")],
                is_duckdb=True,
                allowed_tables=allowed_tables,
            )
        with pytest.raises(SchemaMigrationError):
            build_in_placeholders(0)

    # Almacenes productivos aislados en tmp_path
    vault = PeptideVaultDB(db_path=tmp_path / "vault_iso.duckdb")
    vault.initialize_schema()
    vault.initialize_schema()
    assert vault.count_entries() == 0

    wlog = WetLabAssayLog(db_path=tmp_path / "wetlab_iso.duckdb")
    with wlog._connect() as wconn:
        assert get_current_schema_version(wconn) == 2


@pytest.mark.unit
def test_storage_artifacts_sha256_one_byte_tamper_and_path_traversal(tmp_path: Path) -> None:
    art_file = tmp_path / "weights.bin"
    original_bytes = b"CAD-PEPTIDES-ARTIFACT-PAYLOAD-0123456789"
    art_file.write_bytes(original_bytes)

    manifest_p = write_artifact_manifest(art_file, artifact_type="test_weights", extra_metadata={"round": 1})
    assert manifest_p == manifest_path_for(art_file)
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest_data["schema_version"] == ARTIFACT_MANIFEST_SCHEMA_VERSION
    assert manifest_data["size_bytes"] == len(original_bytes)
    assert manifest_data["sha256"] == compute_file_sha256(art_file)
    assert verify_artifact_manifest(art_file, expected_type="test_weights", require_manifest=True) is True

    # Rechazo ante tipo inesperado
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_manifest(art_file, expected_type="other_type", require_manifest=True)

    # Rechazo estricto ante alteración de 1 solo byte
    tampered = bytearray(original_bytes)
    tampered[-1] ^= 0x01
    art_file.write_bytes(bytes(tampered))
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_manifest(art_file, expected_type="test_weights", require_manifest=True)

    # Rechazo de path traversal
    root_dir = tmp_path / "sandbox"
    root_dir.mkdir()
    inside = root_dir / "nested" / "ok.json"
    inside.parent.mkdir()
    inside.write_text("{}", encoding="utf-8")
    assert validate_path_within_root(inside, root_dir) == inside.resolve()

    escaped = root_dir / ".." / "weights.bin"
    with pytest.raises(ArtifactIntegrityError):
        validate_path_within_root(escaped, root_dir)

    # Verificación joblib encapsulada + expected_cls
    jb_path = save_verified_joblib({"k": 1}, tmp_path / "dict_model.joblib", artifact_type="dict_model")
    assert load_verified_joblib(jb_path, expected_type="dict_model", expected_cls=dict, require_manifest=True) == {"k": 1}
    with pytest.raises(ArtifactIntegrityError):
        load_verified_joblib(jb_path, expected_type="dict_model", expected_cls=list, require_manifest=True)


@pytest.mark.unit
def test_session_manager_v2_compact_roundtrip_atomic_save_and_fork(tmp_path: Path) -> None:
    monomers = load_monomer_dictionary()
    raw_seq = "Ac-GFL[Orn]AIK[dK]VGKAVGKAALKAVKK-NH2"
    can_seq, chem_info = parse_modified_sequence_string(raw_seq, monomer_dict=monomers)
    rec = PeptideRecord(
        id="pep_mod_1",
        name="ModSeed",
        raw_sequence=raw_seq,
        canonical_sequence=can_seq,
        parent_id="root_0",
        generation=2,
        origin_module="Panel4_MotorA",
        locked_positions=[1, 4, 8],
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=monomers, filter_cfg=FilterConfig())
    assert len(rec.helical.wheel_points) == len(can_seq)

    # Registrar explícitamente comportamiento de campos Fase 4 antes de serializar
    rec.functional.estimated_mic_um = 4.25
    rec.functional.calibrated_by_family_id = "camp_audit"
    rec.functional.channel_predictions = {"macrel_amp": 0.91}

    payload = serialize_session_state(
        session_name="Proyecto Audit/2026!",
        peptide_pool=[rec],
        filter_config=FilterConfig(targeting_mode="AMP_FOCUSED", min_hc50_um=140.0),
        active_generations={"Gen_2": True},
        selected_peptide_ids=[rec.id],
        infill_target_point={"net_charge_ph7_4": 7.5, "mu_h": 0.72},
    )
    assert payload["schema_version"] == SESSION_SCHEMA_VERSION
    assert payload["peptide_pool"][0]["helical"]["wheel_points"] == []

    saved_path = save_session_to_file("Proyecto Audit/2026!", payload, sessions_dir=tmp_path)
    assert saved_path.exists()
    assert not list(tmp_path.glob("*.tmp"))

    restored = load_session_from_file(saved_path)
    assert restored["schema_version"] == "2.0"
    assert restored["filter_config"].targeting_mode == "AMP_FOCUSED"
    assert restored["filter_config"].min_hc50_um == pytest.approx(140.0)

    r_rec = restored["peptide_pool"][0]
    assert r_rec.chem_info.n_term_mod == "Ac"
    assert r_rec.chem_info.c_term_mod == "NH2"
    assert r_rec.chem_info.non_natural_positions == {4: "Orn", 8: "dK"}
    assert r_rec.locked_positions == [1, 4, 8]
    assert r_rec.parent_id == "root_0"
    assert r_rec.generation == 2
    assert len(r_rec.helical.wheel_points) == len(can_seq)
    assert r_rec.helical.mu_h == pytest.approx(rec.helical.mu_h, abs=1e-6)

    # P0 fix: _reconstruct_peptide_record preserva campos Fase 4 de FunctionalPrediction
    assert r_rec.functional.calibrated_by_family_id == "camp_audit"
    assert r_rec.functional.channel_predictions == {"macrel_amp": 0.91}
    assert r_rec.functional.estimated_mic_um == pytest.approx(4.25)

    # P0 fix: mu_h_window_size == 0 (ventana global) no se sobreescribe con 11 al recargar
    rec_global = PeptideRecord(
        id="pep_win0",
        name="GlobalWin",
        raw_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        canonical_sequence="GFLKAIKHVGKAVGKAALKAVKK",
        chem_info=parse_modified_sequence_string("GFLKAIKHVGKAVGKAALKAVKK", monomer_dict=monomers)[1],
    )
    enrich_peptide_record(rec_global, monomer_dict=monomers, filter_cfg=FilterConfig())
    rec_global.helical.mu_h_window_size = 0
    pl_win0 = serialize_session_state(
        session_name="Win0",
        peptide_pool=[rec_global],
        filter_config=FilterConfig(),
        active_generations={"Gen_0": True},
        selected_peptide_ids=[],
    )
    restored_win0 = deserialize_session_state(pl_win0)["peptide_pool"][0]
    assert restored_win0.helical.mu_h_window_size == 0

    # JSON corrupto o sin peptide_pool lanza ValueError
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_session_from_file(bad_json)
    with pytest.raises(ValueError):
        deserialize_session_state({"schema_version": "2.0"})

    # Bifurcación (fork) y eliminación del pool
    rec_b = PeptideRecord(id="pep_2", name="Other", raw_sequence="GFLKAIKHVGKAVGKAALKAVKK", canonical_sequence="GFLKAIKHVGKAVGKAALKAVKK", generation=3, parent_id="pep_mod_1")
    forked_clean = fork_pool_from_selection([rec, rec_b], [rec.id], reset_to_gen0=True)
    assert len(forked_clean) == 1
    assert forked_clean[0].generation == 0 and forked_clean[0].parent_id is None
    forked_clean[0].name = "MutatedCopy"
    assert rec.name == "ModSeed"

    forked_keep = fork_pool_from_selection([rec, rec_b], [rec_b.id], reset_to_gen0=False)
    assert forked_keep[0].generation == 3 and forked_keep[0].parent_id == "pep_mod_1"

    kept, n_del = delete_peptides_from_pool([rec, rec_b], [rec_b.id])
    assert n_del == 1 and [x.id for x in kept] == [rec.id]


@pytest.mark.integration
def test_reporting_bundle_pdf_zip_and_offline_html(tmp_path: Path) -> None:
    assert HAS_REPORTLAB is True
    monomers = load_monomer_dictionary()
    seqs = [
        ("Pep_A", "GFLKAIKHVGKAVGKAALKAVKK"),
        ("Pep_B", "GFLKHWKHLGKGLGKALKAFKK"),
    ]
    records = []
    for idx, (nm, sq) in enumerate(seqs):
        can_s, ci = parse_modified_sequence_string(sq, monomer_dict=monomers)
        rec = PeptideRecord(id=f"rep_{idx}", name=nm, raw_sequence=sq, canonical_sequence=can_s, chem_info=ci)
        enrich_peptide_record(rec, monomer_dict=monomers, filter_cfg=FilterConfig())
        records.append(rec)

    rep_3d = predict_structure_3d(records[0], backend="idealized", allow_network=False)
    with pytest.raises(ValueError):
        build_global_report_bundle(project_name="Empty", records=[], filter_cfg=FilterConfig())

    pdf_bytes, zip_bytes, manifest = build_global_report_bundle(
        project_name="Audit_Ref07_Bundle",
        records=records,
        filter_cfg=FilterConfig(targeting_mode="MIXED_DUAL"),
        selected_ids=[records[0].id],
        structure_reports={records[0].id: rep_3d},
        include_interactive_html=True,
        include_panel_html=True,
    )
    assert pdf_bytes.startswith(b"%PDF-")

    zip_file = tmp_path / "bundle.zip"
    zip_file.write_bytes(zip_bytes)
    with zipfile.ZipFile(zip_file, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        expected_pages = {
            "paneles_html/plotly.min.js",
            "paneles_html/index.html",
            "paneles_html/modulo_1_descriptores.html",
            "paneles_html/modulo_2_funcional.html",
            "paneles_html/modulo_3_topologia_knn.html",
            "paneles_html/panel_4_mutadores.html",
            "paneles_html/panel_5_3d_active_learning.html",
        }
        assert expected_pages.issubset(names)
        assert "tablas/m1_descriptores_desarrollabilidad.csv" in names
        assert "tablas/m2_prediccion_funcional_conformal.csv" in names
        assert "graficos_png/m1_chemical_space_2d.png" in names
        assert "graficos_png/m2_viability_quadrants.png" in names
        assert "modelos_3d_pdb/resumen_3d.json" in names
        assert "sesion_reproducible.json" in names
        assert "manifest_reporte.json" in names

        m1_html = zf.read("paneles_html/modulo_1_descriptores.html").decode("utf-8")
        assert '<script src="plotly.min.js"></script>' in m1_html
        assert "cdn.plot.ly" not in m1_html

        snap_json = json.loads(zf.read("sesion_reproducible.json").decode("utf-8"))
        assert snap_json["schema_version"] == "2.0"
        assert snap_json["peptide_pool"][0]["helical"]["wheel_points"] == []

    assert manifest["n_peptides"] == 2
    assert manifest["n_panel_html"] == 6
    assert manifest["offline_plotlyjs_bundled"] is True


@pytest.mark.unit
def test_ui_session_schema_defaults_and_app_page_alignment() -> None:
    backing: Dict[str, Any] = {}
    state = get_app_state(backing)
    assert isinstance(state, AppSessionState)
    state.ensure_defaults()

    for key in STATE_DEFAULT_FACTORIES:
        assert key in backing
    assert state.project_name == "Proyecto_Demo_CAD_Peptides"
    assert state.vault_version == 0
    assert state.selected_peptide_ids == []
    assert state.active_generations == {}
    assert state.filter_config.targeting_mode == "MIXED_DUAL"
    assert "toggle_pool_" in DYNAMIC_WIDGET_PREFIXES
    assert "m2_exclude_ood_chk" in DYNAMIC_WIDGET_EXACT_KEYS

    ctx = ActivePageContext(
        monomer_dict={},
        peptide_pool=state.peptide_pool,
        filtered_pool=state.filtered_pool,
        vault_db=None,  # type: ignore[arg-type]
        selected_ids=state.selected_peptide_ids,
        filter_config=state.filter_config,
        state=state,
    )
    assert ctx.state is state

    # Verificar alineación de páginas en app.py (documentando ausencia de PAGE_SPEC)
    import ui.session_schema as schema_mod

    assert not hasattr(schema_mod, "PAGE_SPEC")
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_src)
    page_paths = [
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Page"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]
    assert page_paths == [
        "ui/pages/p0_ingest.py",
        "ui/pages/m1_descriptors.py",
        "ui/pages/m2_functional.py",
        "ui/pages/m3_database.py",
        "ui/pages/p4_mutator.py",
        "ui/pages/p5_validation.py",
        "ui/pages/p6_autopilot.py",
        "ui/pages/manual.py",
    ]
    for rel_p in page_paths:
        assert (REPO_ROOT / rel_p).is_file(), f"Missing page file: {rel_p}"
