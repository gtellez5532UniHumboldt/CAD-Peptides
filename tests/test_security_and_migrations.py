"""Pruebas unitarias de excepciones, migraciones DuckDB, integridad SHA-256 y calibrador sin pickle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.active_learning import WetLabAssayLog
from src.descriptors_mod1 import enrich_peptide_record
from src.embeddings_plm import EmbeddingDiskCache
from src.exceptions import (
    ArtifactIntegrityError,
    PepDesignError,
    PredictorUnavailableError,
    SchemaMigrationError,
    SequenceValidationError,
)
from src.ml_predictors_mod2 import ConformalPLMPredictorSuite
from src.models import FunctionalPrediction, PeptideRecord
from src.storage import (
    apply_migrations,
    build_in_placeholders,
    get_current_schema_version,
    load_verified_joblib,
    manifest_path_for,
    save_verified_joblib,
    validate_path_within_root,
    validate_sql_identifier,
    verify_artifact_manifest,
)
from src.vault.store_duckdb import PeptideVaultDB
from src.wetlab_calibration import FamilyCalibrator, mic_um_to_prob


@pytest.mark.unit
def test_domain_exception_hierarchy() -> None:
    assert issubclass(SequenceValidationError, (PepDesignError, ValueError))
    assert issubclass(PredictorUnavailableError, (PepDesignError, RuntimeError))
    assert issubclass(ArtifactIntegrityError, (PepDesignError, ValueError))
    assert issubclass(SchemaMigrationError, (PepDesignError, RuntimeError))


@pytest.mark.unit
def test_sql_identifier_and_placeholder_validation() -> None:
    assert validate_sql_identifier("wetlab_assays", allowlist=("wetlab_assays",)) == "wetlab_assays"
    assert build_in_placeholders(3) == "?, ?, ?"

    with pytest.raises(SchemaMigrationError):
        validate_sql_identifier("wetlab_assays; DROP TABLE users;--")
    with pytest.raises(SchemaMigrationError):
        validate_sql_identifier("other_table", allowlist=("wetlab_assays",))
    with pytest.raises(SchemaMigrationError):
        build_in_placeholders(0)


@pytest.mark.unit
def test_duckdb_stores_record_idempotent_schema_version(tmp_path: Path) -> None:
    wetlab_db = tmp_path / "wetlab.duckdb"
    w1 = WetLabAssayLog(db_path=wetlab_db)
    w2 = WetLabAssayLog(db_path=wetlab_db)
    conn_w = w2._connect()
    try:
        ver_w = get_current_schema_version(conn_w)
        assert ver_w == 2
        assert apply_migrations(conn_w, (), is_duckdb=True) == []
    finally:
        conn_w.close()
    assert w1.db_path == w2.db_path

    vault_db = tmp_path / "vault.duckdb"
    v1 = PeptideVaultDB(db_path=vault_db)
    v1.initialize_schema()
    with v1._get_duckdb_conn() if v1.use_duckdb else v1._get_sqlite_conn() as conn_v:
        ver_v = get_current_schema_version(conn_v)
        assert ver_v == 2

    cache_db = tmp_path / "plm_cache.duckdb"
    c1 = EmbeddingDiskCache(cache_path=cache_db)
    c2 = EmbeddingDiskCache(cache_path=cache_db)
    if c1.use_duckdb:
        import duckdb  # type: ignore

        with duckdb.connect(str(c2.cache_path)) as conn_c:
            assert get_current_schema_version(conn_c) == 1


@pytest.mark.unit
def test_artifact_manifest_verification_and_path_containment(tmp_path: Path) -> None:
    payload = {"weights": [0.25, 0.75], "version": 1}
    art_path = save_verified_joblib(
        payload,
        tmp_path / "model.joblib",
        artifact_type="unit_test_artifact",
        schema_version=1,
    )
    m_path = manifest_path_for(art_path)
    assert m_path.exists()
    assert verify_artifact_manifest(art_path, expected_type="unit_test_artifact", require_manifest=True) is True
    loaded = load_verified_joblib(art_path, expected_type="unit_test_artifact", expected_cls=dict, require_manifest=True)
    assert loaded == payload

    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_manifest(art_path, expected_type="wrong_type", require_manifest=True)

    # Corrupt artifact binary -> SHA-256 mismatch
    art_path.write_bytes(b"corrupted-binary-payload")
    with pytest.raises(ArtifactIntegrityError):
        load_verified_joblib(art_path, expected_type="unit_test_artifact", require_manifest=True)

    # Missing manifest behavior
    unverified = tmp_path / "legacy.joblib"
    unverified.write_bytes(b"abc")
    assert verify_artifact_manifest(unverified, require_manifest=False) is False
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_manifest(unverified, require_manifest=True)

    # Path traversal containment
    safe_root = tmp_path / "models"
    safe_root.mkdir()
    inside = safe_root / "sub" / "weights.bin"
    inside.parent.mkdir()
    inside.write_bytes(b"ok")
    assert validate_path_within_root(inside, safe_root) == inside.resolve()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"bad")
    with pytest.raises(ArtifactIntegrityError):
        validate_path_within_root(outside, safe_root)


@pytest.mark.unit
def test_family_calibrator_zero_pickle_json_roundtrip_and_tamper_guard(tmp_path: Path) -> None:
    seed_seq = "GFLKAIKHVGKAVGKAALKAVKK"
    variants = [
        ("Seed", seed_seq, 5.0, 140.0),
        ("V1", "GFLKAIKHVGKAVGKAALKAVKR", 4.0, 150.0),
        ("V2", "GFLKAIKHVGKAVGKRALKAVKK", 3.5, 165.0),
        ("V3", "GFLKRIKHVGKAVGKAALKAVKK", 3.0, 155.0),
        ("V4", "GFLKAIKKVGKAVGKAALKAVKK", 2.8, 175.0),
        ("V5", "GFLKAIKHVGKKVGKAALKAVKK", 3.2, 160.0),
        ("V6", "GFLKAIKHVGKAVGKAARKAVKK", 4.5, 130.0),
        ("V7", "GFLKAIKHVGKAVGKAALKKVKK", 3.4, 170.0),
    ]

    matched_pairs = []
    seed_snapshot = None
    for idx, (name, seq, base_mic, base_hc) in enumerate(variants):
        rec = enrich_peptide_record(
            PeptideRecord(id=f"p{idx}", name=name, raw_sequence=seq, canonical_sequence=seq)
        )
        charge_delta = rec.descriptors.net_charge_ph7_4 - 7.0
        obs_mic = max(1.5, base_mic * 2.4 * math.exp(-0.22 * charge_delta))
        obs_hc = max(20.0, base_hc * 0.6)
        snap = {
            "name": name,
            "raw_sequence": seq,
            "canonical_sequence": seq,
            "modification_signature": "CANONICAL",
            "role": "SEED_CONTROL" if idx == 0 else "EXPLOIT_TOP",
            "length": rec.descriptors.length,
            "net_charge_ph7_4": rec.descriptors.net_charge_ph7_4,
            "mu_h": rec.helical.mu_h,
            "hydrophobic_ratio": rec.descriptors.hydrophobic_ratio,
            "boman_index": rec.descriptors.boman_index,
            "aliphatic_index": rec.descriptors.aliphatic_index,
            "helix_propensity_pct": rec.helical.helix_propensity_pct,
            "estimated_mic_um": base_mic,
            "estimated_ic50_um": 14.0,
            "hc50_um": base_hc,
            "channel_predictions": {
                "macrel_amp": mic_um_to_prob(base_mic),
                "plm_amp": mic_um_to_prob(base_mic * 1.15),
                "hemopi2_hc50": base_hc,
                "plm_hc50": base_hc * 0.95,
            },
        }
        if idx == 0:
            seed_snapshot = snap
        matched_pairs.append(
            {
                "snapshot": snap,
                "obs": {
                    "obs_gm_mic_um": obs_mic,
                    "obs_gm_mic_op": "=",
                    "obs_hc50_um": obs_hc,
                    "obs_hc50_op": "=",
                },
            }
        )

    cal = FamilyCalibrator(campaign_id="camp_json_rt", seed_sequence=seed_seq)
    summary = cal.fit(matched_pairs=matched_pairs, seed_snapshot=seed_snapshot, round_num=1)
    assert summary["is_fitted"] is True

    cal_json = tmp_path / "family_calibrator.json"
    cal.save(cal_json)
    assert cal_json.exists()
    assert manifest_path_for(cal_json).exists()

    # Pure UTF-8 JSON (no pickle bytes)
    raw_payload = json.loads(cal_json.read_text(encoding="utf-8"))
    assert raw_payload["artifact_type"] == "family_calibrator"
    assert raw_payload["schema_version"] == 1

    reloaded = FamilyCalibrator.load(cal_json, require_manifest=True)

    probe_a = enrich_peptide_record(
        PeptideRecord(id="probe", name="Probe", raw_sequence="GFLKRIKHVGKKVGKAALKAVKK", canonical_sequence="GFLKRIKHVGKKVGKAALKAVKK")
    )
    probe_a.functional = FunctionalPrediction(
        estimated_mic_um=3.4,
        estimated_ic50_um=14.0,
        hc50_um=155.0,
        amp_ensemble_prob=0.82,
        acp_score=2.2,
        channel_predictions={"macrel_amp": 0.85, "plm_amp": 0.78, "hemopi2_hc50": 155.0, "plm_hc50": 148.0},
    )
    probe_b = enrich_peptide_record(
        PeptideRecord(id="probe", name="Probe", raw_sequence="GFLKRIKHVGKKVGKAALKAVKK", canonical_sequence="GFLKRIKHVGKKVGKAALKAVKK")
    )
    probe_b.functional = FunctionalPrediction(
        estimated_mic_um=3.4,
        estimated_ic50_um=14.0,
        hc50_um=155.0,
        amp_ensemble_prob=0.82,
        acp_score=2.2,
        channel_predictions={"macrel_amp": 0.85, "plm_amp": 0.78, "hemopi2_hc50": 155.0, "plm_hc50": 148.0},
    )

    deltas_orig = cal.apply_to_record(probe_a)
    deltas_reload = reloaded.apply_to_record(probe_b)
    assert np.isclose(probe_a.functional.estimated_mic_um, probe_b.functional.estimated_mic_um, atol=1e-6)
    assert np.isclose(probe_a.functional.hc50_um, probe_b.functional.hc50_um, atol=1e-6)
    assert deltas_orig == deltas_reload

    # Explicit Level 2 (StandardScaler + Ridge) JSON reconstruction fidelity check
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from src.wetlab_calibration import EndpointCalibrationState

    X_lvl2 = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 4.0], [3.0, 5.0]], dtype=float)
    y_lvl2 = np.array([0.1, 0.2, 0.4, 0.6], dtype=float)
    sc_fit = StandardScaler().fit(X_lvl2)
    reg_fit = Ridge(alpha=2.0, random_state=42).fit(sc_fit.transform(X_lvl2), y_lvl2)
    st_orig = EndpointCalibrationState(
        endpoint="amp_mic",
        n_samples=6,
        channel_names=["macrel_amp"],
        channel_weights=[1.0],
        bias_log10=0.12,
        level1_active=True,
        level2_active=True,
        ridge_alpha=2.0,
        delta_scaler=sc_fit,
        delta_ridge=reg_fit,
    )
    st_restored = EndpointCalibrationState.from_serialized_dict(st_orig.to_serialized_dict())
    assert st_restored.delta_scaler is not None and st_restored.delta_ridge is not None
    pred_orig = reg_fit.predict(sc_fit.transform(X_lvl2))
    pred_restored = st_restored.delta_ridge.predict(st_restored.delta_scaler.transform(X_lvl2))
    assert np.allclose(pred_orig, pred_restored, atol=1e-12)

    # Tampering JSON breaks SHA-256 verification
    raw_payload["seed_sequence"] = "TAMPERED"
    cal_json.write_text(json.dumps(raw_payload), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        FamilyCalibrator.load(cal_json, require_manifest=True)


@pytest.mark.unit
def test_conformal_suite_tampered_artifact_raises_integrity_error(tmp_path: Path) -> None:
    suite = ConformalPLMPredictorSuite()
    suite.metadata = {"n_total": 42, "n_clusters": 5}
    suite.is_fitted = True
    model_path = suite.save(tmp_path / "suite.joblib")
    assert manifest_path_for(model_path).exists()

    loaded = ConformalPLMPredictorSuite.load(model_path, require_manifest=True)
    assert loaded is not None and loaded.is_fitted is True

    # Tamper binary -> ConformalPLMPredictorSuite.load MUST raise ArtifactIntegrityError (not return None)
    model_path.write_bytes(b"tampered-bytes")
    with pytest.raises(ArtifactIntegrityError):
        ConformalPLMPredictorSuite.load(model_path, require_manifest=True)
