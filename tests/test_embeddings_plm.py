"""
Pruebas del motor de embeddings PLM (ESM-2), conservación zero-shot MLM,
fingerprints RDKit Morgan/ECFP4 y caché persistente en DuckDB (tests/test_embeddings_plm.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings_plm import (
    DEFAULT_ESM2_MODEL_ID,
    ESM2_EMBED_DIM,
    HAS_TORCH,
    HAS_TRANSFORMERS,
    PLMEmbeddingEngine,
    compute_rdkit_morgan_fingerprint,
    detect_safe_torch_device,
    extract_hybrid_feature_matrix,
)
from src.ingest_panel0 import build_peptide_smiles, load_monomer_dictionary


def test_rdkit_morgan_fingerprint_distinguishes_nnaas_and_caps():
    m = load_monomer_dictionary()
    smi_native = build_peptide_smiles("GFLKKIK", monomer_dict=m)
    smi_orn = build_peptide_smiles("GFLKKIK", non_natural_positions={5: "Orn"}, monomer_dict=m)
    smi_capped = build_peptide_smiles("GFLKKIK", n_term_mod="Ac", c_term_mod="NH2", monomer_dict=m)

    fp_nat = compute_rdkit_morgan_fingerprint(smi_native, n_bits=128)
    fp_orn = compute_rdkit_morgan_fingerprint(smi_orn, n_bits=128)
    fp_cap = compute_rdkit_morgan_fingerprint(smi_capped, n_bits=128)

    assert fp_nat.shape == (128,)
    assert fp_nat.sum() > 10.0
    assert not np.array_equal(fp_nat, fp_orn)
    assert not np.array_equal(fp_nat, fp_cap)


def test_safe_device_detection_and_real_esm2_embeddings_with_duckdb_cache(tmp_path):
    assert HAS_TORCH is True
    assert HAS_TRANSFORMERS is True
    dev = detect_safe_torch_device(prefer_cuda=True)
    assert dev in ("cuda", "cpu")

    cache_file = tmp_path / "test_esm2_cache.duckdb"
    eng = PLMEmbeddingEngine(model_id=DEFAULT_ESM2_MODEL_ID, cache_path=cache_file)

    seqs = ["GFLKAIKHVGKAVGKAALKAVKK", "GFLKHWKHLGKGLGKALKAFKK"]
    mat1, backend1 = eng.embed_sequences(seqs)
    assert mat1.shape == (2, ESM2_EMBED_DIM)
    assert backend1.startswith("ESM-2")
    assert "Fallback" not in backend1
    # Embeddings deben estar normalizados L2 (~1.0)
    norms = np.linalg.norm(mat1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    # Caché en disco debe existir y devolver vectores idénticos en una segunda instancia (0 inferencia)
    assert cache_file.exists()

    eng2 = PLMEmbeddingEngine(model_id=DEFAULT_ESM2_MODEL_ID, cache_path=cache_file, allow_download=False)
    mat2, _ = eng2.embed_sequences(seqs)
    assert np.allclose(mat1, mat2, atol=1e-5)
    # eng2 no necesitó cargar el modelo en memoria gracias al caché DuckDB
    assert eng2.is_loaded is False


def test_real_esm2_zero_shot_masked_llr_conservation(tmp_path):
    cache_file = tmp_path / "test_esm2_zs.duckdb"
    eng = PLMEmbeddingEngine(model_id=DEFAULT_ESM2_MODEL_ID, cache_path=cache_file)

    seq = "GFLKAIKHVGKAVGKAALKAVKK"
    prof = eng.compute_zero_shot_conservation(seq, top_k_suggestions=3)
    assert "ESM2_ZeroShot" in prof["source"]
    assert len(prof["positions"]) == len(seq)
    assert prof["pseudo_ll"] < 0.0
    for p in prof["positions"]:
        assert 0.0 <= p["conservation_score"] <= 1.0
        assert p["entropy_bits"] >= 0.0
        assert 1 <= len(p["top_substitutions"]) <= 3


def test_hybrid_feature_matrix_shape_and_graceful_fallback(tmp_path):
    # Probar fallback limpio si el modelo no existe localmente con allow_download=False
    eng_offline = PLMEmbeddingEngine(
        model_id="nonexistent/fake-esm-model-for-fallback-test",
        cache_path=tmp_path / "fb.duckdb",
        allow_download=False,
    )
    seqs = ["GFLKAIKHVGKAVGKAALKAVKK", "KLAKLAKKLAKLAK"]
    m = load_monomer_dictionary()
    smis = [build_peptide_smiles(s, monomer_dict=m) for s in seqs]
    phys = np.ones((2, 12), dtype=np.float32)

    res = extract_hybrid_feature_matrix(seqs, smiles_list=smis, physchem_matrix=phys, engine=eng_offline)
    assert "Fallback" in res["embedding_backend"]
    assert res["hybrid"].shape == (2, ESM2_EMBED_DIM + 128 + 12)
