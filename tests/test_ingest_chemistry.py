"""
Pruebas de integridad química, parseo SMILES/BILN/HELM, propagación de NNAAs/D-aa
y serialización compacta/atómica de sesiones (tests/test_ingest_chemistry.py).
"""

from __future__ import annotations

import json
import pytest

from src.descriptors_mod1 import compute_descriptors, enrich_peptide_record
from src.ingest_panel0 import (
    HAS_RDKIT,
    build_peptide_smiles,
    generate_seed_library,
    get_reference_control_records,
    load_monomer_dictionary,
    parse_batch_input,
    parse_modified_sequence_string,
    sliding_window_truncation,
)
from src.models import FilterConfig, PeptideRecord
from src.session_manager import (
    deserialize_session_state,
    load_session_from_file,
    save_session_to_file,
    serialize_session_state,
)


@pytest.fixture(scope="module")
def monomer_dict():
    return load_monomer_dictionary()


def test_smiles_never_fabricates_control_and_validates_rdkit(monomer_dict):
    aspirin_smiles = "CC(=O)Oc1ccccc1C(=O)O"
    can_seq, chem_info = parse_modified_sequence_string(
        aspirin_smiles, input_format="AUTO", monomer_dict=monomer_dict
    )
    assert can_seq == ""
    assert chem_info.input_format == "SMILES"
    assert chem_info.is_smiles_only is True
    assert HAS_RDKIT is True
    assert chem_info.rdkit_available is True
    assert chem_info.exact_mw_atomic == pytest.approx(180.042, abs=0.05)

    with pytest.raises(ValueError):
        parse_modified_sequence_string("NOT_A_VALID_SMILES(((=", input_format="SMILES", monomer_dict=monomer_dict)


def test_amidated_sequence_auto_detected_as_mod_inline_not_smiles(monomer_dict):
    raw = "Ac-GFLKAIKHVGKAVGKAALKAVKK-NH2"
    can_seq, chem_info = parse_modified_sequence_string(raw, input_format="AUTO", monomer_dict=monomer_dict)
    assert chem_info.input_format == "MOD_INLINE"
    assert chem_info.is_smiles_only is False
    assert chem_info.n_term_mod == "Ac"
    assert chem_info.c_term_mod == "NH2"
    assert can_seq == "GFLKAIKHVGKAVGKAALKAVKK"
    assert chem_info.rdkit_available is True


def test_biln_helm_and_real_nnaa_smiles_and_m1_propagation(monomer_dict):
    # BILN y HELM deben mapear al mismo esqueleto y modificaciones
    can_b, info_b = parse_modified_sequence_string("ac-G-F-L-K-Orn-I-K-nh2", input_format="AUTO", monomer_dict=monomer_dict)
    can_h, info_h = parse_modified_sequence_string("PEPTIDE1{[Ac].G.F.L.K.[Orn].I.K.[NH2]}$$$$", input_format="AUTO", monomer_dict=monomer_dict)
    assert can_b == can_h == "GFLKKIK"
    assert info_b.non_natural_positions == {5: "Orn"}
    assert info_h.non_natural_positions == {5: "Orn"}

    # RDKit debe construir SMILES distinto para [Orn] vs K (-CH2 = -14.0157 Da exacto)
    smi_orn = build_peptide_smiles("GFLKKIK", non_natural_positions={5: "Orn"}, monomer_dict=monomer_dict)
    smi_lys = build_peptide_smiles("GFLKKIK", non_natural_positions={}, monomer_dict=monomer_dict)
    assert smi_orn != smi_lys

    _, info_lys = parse_modified_sequence_string("Ac-GFLKKIK-NH2", monomer_dict=monomer_dict)
    assert (info_lys.exact_mw_atomic - info_b.exact_mw_atomic) == pytest.approx(14.0157, abs=0.05)

    # Propagación real en M1: [Cit] (neutro) reduce carga; [Cha] incrementa Eisenberg y GRAVY
    _, info_cit = parse_modified_sequence_string("GFLK[Cit]IK", monomer_dict=monomer_dict)
    d_cit = compute_descriptors("GFLKQIK", chem_info=info_cit, monomer_dict=monomer_dict)
    _, info_dap = parse_modified_sequence_string("GFLK[Dap]IK", monomer_dict=monomer_dict)
    d_dap = compute_descriptors("GFLKKIK", chem_info=info_dap, monomer_dict=monomer_dict)
    assert d_dap.net_charge_ph7_4 > d_cit.net_charge_ph7_4 + 0.8

    _, info_cha = parse_modified_sequence_string("G[Cha]LKAIK", monomer_dict=monomer_dict)
    d_cha = compute_descriptors("GFLKAIK", chem_info=info_cha, monomer_dict=monomer_dict)
    d_phe = compute_descriptors("GFLKAIK", monomer_dict=monomer_dict)
    assert d_cha.gravy > d_phe.gravy
    assert d_cha.hydrophobicity_eisenberg > d_phe.hydrophobicity_eisenberg


def test_truncation_and_seed_library_preserve_modifications(monomer_dict):
    raw_mod = "Ac-GFLK[Orn]IKHVGKAVGKAALKAV[dL]KGGAA-NH2"
    can_seq, chem_info = parse_modified_sequence_string(raw_mod, monomer_dict=monomer_dict)
    rec = PeptideRecord(
        id="mod_base",
        name="ModBase",
        raw_sequence=raw_mod,
        canonical_sequence=can_seq,
        chem_info=chem_info,
    )
    enrich_peptide_record(rec, monomer_dict=monomer_dict)

    truncs = sliding_window_truncation(rec, mechanism_mode="transmembrane_pore", monomer_dict=monomer_dict)
    assert len(truncs) > 0
    # Una ventana que empiece en pos 1 debe conservar Ac- y [Orn]
    n_term_wins = [c for c in truncs if c.start_pos == 1]
    assert n_term_wins
    assert n_term_wins[0].raw_subsequence.startswith("Ac-")
    assert "[Orn]" in n_term_wins[0].raw_subsequence

    # La biblioteca semilla conserva modificaciones en posiciones bloqueadas/no mutadas
    seeds = generate_seed_library(
        rec, max_mutations=2, n_variants=5, locked_positions=[5, 22], monomer_dict=monomer_dict
    )
    assert len(seeds) == 5
    for s in seeds:
        assert s.chem_info.n_term_mod == "Ac"
        assert s.chem_info.c_term_mod == "NH2"
        assert s.chem_info.non_natural_positions.get(5) == "Orn"
        assert s.chem_info.non_natural_positions.get(22) == "dL"


def test_parse_batch_input_handles_smiles_and_skips_invalid(monomer_dict):
    batch = (
        ">GoodPep\nAc-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2\n"
        ">Aspirin\nCC(=O)Oc1ccccc1C(=O)O\n"
    )
    recs = parse_batch_input(batch, monomer_dict=monomer_dict)
    assert len(recs) == 2
    assert recs[0].chem_info.non_natural_positions[5] == "Orn"
    assert recs[1].chem_info.is_smiles_only is True
    assert recs[1].descriptors.mw == pytest.approx(180.04, abs=0.1)


def test_session_manager_v2_compact_atomic_and_corrupt_handling(tmp_path, monomer_dict):
    pool = get_reference_control_records(monomer_dict)
    cfg = FilterConfig()
    payload = serialize_session_state("test_sess", pool, cfg)
    assert payload["schema_version"] == "2.0"
    # wheel_points deben omitirse al serializar para ahorrar >50% de espacio
    assert all(len(item["helical"]["wheel_points"]) == 0 for item in payload["peptide_pool"])

    saved = save_session_to_file("test_sess", payload, sessions_dir=tmp_path)
    assert saved.exists()
    restored = load_session_from_file(saved)
    assert len(restored["peptide_pool"]) == len(pool)
    # wheel_points deben recalcularse determinísticamente al recargar
    assert len(restored["peptide_pool"][0].helical.wheel_points) == len(pool[0].canonical_sequence)
    assert restored["peptide_pool"][0].developability.developability_score > 0.0

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_session_from_file(corrupt_path)
    with pytest.raises(ValueError):
        deserialize_session_state({"wrong_key": []})
