"""
Scientific Verification & Documentation Conformance Suite for Panel 0
(ref/00_panel0_ingesta_quimica.md <-> src/ingest_panel0.py & data/monomers/custom_monomers.json).

Scope:
- 5 terminal caps (Ac, For, Myr, NH2, OMe) & 15 custom monomers catalog integrity + MOD_INLINE parsing.
- FASTA, MOD_INLINE, BILN, HELM, SMILES ingestion & canonical alpha-backbone mapping.
- RDKit atomic descriptors (ExactMolWt, Crippen LogP/MR, TPSA, Fsp3) vs additive fallback.
- Notation-independent chemical deduplication (record_chemical_key).
- Sliding-window membrane truncation (transmembrane_pore 20-23 vs carpet_surface 12-18).
- Helix propensity (pyagadir / Chou-Fasman heuristic) & seed diversification (<= 5 mutations, no default locks).
- Boundary conditions: unknown [XYZ], cyclic/disulfide notations, stereochemical audit notes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

import src.ingest_panel0 as p0
from src.descriptors_mod1 import (
    AA_RESIDUE_MASS,
    WATER_MASS,
    enrich_peptide_record,
    estimate_helix_propensity,
)
from src.ingest_panel0 import (
    DEFAULT_MONOMER_PATH,
    HAS_RDKIT,
    build_peptide_smiles,
    compute_atomic_descriptors,
    deduplicate_records_by_chemistry,
    generate_seed_library,
    load_monomer_dictionary,
    parse_batch_input,
    parse_modified_sequence_string,
    record_chemical_key,
    sliding_window_truncation,
    verify_system_controls,
)
from src.models import ChemicalModInfo, PeptideRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_DOC_00 = PROJECT_ROOT / "ref" / "00_panel0_ingesta_quimica.md"

EXPECTED_N_CAPS: Dict[str, Dict[str, object]] = {
    "Ac": {"delta_mw": 42.0367, "delta_charge_ph7_4": -1.0, "biln": "ac"},
    "For": {"delta_mw": 28.0101, "delta_charge_ph7_4": -1.0, "biln": "for"},
    "Myr": {"delta_mw": 210.3558, "delta_charge_ph7_4": -1.0, "biln": "myr"},
}

EXPECTED_C_CAPS: Dict[str, Dict[str, object]] = {
    "NH2": {"delta_mw": -0.9848, "delta_charge_ph7_4": 1.0, "biln": "nh2"},
    "OMe": {"delta_mw": 14.0266, "delta_charge_ph7_4": 1.0, "biln": "ome"},
}

EXPECTED_NNAAS: Dict[str, Dict[str, object]] = {
    "Orn": {"can": "K", "dmw": -14.0266, "q": 1.0, "pka": 10.76, "h": -1.40, "d": False},
    "Dab": {"can": "K", "dmw": -28.0532, "q": 1.0, "pka": 10.40, "h": -1.35, "d": False},
    "Dap": {"can": "K", "dmw": -42.0798, "q": 1.0, "pka": 9.60, "h": -1.30, "d": False},
    "Aib": {"can": "A", "dmw": 14.0266, "q": 0.0, "pka": None, "h": 0.72, "d": False},
    "Nle": {"can": "L", "dmw": 0.0, "q": 0.0, "pka": None, "h": 1.08, "d": False},
    "Nva": {"can": "V", "dmw": 0.0, "q": 0.0, "pka": None, "h": 0.95, "d": False},
    "Cha": {"can": "F", "dmw": 6.0476, "q": 0.0, "pka": None, "h": 1.35, "d": False},
    "Cit": {"can": "Q", "dmw": 29.0410, "q": 0.0, "pka": None, "h": -0.85, "d": False},
    "Hyp": {"can": "P", "dmw": 15.9990, "q": 0.0, "pka": None, "h": -0.35, "d": False},
    "dK": {"can": "K", "dmw": 0.0, "q": 1.0, "pka": 10.53, "h": -1.50, "d": True},
    "dR": {"can": "R", "dmw": 0.0, "q": 1.0, "pka": 12.48, "h": -2.53, "d": True},
    "dL": {"can": "L", "dmw": 0.0, "q": 0.0, "pka": None, "h": 1.06, "d": True},
    "dF": {"can": "F", "dmw": 0.0, "q": 0.0, "pka": None, "h": 1.19, "d": True},
    "dA": {"can": "A", "dmw": 0.0, "q": 0.0, "pka": None, "h": 0.62, "d": True},
    "dW": {"can": "W", "dmw": 0.0, "q": 0.0, "pka": None, "h": 0.81, "d": True},
}


@pytest.fixture(scope="module")
def monomer_dict() -> Dict[str, dict]:
    return load_monomer_dictionary()


def _cip_at_alpha(smiles: str) -> List[str]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return [a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")]


def test_ref_00_document_and_catalog_counts_match(monomer_dict: Dict[str, dict]) -> None:
    assert REF_DOC_00.exists()
    assert DEFAULT_MONOMER_PATH.exists()

    term = monomer_dict["terminal_modifications"]
    assert set(term["n_term"].keys()) == set(EXPECTED_N_CAPS.keys())
    assert set(term["c_term"].keys()) == set(EXPECTED_C_CAPS.keys())

    nnaa = monomer_dict["non_natural_monomers"]
    assert len(nnaa) == 15
    assert set(nnaa.keys()) == set(EXPECTED_NNAAS.keys())

    for cap, exp in EXPECTED_N_CAPS.items():
        entry = term["n_term"][cap]
        assert entry["delta_mw"] == pytest.approx(exp["delta_mw"], abs=1e-4)
        assert entry["delta_charge_ph7_4"] == pytest.approx(exp["delta_charge_ph7_4"], abs=1e-4)
        assert entry["biln_token"] == exp["biln"]

    for cap, exp in EXPECTED_C_CAPS.items():
        entry = term["c_term"][cap]
        assert entry["delta_mw"] == pytest.approx(exp["delta_mw"], abs=1e-4)
        assert entry["delta_charge_ph7_4"] == pytest.approx(exp["delta_charge_ph7_4"], abs=1e-4)
        assert entry["biln_token"] == exp["biln"]

    for monomer_code, exp in EXPECTED_NNAAS.items():
        entry = nnaa[monomer_code]
        assert entry["canonical_aa"] == exp["can"]
        assert entry["delta_mw_vs_canonical"] == pytest.approx(exp["dmw"], abs=1e-4)
        assert entry["charge_ph7_4"] == pytest.approx(exp["q"], abs=1e-4)
        assert entry["pka_sidechain"] == exp["pka"]
        assert entry["eisenberg_hydrophobicity"] == pytest.approx(exp["h"], abs=1e-4)
        assert bool(entry.get("is_d_enantiomer", False)) is bool(exp["d"])


def test_all_5_caps_and_15_monomers_parse_mod_inline_and_build_valid_rdkit_smiles(
    monomer_dict: Dict[str, dict],
) -> None:
    assert HAS_RDKIT is True

    for n_cap in EXPECTED_N_CAPS:
        seq, info = parse_modified_sequence_string(
            f"{n_cap}-GFLK", input_format="MOD_INLINE", monomer_dict=monomer_dict
        )
        assert seq == "GFLK"
        assert info.n_term_mod == n_cap
        assert info.c_term_mod is None
        assert info.rdkit_available is True
        assert Chem.MolFromSmiles(info.smiles) is not None

    for c_cap in EXPECTED_C_CAPS:
        seq, info = parse_modified_sequence_string(
            f"GFLK-{c_cap}", input_format="MOD_INLINE", monomer_dict=monomer_dict
        )
        assert seq == "GFLK"
        assert info.n_term_mod is None
        assert info.c_term_mod == c_cap
        assert info.rdkit_available is True
        assert Chem.MolFromSmiles(info.smiles) is not None

    for monomer_code, exp in EXPECTED_NNAAS.items():
        raw = f"Ac-G[{monomer_code}]K-NH2"
        seq, info = parse_modified_sequence_string(raw, input_format="MOD_INLINE", monomer_dict=monomer_dict)
        assert seq == f"G{exp['can']}K"
        assert info.n_term_mod == "Ac"
        assert info.c_term_mod == "NH2"
        assert info.non_natural_positions == {2: monomer_code}
        assert info.rdkit_available is True
        mol = Chem.MolFromSmiles(info.smiles)
        assert mol is not None

        # Single-residue peptide SMILES stereochemistry audit
        single_smi = build_peptide_smiles(
            str(exp["can"]), non_natural_positions={1: monomer_code}, monomer_dict=monomer_dict
        )
        cips = _cip_at_alpha(single_smi)
        if exp["d"]:
            assert cips == ["R"], f"Expected (R) alpha-center for D-enantiomer {monomer_code}"
        elif monomer_code == "Aib":
            assert cips == []
        elif monomer_code == "Hyp":
            # Documented stereochemical note: current SMILES encodes (2S, 4S) cis-4-Hyp rather than (2S, 4R) trans-4-Hyp
            assert cips == ["S", "S"]
        else:
            assert cips == ["S"]


def test_catalog_smiles_stereochemical_audit_discrepancies(monomer_dict: Dict[str, dict]) -> None:
    """
    Documents verified stereochemical discrepancies in data/monomers/custom_monomers.json and src/ingest_panel0.py:
    1. custom_monomers.json['non_natural_monomers']['dA']['smiles'] ('C[C@H](N)C(=O)O') has CIP (S) = L-Ala,
       whereas build_peptide_smiles(..., {1: 'dA'}) correctly builds 'N[C@H](C)C(=O)O' with CIP (R) = D-Ala.
    2. CANONICAL_AA_RESIDUE_SMILES['I'] ('N[C@@H]([C@H](C)CC)C(=O)') encodes (2S, 3R) L-allo-Isoleucine
       rather than proteinogenic (2S, 3S) L-Isoleucine.
    """
    da_catalog_smiles = monomer_dict["non_natural_monomers"]["dA"]["smiles"]
    assert _cip_at_alpha(da_catalog_smiles) == ["S"]  # Discrepancy: L-Ala in JSON catalog string
    da_assembled_smiles = build_peptide_smiles("A", non_natural_positions={1: "dA"}, monomer_dict=monomer_dict)
    assert _cip_at_alpha(da_assembled_smiles) == ["R"]  # Assembled peptide SMILES is D-Ala

    ile_smiles = build_peptide_smiles("I", monomer_dict=monomer_dict)
    assert _cip_at_alpha(ile_smiles) == ["S", "R"]  # L-allo-Ile stereochemistry in CANONICAL_AA_RESIDUE_SMILES


def test_load_monomer_dictionary_custom_and_missing_with_tmp_path(tmp_path: Path) -> None:
    missing = load_monomer_dictionary(custom_path=tmp_path / "does_not_exist.json")
    assert missing == {"terminal_modifications": {"n_term": {}, "c_term": {}}, "non_natural_monomers": {}}

    custom_file = tmp_path / "custom.json"
    custom_payload = {
        "terminal_modifications": {"n_term": {}, "c_term": {}},
        "non_natural_monomers": {
            "Bpa": {"canonical_aa": "F", "delta_mw_vs_canonical": 104.1, "charge_ph7_4": 0.0, "pka_sidechain": None}
        },
    }
    custom_file.write_text(json.dumps(custom_payload), encoding="utf-8")
    loaded = load_monomer_dictionary(custom_path=custom_file)
    seq, info = parse_modified_sequence_string("G[Bpa]K", monomer_dict=loaded)
    assert seq == "GFK"
    assert info.non_natural_positions == {2: "Bpa"}


def test_multimodal_ingestion_fasta_mod_inline_biln_helm_and_smiles(monomer_dict: Dict[str, dict]) -> None:
    # FASTA
    can_f, info_f = parse_modified_sequence_string("GFLKIK", input_format="AUTO", monomer_dict=monomer_dict)
    assert info_f.input_format == "FASTA"
    assert can_f == "GFLKIK"
    assert info_f.modification_signature == "CANONICAL"

    # MOD_INLINE, BILN, HELM equivalence
    can_m, info_m = parse_modified_sequence_string("Ac-GFLK[Orn]IK-NH2", input_format="AUTO", monomer_dict=monomer_dict)
    can_b, info_b = parse_modified_sequence_string(
        "ac-G-F-L-K-Orn-I-K-nh2", input_format="AUTO", monomer_dict=monomer_dict
    )
    can_h, info_h = parse_modified_sequence_string(
        "PEPTIDE1{[Ac].G.F.L.K.[Orn].I.K.[NH2]}$$$$", input_format="AUTO", monomer_dict=monomer_dict
    )
    assert info_m.input_format == "MOD_INLINE"
    assert info_b.input_format == "BILN"
    assert info_h.input_format == "HELM"
    assert can_m == can_b == can_h == "GFLKKIK"
    assert info_m.modification_signature == info_b.modification_signature == info_h.modification_signature
    assert info_m.smiles == info_b.smiles == info_h.smiles
    assert info_m.exact_mw_atomic == pytest.approx(info_b.exact_mw_atomic, abs=1e-6)
    assert info_m.exact_mw_atomic == pytest.approx(info_h.exact_mw_atomic, abs=1e-6)

    # Catalog-external D-enantiomer dX (e.g., [dI] preserves sidechain chirality while inverting alpha)
    can_di, info_di = parse_modified_sequence_string("G[dI]K", monomer_dict=monomer_dict)
    assert can_di == "GIK"
    assert info_di.non_natural_positions == {2: "dI"}
    di_single = build_peptide_smiles("I", non_natural_positions={1: "dI"}, monomer_dict=monomer_dict)
    assert _cip_at_alpha(di_single) == ["R", "R"]  # alpha inverted S->R, beta R preserved

    # Direct SMILES
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    can_s, info_s = parse_modified_sequence_string(aspirin, input_format="AUTO", monomer_dict=monomer_dict)
    assert can_s == ""
    assert info_s.input_format == "SMILES"
    assert info_s.is_smiles_only is True
    expected_sig = f"SMILES:{hashlib.sha256(aspirin.encode('utf-8')).hexdigest()[:12]}"
    assert info_s.modification_signature == expected_sig
    assert info_s.exact_mw_atomic == pytest.approx(Descriptors.ExactMolWt(Chem.MolFromSmiles(aspirin)), abs=1e-6)


def test_parse_batch_input_conventions(monomer_dict: Dict[str, dict]) -> None:
    fasta_batch = "# comment line\n>AlphaPep extra desc\nGFLK\nAIK\n>BetaPep\nAc-GFLK-NH2\n"
    recs_f = parse_batch_input(fasta_batch, monomer_dict=monomer_dict)
    assert [r.name for r in recs_f] == ["AlphaPep", "BetaPep"]
    assert recs_f[0].canonical_sequence == "GFLKAIK"
    assert recs_f[1].chem_info.n_term_mod == "Ac"

    list_batch = "NamedColon: GFLK\nTabName\tGFLKAI\nCsvName,GFLKAIK\nGFLKAIKH\n"
    recs_l = parse_batch_input(list_batch, monomer_dict=monomer_dict)
    assert [r.name for r in recs_l] == ["NamedColon", "TabName", "CsvName", "Pep_4"]
    assert all(r.locked_positions == [] for r in recs_l)


def test_rdkit_atomic_descriptors_vs_additive_fallback(
    monomer_dict: Dict[str, dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = "Ac-GFLK[Orn][Cha][Hyp][Cit]K-NH2"
    can_seq, info_rd = parse_modified_sequence_string(raw, monomer_dict=monomer_dict)
    mol = Chem.MolFromSmiles(info_rd.smiles)
    assert mol is not None

    assert info_rd.rdkit_available is True
    assert info_rd.exact_mw_atomic == pytest.approx(Descriptors.ExactMolWt(mol), abs=1e-6)
    exp_logp, exp_mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
    assert info_rd.crippen_logp == pytest.approx(exp_logp, abs=1e-6)
    assert info_rd.crippen_mr == pytest.approx(exp_mr, abs=1e-6)
    assert info_rd.tpsa == pytest.approx(rdMolDescriptors.CalcTPSA(mol), abs=1e-6)
    assert info_rd.fraction_csp3 == pytest.approx(rdMolDescriptors.CalcFractionCSP3(mol), abs=1e-6)

    # Simulate RDKit unavailable for additive fallback verification
    monkeypatch.setattr(p0, "HAS_RDKIT", False)
    info_fb = ChemicalModInfo(
        raw_input=raw,
        input_format="MOD_INLINE",
        n_term_mod="Ac",
        c_term_mod="NH2",
        non_natural_positions=dict(info_rd.non_natural_positions),
        smiles=info_rd.smiles,
    )
    compute_atomic_descriptors(info_fb, can_seq, monomer_dict=monomer_dict)
    assert info_fb.rdkit_available is False

    term = monomer_dict["terminal_modifications"]
    nnaa = monomer_dict["non_natural_monomers"]
    expected_mw = (
        sum(AA_RESIDUE_MASS[aa] for aa in can_seq)
        + WATER_MASS
        + term["n_term"]["Ac"]["delta_mw"]
        + term["c_term"]["NH2"]["delta_mw"]
        + sum(nnaa[m]["delta_mw_vs_canonical"] for m in ("Orn", "Cha", "Hyp", "Cit"))
    )
    # Note: RDKit computes monoisotopic ExactMolWt, while fallback computes average chemical MW via AA_RESIDUE_MASS
    assert info_fb.exact_mw_atomic == pytest.approx(expected_mw, abs=1e-4)
    assert info_fb.tpsa > 0.0
    assert 0.0 <= info_fb.fraction_csp3 <= 1.0


def test_chemical_identity_deduplication(monomer_dict: Dict[str, dict]) -> None:
    recs_mod = parse_batch_input("P_mod: Ac-GFLK[Orn]IK-NH2", monomer_dict=monomer_dict)
    recs_biln = parse_batch_input("P_biln: ac-G-F-L-K-Orn-I-K-nh2", monomer_dict=monomer_dict)
    recs_dk = parse_batch_input("P_dk: GFLK[dK]IK", monomer_dict=monomer_dict)
    recs_can = parse_batch_input("P_can: GFLKKIK", monomer_dict=monomer_dict)
    recs_cap = parse_batch_input("P_cap: Ac-GFLKKIK-NH2", monomer_dict=monomer_dict)

    assert record_chemical_key(recs_mod[0]) == record_chemical_key(recs_biln[0])
    assert record_chemical_key(recs_dk[0]) != record_chemical_key(recs_can[0])
    assert record_chemical_key(recs_cap[0]) != record_chemical_key(recs_can[0])

    unique, skipped = deduplicate_records_by_chemistry(
        recs_mod, [recs_biln[0], recs_dk[0], recs_can[0], recs_cap[0]]
    )
    assert skipped == 1
    assert len(unique) == 3


def test_sliding_window_truncation_modes_remapping_and_cap_helix_discrepancy(
    monomer_dict: Dict[str, dict],
) -> None:
    raw = "Ac-GFLK[Orn]IKHVGKAVGKAALKAV[dL]KGGAA-NH2"
    recs = parse_batch_input(f"Base27: {raw}", monomer_dict=monomer_dict)
    parent = recs[0]
    assert len(parent.canonical_sequence) == 27

    pore = sliding_window_truncation(
        parent, mechanism_mode="transmembrane_pore", anchor_motifs=["GFL"], monomer_dict=monomer_dict
    )
    assert pore
    assert all(20 <= c.length <= 23 for c in pore)
    assert pore == sorted(pore, key=lambda c: c.membrane_matching_score, reverse=True)

    carpet = sliding_window_truncation(parent, mechanism_mode="carpet_surface", monomer_dict=monomer_dict)
    assert carpet
    assert all(12 <= c.length <= 18 for c in carpet)

    # Terminal caps preserved iff window includes start_0==0 or end_0==total_len; internal NNAAs remapped
    internal_only = [c for c in carpet if c.start_pos > 1 and c.end_pos < 27]
    assert internal_only
    for c in internal_only:
        assert not c.raw_subsequence.startswith("Ac-")
        assert not c.raw_subsequence.endswith("-NH2")

    n_term_wins = [c for c in pore if c.start_pos == 1]
    assert n_term_wins and n_term_wins[0].raw_subsequence.startswith("Ac-")
    assert "[Orn]" in n_term_wins[0].raw_subsequence

    # Edge case: sequence shorter than min_l returns []
    short_rec = parse_batch_input("Short: GFLKAIKHVG", monomer_dict=monomer_dict)[0]
    assert sliding_window_truncation(short_rec, mechanism_mode="transmembrane_pore", monomer_dict=monomer_dict) == []
    assert sliding_window_truncation(short_rec, mechanism_mode="carpet_surface", monomer_dict=monomer_dict) == []

    # Documented discrepancy: sliding_window_truncation omits chem_info when calling compute_helical_vector(),
    # so Ac- / -NH2 capping bonuses (+4.5 / +5.5) are absent from TruncationCandidate.helix_propensity_pct.
    c1_cap = parse_batch_input("C1Cap: Ac-GFLKAIKHVGKAVGKAALKAVKK-NH2", monomer_dict=monomer_dict)[0]
    c1_trunc = sliding_window_truncation(c1_cap, mechanism_mode="transmembrane_pore", monomer_dict=monomer_dict)
    full_win = [c for c in c1_trunc if c.length == 23][0]
    assert full_win.raw_subsequence == "Ac-GFLKAIKHVGKAVGKAALKAVKK-NH2"
    assert c1_cap.helical.helix_propensity_pct - full_win.helix_propensity_pct == pytest.approx(10.0, abs=0.15)


def test_helix_propensity_heuristic_and_seed_diversification(monomer_dict: Dict[str, dict]) -> None:
    # Heuristic Chou-Fasman + caps + Aib + internal Pro + D-aa vs all-D
    h_bare = estimate_helix_propensity("GFLKAIKHVGKAVGKAALKAVKK")
    h_capped = estimate_helix_propensity("GFLKAIKHVGKAVGKAALKAVKK", n_term_mod="Ac", c_term_mod="NH2")
    assert h_capped - h_bare == pytest.approx(10.0, abs=1e-6)

    h_aib = estimate_helix_propensity("GFLKAIKHVGKAVGKAALKAVKK", non_natural_positions={5: "Aib"})
    assert h_aib > h_bare

    h_pro = estimate_helix_propensity("GFLKVPKHVGKAVGKAALKAVKK")
    h_nopro = estimate_helix_propensity("GFLKVAKHVGKAVGKAALKAVKK")
    assert h_pro < h_nopro

    all_d = {i + 1: f"d{aa}" for i, aa in enumerate("KLAKLAKKLAKLAK")}
    h_all_l = estimate_helix_propensity("KLAKLAKKLAKLAK")
    h_all_d = estimate_helix_propensity("KLAKLAKKLAKLAK", non_natural_positions=all_d)
    h_diast = estimate_helix_propensity("KLAKLAKKLAKLAK", non_natural_positions={3: "dA", 7: "dK"})
    assert h_all_d == pytest.approx(h_all_l, abs=1e-6)
    assert h_diast < h_all_l

    # Seed diversification: strict <= 5 clamp, locked_positions=[] default, deterministic
    base = parse_batch_input("SeedBase: Ac-GFLK[Orn]IKHVGKAV-NH2", monomer_dict=monomer_dict)[0]
    assert base.locked_positions == []

    variants = generate_seed_library(
        base,
        max_mutations=10,  # Should clamp strictly to 5
        n_variants=8,
        locked_positions=[1, 5],
        random_seed=123,
        monomer_dict=monomer_dict,
    )
    assert len(variants) == 8
    for var in variants:
        assert var.generation == base.generation + 1
        assert var.parent_id == base.id
        diffs = [
            i + 1
            for i, (a, b) in enumerate(zip(base.canonical_sequence, var.canonical_sequence, strict=True))
            if a != b
        ]
        assert 1 <= len(diffs) <= 5
        assert 1 not in diffs and 5 not in diffs
        assert var.chem_info.n_term_mod == "Ac"
        assert var.chem_info.c_term_mod == "NH2"
        assert var.chem_info.non_natural_positions.get(5) == "Orn"

    # Fully locked sequence returns empty list
    all_locked = list(range(1, len(base.canonical_sequence) + 1))
    assert generate_seed_library(base, locked_positions=all_locked, monomer_dict=monomer_dict) == []


def test_boundary_unknown_tokens_cyclic_disulfide_and_controls(monomer_dict: Dict[str, dict]) -> None:
    # Unknown [XYZ] silently ignored inside sequence; alone yields empty and batch error
    seq_unk, info_unk = parse_modified_sequence_string("G[XYZ]K", monomer_dict=monomer_dict)
    assert seq_unk == "GK"
    assert info_unk.non_natural_positions == {}

    errs: List[str] = []
    recs_bad = parse_batch_input("BadPep: [XYZ]", errors_out=errs, monomer_dict=monomer_dict)
    assert recs_bad == []
    assert len(errs) == 1

    # Cyclic / disulfide boundary behaviors documented in ref/00_ Section 6
    with pytest.raises(ValueError, match="SMILES"):
        parse_modified_sequence_string("cyclo(GFLK)", monomer_dict=monomer_dict)

    seq_ss, info_ss = parse_modified_sequence_string("Ac-C(S-S)GFLKC-NH2", monomer_dict=monomer_dict)
    assert seq_ss == ""
    assert info_ss.input_format == "BILN"

    seq_hc, info_hc = parse_modified_sequence_string(
        "PEPTIDE1{C.G.F.L.K.C}$PEPTIDE1,PEPTIDE1,1:R3-6:R3$$$", monomer_dict=monomer_dict
    )
    assert seq_hc == "CGFLKC"
    assert info_hc.modification_signature == "CANONICAL"  # Disulfide crosslink stripped

    seq_cs, info_cs = parse_modified_sequence_string(
        "O=C1NCC(=O)N[C@@H](CCCCN)C(=O)N1", monomer_dict=monomer_dict
    )
    assert seq_cs == ""
    assert info_cs.is_smiles_only is True
    rec_cs = PeptideRecord(id="cyc", name="Cyc", raw_sequence=info_cs.smiles, canonical_sequence="", chem_info=info_cs)
    enrich_peptide_record(rec_cs, monomer_dict=monomer_dict)
    assert rec_cs.descriptors.length == 0
    assert rec_cs.developability.developability_pass is False

    # Internal system controls C0..C4
    report = verify_system_controls(monomer_dict=monomer_dict)
    assert report["all_ok"] is True
    assert report["passed_count"] == 5
