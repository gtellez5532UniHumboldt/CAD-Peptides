"""
Pruebas de invariantes del Panel 4 (tests/test_mutator_invariants.py):
- Motor A: muestreo estratificado k=1..max_mut, preservación de NNAAs, modos 2-5 (D-scan).
- Motor B: pymoo NSGA-II discreto real, determinismo, restricciones duras (Deb feasibility-first),
  bloqueo total seguro y respaldo nativo con use_pymoo=False.
"""

from __future__ import annotations

import pytest

from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import (
    get_reference_control_records,
    load_monomer_dictionary,
    parse_modified_sequence_string,
)
from src.models import PeptideRecord
from src.mutator_panel4 import (
    run_infill_mutator_nsga2,
    run_physicochemical_intention_mutator,
)


@pytest.fixture(scope="module")
def monomer_dict():
    return load_monomer_dictionary()


@pytest.fixture(scope="module")
def c1_record(monomer_dict):
    return {r.name: r for r in get_reference_control_records(monomer_dict)}["C1"]


def test_motor_a_stratified_reaches_k3_and_k4_and_preserves_nnaas(monomer_dict):
    raw_mod = "Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2"
    can_seq, ci = parse_modified_sequence_string(raw_mod, monomer_dict=monomer_dict)
    seed = PeptideRecord(id="mod_s", name="ModSeed", raw_sequence=raw_mod, canonical_sequence=can_seq, chem_info=ci)
    enrich_peptide_record(seed, monomer_dict=monomer_dict)

    cands = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=4,
        locked_positions=[1, 2, 3, 4, 5],
        max_candidates=60,
        monomer_dict=monomer_dict,
    )
    ks = {c.hamming_distance for c in cands}
    assert any(k >= 3 for k in ks), f"Motor A no exploró k>=3; ks={ks}"
    for c in cands:
        assert c.record.chem_info.n_term_mod == "Ac"
        assert c.record.chem_info.c_term_mod == "NH2"
        assert c.record.chem_info.non_natural_positions.get(5) == "Orn"


def test_motor_a_modes_2_3_4_and_mode5_diastereomeric_d_scan(c1_record, monomer_dict):
    for mode in ("maximize_amphipathicity_muh", "modulate_apolar_hydrophobicity", "extend_half_life_cavaco"):
        cands = run_physicochemical_intention_mutator(
            seed_record=c1_record,
            intention_mode=mode,
            max_mutations=3,
            locked_positions=[1, 2, 3, 4],
            max_candidates=8,
            monomer_dict=monomer_dict,
        )
        assert len(cands) >= 1
        assert all(1 <= c.hamming_distance <= 3 for c in cands)
        assert all(c.record.canonical_sequence[:4] == "GFLK" for c in cands)

    # Modo 5: Escaneo Diastereomérico en cara apolar
    d_cands = run_physicochemical_intention_mutator(
        seed_record=c1_record,
        intention_mode="diastereomeric_d_scan_apolar",
        max_mutations=2,
        locked_positions=[1, 2, 3, 4],
        max_candidates=8,
        monomer_dict=monomer_dict,
    )
    assert len(d_cands) >= 3
    top = d_cands[0]
    assert top.delta_hc50_um > 0.0
    assert top.delta_half_life_min > 0.0
    assert top.record.developability.proteolysis_protection_pct > 0.0
    assert any(str(v).startswith("d") for v in top.record.chem_info.non_natural_positions.values())


def test_motor_b_discrete_pymoo_determinism_hard_constraints_and_fallback(c1_record, monomer_dict):
    # 1. Determinismo estricto con pymoo discreto
    res1 = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.72,
        max_mutations=4,
        locked_positions=[1, 2, 3, 4],
        pop_size=16,
        n_generations=5,
        random_seed=123,
        monomer_dict=monomer_dict,
        use_pymoo=True,
    )
    res2 = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.72,
        max_mutations=4,
        locked_positions=[1, 2, 3, 4],
        pop_size=16,
        n_generations=5,
        random_seed=123,
        monomer_dict=monomer_dict,
        use_pymoo=True,
    )
    assert "pymoo NSGA-II Discreto" in res1["backend_used"]
    assert [c.record.canonical_sequence for c in res1["pareto_candidates"]] == [
        c.record.canonical_sequence for c in res2["pareto_candidates"]
    ]

    # Restricciones duras: si existen candidatos factibles, todos los Rank 1 deben ser factibles
    feasible = [
        c
        for c in res1["all_candidates"]
        if c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass
    ]
    rank1 = [c for c in res1["all_candidates"] if c.pareto_rank == 1]
    if feasible:
        assert all(
            c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass
            for c in rank1
        )

    # 2. Bloqueo total seguro
    all_locked = list(range(1, len(c1_record.canonical_sequence) + 1))
    res_blk = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.72,
        locked_positions=all_locked,
        monomer_dict=monomer_dict,
    )
    assert res_blk["pareto_candidates"] == []

    # 3. Respaldo nativo (use_pymoo=False)
    res_nat = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.72,
        max_mutations=3,
        locked_positions=[1, 2, 3, 4],
        pop_size=12,
        n_generations=4,
        random_seed=42,
        monomer_dict=monomer_dict,
        use_pymoo=False,
    )
    assert "Integrado" in res_nat["backend_used"]
    assert len(res_nat["pareto_candidates"]) >= 1
