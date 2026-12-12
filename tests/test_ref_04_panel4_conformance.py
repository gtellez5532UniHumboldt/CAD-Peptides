"""Documentation-conformance & scientific-integrity audit suite for Panel 4 (`ref/04_panel4_mutagenesis_vanguard_moea.md`).

Audited modules:
- `src/mutator/alphabet.py`
- `src/mutator/intention_engine.py`
- `src/mutator/infill_context.py`
- `src/mutator/infill_nsga.py`
- `src/mutator/plots.py`

Verified discrepancies / audit notes against `ref/04_panel4_mutagenesis_vanguard_moea.md`:
1. `src/mutator/intention_engine.py:323-328`: For `increase_cationicity_polar` and
   `maximize_amphipathicity_muh`, if no non-locked positions satisfy `delta_phi_polar_deg <= polar_angle_limit_deg`,
   the code widens the selection to `delta_phi_polar_deg <= 105.0` — an undocumented fallback not
   mentioned in `ref/04` §2.3 (which states strict `<= theta_polar`).
2. `src/mutator/infill_nsga.py:399-401`: When fewer than 5 `pareto_rank == 1` candidates exist,
   `pareto_candidates` is padded from `all_candidates[:12]`, so `pareto_candidates` can include
   dominated (`pareto_rank > 1`) solutions despite UI/ref labeling as Rank-1 Pareto front.
3. `src/mutator/alphabet.py:513-518` & `src/mutator/infill_context.py:313`: Conformal LCB/UCB
   branches check `> 0.0` (e.g., `f.acp_ci_low > 0.0`, `f.conservative_desirability > 0.0`), so a
   valid conformal LCB equal to `0.0` falls back silently to the point estimate.
4. `src/mutator/infill_nsga.py:338-361`: Native fallback `_run_native_discrete_nsga` ignores
   `early_stop_patience` (always runs `n_generations`).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import List

import numpy as np
import plotly.graph_objects as go
import pytest

from src.descriptors_mod1 import enrich_peptide_record
from src.ingest_panel0 import (
    load_monomer_dictionary,
    parse_batch_input,
    parse_modified_sequence_string,
)
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.mutator.alphabet import (
    ALL_CANONICAL_AAS,
    CHEMICAL_ALPHABET_MODES,
    INTENTION_MODES,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
    _build_discrete_alphabet,
    _compute_potency_and_safety_scores,
)
from src.mutator.infill_context import _compute_g1_g2_constraints, _prepare_infill_search_space
from src.mutator.infill_nsga import run_infill_mutator_nsga2
from src.mutator.intention_engine import (
    build_cross_module_summary_df,
    compute_positional_conservation_guide,
    run_physicochemical_intention_mutator,
)
from src.mutator.plots import (
    candidates_to_dataframe,
    plot_infill_chemical_space_trajectory,
    plot_map_elites_grid,
    plot_mutation_alignment_matrix,
    plot_nsga_convergence_history,
    plot_pareto_front_tradeoff,
    reinject_mutants_into_pool,
)


@pytest.fixture(scope="module")
def monomer_dict() -> dict:
    return load_monomer_dictionary()


def _make_record(name: str, raw_seq: str, monomer_dict: dict, generation: int = 0) -> PeptideRecord:
    recs = parse_batch_input(f">{name}\n{raw_seq}", generation=generation)
    assert len(recs) == 1
    enrich_peptide_record(recs[0], monomer_dict=monomer_dict)
    return recs[0]


def test_default_locks_empty_and_hard_max_mutations_clamping(monomer_dict: dict) -> None:
    """Enforces `locked_positions == []` default, non-blocking guide, and `1 <= max_mut <= 5` hard clamp."""
    seed = _make_record("CZS_Seed", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)
    assert seed.locked_positions == []

    guide_df = compute_positional_conservation_guide(seed, polar_angle_limit_deg=70.0, use_esm2=False)
    assert len(guide_df) == len(seed.canonical_sequence)
    assert all(val == "🔓 Libre" for val in guide_df["Estado Bloqueo Manual"])

    # Motor A clamps max_mutations > 5 down to 5 and < 1 up to 1
    cands_high = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=12,
        max_candidates=25,
        monomer_dict=monomer_dict,
    )
    assert len(cands_high) >= 1
    assert all(1 <= c.hamming_distance <= 5 for c in cands_high)

    cands_low = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=0,
        max_candidates=10,
        monomer_dict=monomer_dict,
    )
    assert all(c.hamming_distance == 1 for c in cands_low)

    # Motor B context clamps max_mutations=99 -> 5
    ctx = _prepare_infill_search_space(
        seed_record=seed,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=9.0,
        target_y=0.78,
        tol_x=None,
        tol_y=None,
        max_mutations=99,
        locked_positions=None,
        monomer_dict=monomer_dict,
        filter_cfg=FilterConfig(),
        conformal_suite=None,
        ad_guarded=False,
        plm_engine=None,
        algorithm="nsga2",
        objective_mode="infill_3obj",
        use_esm2_llr=False,
        helical_crossover=True,
        chemical_alphabet_mode="canonical",
        max_non_canonical_edits=2,
        llr_matrix_override=None,
        entropy_override=None,
    )
    assert ctx is not None
    assert ctx.max_mut == 5
    assert len(ctx.editable_0based) == len(seed.canonical_sequence)

    # Boundary: short sequence (< 5 aa) and 100% locked sequence
    short_seed = _make_record("Short", "GFLK", monomer_dict)
    assert run_physicochemical_intention_mutator(short_seed, monomer_dict=monomer_dict) == []

    all_locked = list(range(1, len(seed.canonical_sequence) + 1))
    assert run_physicochemical_intention_mutator(seed, locked_positions=all_locked, monomer_dict=monomer_dict) == []
    res_blk = run_infill_mutator_nsga2(
        seed_record=seed,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=9.0,
        target_y=0.78,
        locked_positions=all_locked,
        monomer_dict=monomer_dict,
        use_esm2_llr=False,
    )
    assert res_blk["backend_used"] == "Blocked (All positions locked)"
    assert res_blk["pareto_candidates"] == []


def test_motor_a_polar_hemisphere_cationicity_and_stratified_sampling(monomer_dict: dict) -> None:
    """Verifies Δφ_polar <= 70°, K/R substitutions, μH preservation, and stratified k=1..max_mut."""
    # Sequence with several polar-face non-basic residues (D, E, S, Q, N) for clean sampling across k=1..4
    seed = _make_record("PolarSeed", "GFLDSIKHVGQAVGNAALKAVEE", monomer_dict)
    wheel_by_pos = {pt.index: pt for pt in seed.helical.wheel_points}

    cands = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=4,
        polar_angle_limit_deg=70.0,
        cationic_preference="KR",
        max_candidates=150,
        monomer_dict=monomer_dict,
    )
    assert len(cands) >= 10
    ks = {c.hamming_distance for c in cands}
    assert {1, 2, 3, 4}.issubset(ks), f"Expected stratified k=1..4 coverage, got {ks}"

    # P1 fix: stratified top selection reserves at least k=1 parsimonious candidate inside max_candidates=15
    cands_top15 = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=4,
        polar_angle_limit_deg=70.0,
        cationic_preference="KR",
        max_candidates=15,
        monomer_dict=monomer_dict,
    )
    assert len(cands_top15) == 15
    assert {c.hamming_distance for c in cands_top15} >= {1, 2, 3, 4}

    base_mu_h = seed.helical.mu_h
    for cand in cands:
        assert 1 <= cand.hamming_distance <= 4
        assert cand.delta_mu_h >= -0.045  # rounding tolerance around -0.04 guard
        assert cand.record.helical.mu_h >= base_mu_h - 0.04
        for pos1 in cand.mutated_positions:
            assert wheel_by_pos[pos1].delta_phi_polar_deg <= 70.0
            assert cand.record.canonical_sequence[pos1 - 1] in ("K", "R")

    # Top candidate increases net charge while preserving amphipathicity
    assert cands[0].delta_charge > 0.0

    # Documented discrepancy (`intention_engine.py:323-328`): ultra-narrow polar angle (5°) triggers
    # undocumented fallback widening to delta_phi_polar_deg <= 105.0 instead of returning [].
    cands_narrow = run_physicochemical_intention_mutator(
        seed_record=seed,
        intention_mode="increase_cationicity_polar",
        max_mutations=2,
        polar_angle_limit_deg=5.0,
        max_candidates=5,
        monomer_dict=monomer_dict,
    )
    if cands_narrow:
        assert all(
            wheel_by_pos[p].delta_phi_polar_deg <= 105.0
            for c in cands_narrow
            for p in c.mutated_positions
        )


def test_strict_lock_immutability_across_generations_and_modifications(monomer_dict: dict) -> None:
    """Verifies manually locked positions and terminal/NNAA mods remain immutable across Gen_0 -> Gen_1 -> Gen_2."""
    raw_mod = "Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2"
    can_seq, chem_info = parse_modified_sequence_string(raw_mod, monomer_dict=monomer_dict)
    locked = [1, 2, 5, 11]
    seed_g0 = PeptideRecord(
        id="seed_g0",
        name="ModSeed",
        raw_sequence=raw_mod,
        canonical_sequence=can_seq,
        generation=0,
        locked_positions=list(locked),
        chem_info=chem_info,
    )
    enrich_peptide_record(seed_g0, monomer_dict=monomer_dict)

    guide_df = compute_positional_conservation_guide(seed_g0, use_esm2=False)
    for pos1 in locked:
        row = guide_df.loc[guide_df["Posición (i)"] == pos1].iloc[0]
        assert row["Estado Bloqueo Manual"] == "🔒 Bloqueado"

    # Motor A canonical + diastereomeric D-scan
    cands_a = run_physicochemical_intention_mutator(
        seed_record=seed_g0,
        intention_mode="increase_cationicity_polar",
        max_mutations=3,
        locked_positions=locked,
        max_candidates=6,
        monomer_dict=monomer_dict,
    )
    cands_d = run_physicochemical_intention_mutator(
        seed_record=seed_g0,
        intention_mode="diastereomeric_d_scan_apolar",
        max_mutations=2,
        locked_positions=locked,
        max_candidates=4,
        monomer_dict=monomer_dict,
    )
    # Motor B with d_aa_and_nnaa alphabet (fast budget)
    res_b = run_infill_mutator_nsga2(
        seed_record=seed_g0,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.76,
        max_mutations=3,
        locked_positions=locked,
        pop_size=8,
        n_generations=2,
        random_seed=7,
        monomer_dict=monomer_dict,
        use_esm2_llr=False,
        chemical_alphabet_mode="d_aa_and_nnaa",
        max_non_canonical_edits=1,
    )
    cands_b = res_b["all_candidates"]
    assert len(cands_b) >= 1

    for cand in [*cands_a, *cands_d, *cands_b]:
        assert set(cand.mutated_positions).isdisjoint(locked)
        for pos1 in locked:
            assert cand.record.canonical_sequence[pos1 - 1] == seed_g0.canonical_sequence[pos1 - 1]
        assert cand.record.chem_info.n_term_mod == "Ac"
        assert cand.record.chem_info.c_term_mod == "NH2"
        assert cand.record.chem_info.non_natural_positions.get(5) == "Orn"
        assert cand.record.generation == 1
        assert cand.record.parent_id == seed_g0.id
        assert cand.record.locked_positions == locked

    # Cyclic reinjection Gen_0 -> Gen_1 -> Gen_2
    pool: List[PeptideRecord] = [seed_g0]
    selected_g1 = cands_b[:2]
    added_1 = reinject_mutants_into_pool(pool, selected_g1)
    assert added_1 == len(selected_g1)
    # Chemical deduplication rejects exact re-injection
    assert reinject_mutants_into_pool(pool, selected_g1) == 0

    gen1_parent = pool[1]
    assert gen1_parent.generation == 1
    assert gen1_parent.id != seed_g0.id

    cands_g2 = run_physicochemical_intention_mutator(
        seed_record=gen1_parent,
        intention_mode="maximize_amphipathicity_muh",
        max_mutations=2,
        max_candidates=4,
        monomer_dict=monomer_dict,
    )
    assert len(cands_g2) >= 1
    added_2 = reinject_mutants_into_pool(pool, cands_g2[:1])
    assert added_2 == 1
    gen2_rec = pool[-1]
    assert gen2_rec.generation == 2
    assert gen2_rec.parent_id == gen1_parent.id
    assert len({r.id for r in pool}) == len(pool)
    for pos1 in locked:
        assert gen2_rec.canonical_sequence[pos1 - 1] == seed_g0.canonical_sequence[pos1 - 1]
        assert gen2_rec.chem_info.non_natural_positions.get(5) == "Orn"


def test_motor_b_algorithms_alphabet_knee_map_elites_and_hv(monomer_dict: dict) -> None:
    """Verifies Motor B contracts: alphabet sizes (20/26/30), SMS-EMOA/NSGA-II, Knee, MAP-Elites, HV."""
    assert set(MOTOR_B_ALGORITHMS.keys()) == {"sms_emoa", "nsga2", "nsga3"}
    assert set(OBJECTIVE_MODES.keys()) == {"infill_3obj", "infill_4obj", "pareto_free_3obj"}
    assert set(CHEMICAL_ALPHABET_MODES.keys()) == {"canonical", "d_aa", "d_aa_and_nnaa"}
    assert len(INTENTION_MODES) == 6
    assert len(ALL_CANONICAL_AAS) == 20

    assert len(_build_discrete_alphabet("canonical", monomer_dict)) == 20
    assert len(_build_discrete_alphabet("d_aa", monomer_dict)) == 26
    assert len(_build_discrete_alphabet("d_aa_and_nnaa", monomer_dict)) == 30

    seed = _make_record("N4_2", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)
    rng = np.random.default_rng(42)
    llr_override = rng.normal(0.0, 0.6, size=(len(seed.canonical_sequence), 20))
    ent_override = np.full(len(seed.canonical_sequence), math.log2(20.0) * 0.6)

    for algo in ("sms_emoa", "nsga2"):
        res = run_infill_mutator_nsga2(
            seed_record=seed,
            x_col="net_charge_ph7_4",
            y_col="mu_h",
            target_x=8.5,
            target_y=0.78,
            max_mutations=4,
            pop_size=10,
            n_generations=3,
            random_seed=42,
            monomer_dict=monomer_dict,
            algorithm=algo,
            objective_mode="infill_3obj",
            use_esm2_llr=True,
            llr_matrix_override=llr_override,
            entropy_override=ent_override,
        )
        assert res["llr_source"] == "Custom_LLR_Matrix"
        all_cands: List[MutantCandidate] = res["all_candidates"]
        assert len(all_cands) >= 5
        assert all(1 <= c.hamming_distance <= 4 for c in all_cands)
        # P1 fix: pareto_candidates strictly contains only non-dominated Rank-1 solutions
        assert all(c.pareto_rank == 1 for c in res["pareto_candidates"])

        # Convergence history & normalized hypervolume bounds
        hist = res["convergence_history"]
        assert len(hist) >= 1
        assert all(0.0 <= h["hypervolume"] <= 1.0 for h in hist)
        assert 0.0 <= res["final_hypervolume"] <= 1.0

        # Knee points (1..3 from Rank 1)
        knees: List[MutantCandidate] = res["knee_candidates"]
        assert 1 <= len(knees) <= 3
        assert all(k.is_knee_point and k.pareto_rank == 1 for k in knees)

        # MAP-Elites 5x5 grid
        me = res["map_elites"]
        assert me["grid_size"] == 5
        assert len(me["score_grid"]) == 5
        assert 0.0 < me["coverage_pct"] <= 100.0
        assert len(me["elites"]) >= 1

    # Native fallback (use_pymoo=False) + pareto_free_3obj
    res_nat = run_infill_mutator_nsga2(
        seed_record=seed,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.78,
        max_mutations=3,
        pop_size=8,
        n_generations=2,
        random_seed=19,
        monomer_dict=monomer_dict,
        objective_mode="pareto_free_3obj",
        use_pymoo=False,
        use_esm2_llr=False,
    )
    assert "Integrado" in res_nat["backend_used"]
    assert len(res_nat["all_candidates"]) >= 1
    assert all(1 <= c.hamming_distance <= 3 for c in res_nat["all_candidates"])


def test_motor_b_ad_guarded_constraints_and_plots(monomer_dict: dict) -> None:
    """Verifies AD-Guarded conformal penalty g2, LCB fallback edge case, and Panel 4 plots/tables."""
    seed = _make_record("N4_2", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)

    class _StubConformalSuite:
        is_fitted = True

        def predict_batch(self, sequences, descriptors_list, helical_list, smiles_list, engine=None):
            preds = []
            for idx, _seq in enumerate(sequences):
                is_ood = idx % 2 == 1
                preds.append(
                    SimpleNamespace(
                        acp_prob=0.88,
                        amp_prob=0.86,
                        hc50_um=175.0,
                        tox_prob=0.14,
                        acp_ci_low=0.80,
                        acp_ci_high=0.95,
                        amp_ci_low=0.78,
                        amp_ci_high=0.92,
                        hc50_ci_low=135.0,
                        hc50_ci_high=215.0,
                        tox_ci_high=0.22,
                        conformal_alpha=0.10,
                        ad_distance=3.8 if is_ood else 0.7,
                        ad_status="Out-of-Domain" if is_ood else "In-Domain",
                        embedding_backend="stub_plm_v1",
                        model_summary="StubConformalSuite",
                    )
                )
            return preds

    res = run_infill_mutator_nsga2(
        seed_record=seed,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.0,
        target_y=0.76,
        max_mutations=2,
        pop_size=8,
        n_generations=2,
        random_seed=42,
        monomer_dict=monomer_dict,
        conformal_suite=_StubConformalSuite(),
        ad_guarded=True,
        use_esm2_llr=False,
    )
    assert "AD-Guarded" in res["backend_used"]
    assert any(c.record.functional.prediction_source == "PLM_Conformal_90%" for c in res["all_candidates"])

    # Verify g2 penalizes Out-of-Domain when ad_guarded=True
    rec_ood = _make_record("OOD_Probe", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)
    rec_ood.functional.ad_status = "Out-of-Domain"
    rec_ood.functional.ad_distance = 2.4
    g_unguarded = _compute_g1_g2_constraints(rec_ood, FilterConfig(), ad_guarded=False)
    g_guarded = _compute_g1_g2_constraints(rec_ood, FilterConfig(), ad_guarded=True)
    assert g_guarded[1] >= g_unguarded[1] + 0.50 + 2.4 - 1e-9

    # Verify P0 fix: genuine conformal LCB == 0.0 uses 0.0 rather than falling back to optimistic point acp_score
    rec_edge = _make_record("LCB_Zero", "GFLKAIKHVGKAVGKAALKAVKK", monomer_dict)
    rec_edge.functional.prediction_source = "PLM_Conformal_90%"
    rec_edge.functional.acp_score = 2.7
    rec_edge.functional.acp_ci_low = 0.0
    pot_zero, _ = _compute_potency_and_safety_scores(rec_edge, FilterConfig(), ad_guarded=True)
    rec_edge.functional.acp_ci_low = 2.0
    pot_high, _ = _compute_potency_and_safety_scores(rec_edge, FilterConfig(), ad_guarded=True)
    assert pot_zero < pot_high

    # Cross-module summary DF & all Panel 4 Plotly visualizations
    cross_df = build_cross_module_summary_df([seed], db_df=None)
    assert len(cross_df) == 1
    assert "nearest_db_peptide" in cross_df.columns

    cand_df = candidates_to_dataframe(res["all_candidates"], x_col="net_charge_ph7_4", y_col="mu_h")
    assert not cand_df.empty
    assert isinstance(plot_infill_chemical_space_trajectory(seed, [seed], res), go.Figure)
    assert isinstance(plot_pareto_front_tradeoff(res["all_candidates"], "infill_3obj"), go.Figure)
    assert isinstance(plot_nsga_convergence_history(res["convergence_history"], "NSGA2"), go.Figure)
    assert isinstance(plot_map_elites_grid(res["map_elites"]), go.Figure)
    assert isinstance(plot_mutation_alignment_matrix(seed, res["all_candidates"], max_rows=6), go.Figure)
