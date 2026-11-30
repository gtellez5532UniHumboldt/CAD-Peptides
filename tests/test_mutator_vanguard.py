"""
Comprehensive tests for Motor B v2 (SMS-EMOA / NSGA-II / NSGA-III, vectorized
batch evaluation, ESM-2 LLR softmax mutation kernel, helical-face crossover,
extended SPPS chemical alphabet, Hypervolume convergence, Pareto Knee Points,
and MAP-Elites quality-diversity archive).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ingest_panel0 import get_reference_control_records, load_monomer_dictionary
from src.models import FilterConfig
from src.mutator_panel4 import (
    ALL_CANONICAL_AAS,
    plot_infill_chemical_space_trajectory,
    plot_map_elites_grid,
    plot_nsga_convergence_history,
    plot_pareto_front_tradeoff,
    run_infill_mutator_nsga2,
)


@pytest.fixture(scope="module")
def monomer_dict():
    return load_monomer_dictionary()


@pytest.fixture(scope="module")
def c1_record(monomer_dict):
    return {r.name: r for r in get_reference_control_records(monomer_dict)}["C1"]


@pytest.mark.parametrize("algorithm", ["sms_emoa", "nsga2", "nsga3"])
def test_algorithms_determinism_and_hard_invariants(algorithm, c1_record, monomer_dict):
    """All three pymoo backends are deterministic and enforce 1..max_mut and locked positions."""
    locked = [1, 2, 3, 4]
    kwargs = dict(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=9.0,
        target_y=0.75,
        max_mutations=4,
        locked_positions=locked,
        pop_size=24,
        n_generations=5,
        random_seed=77,
        monomer_dict=monomer_dict,
        algorithm=algorithm,
        objective_mode="infill_4obj" if algorithm == "nsga3" else "infill_3obj",
        use_esm2_llr=False,
    )
    res1 = run_infill_mutator_nsga2(**kwargs)
    res2 = run_infill_mutator_nsga2(**kwargs)

    assert len(res1["pareto_candidates"]) >= 1
    assert [c.record.raw_sequence for c in res1["pareto_candidates"]] == [
        c.record.raw_sequence for c in res2["pareto_candidates"]
    ]

    # Monotonic cumulative Hypervolume across generations
    conv = res1["convergence_history"]
    assert len(conv) >= 2
    hvs = [row["hypervolume"] for row in conv]
    assert all(hvs[i] >= hvs[i - 1] - 1e-9 for i in range(1, len(hvs)))
    assert res1["final_hypervolume"] >= 0.0

    # Hard invariants: locked positions untouched and 1 <= hamming <= max_mutations
    base_seq = c1_record.canonical_sequence
    for cand in res1["all_candidates"]:
        assert 1 <= cand.hamming_distance <= 4
        assert cand.record.canonical_sequence[:4] == base_seq[:4]
        assert not (set(cand.mutated_positions) & set(locked))


def test_vectorized_batch_evaluation_calls_conformal_suite_in_batches(c1_record, monomer_dict):
    """Verifies pymoo.core.problem.Problem batches predictions per generation instead of 1-by-1."""
    from types import SimpleNamespace

    batch_sizes = []

    class _SpyConformalSuite:
        is_fitted = True

        def predict_batch(self, sequences, descriptors_list, helical_list, smiles_list=None, engine=None):
            batch_sizes.append(len(sequences))
            return [
                SimpleNamespace(
                    acp_prob=0.90,
                    acp_ci_low=0.80,
                    acp_ci_high=0.96,
                    amp_prob=0.92,
                    amp_ci_low=0.82,
                    amp_ci_high=0.98,
                    tox_prob=0.14,
                    tox_ci_low=0.06,
                    tox_ci_high=0.24,
                    hc50_um=185.0,
                    hc50_ci_low=145.0,
                    hc50_ci_high=230.0,
                    ad_status="In-Domain",
                    ad_distance=0.05,
                    ad_in_domain_threshold=0.15,
                    ad_out_domain_threshold=0.30,
                    conformal_alpha=0.10,
                    model_summary="SpyConformal",
                    embedding_backend="SpyBatch",
                )
                for _ in sequences
            ]

    res = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.5,
        target_y=0.73,
        max_mutations=3,
        pop_size=20,
        n_generations=4,
        random_seed=19,
        monomer_dict=monomer_dict,
        conformal_suite=_SpyConformalSuite(),
        ad_guarded=True,
        algorithm="sms_emoa",
        use_esm2_llr=False,
    )

    assert res["n_unique_evaluated"] >= 20
    assert len(batch_sizes) >= 1
    # Vectorized batching must evaluate multiple sequences per call (far fewer calls than total unique seqs)
    assert max(batch_sizes) >= 8
    assert len(batch_sizes) < res["n_unique_evaluated"] / 3.0
    assert "AD-Guarded Conformal LCB/UCB" in res["backend_used"]


def test_llr_softmax_kernel_biases_mutations_toward_high_llr_substitutions(c1_record, monomer_dict):
    """A strongly biased LLR matrix must steer sampled substitutions far above unbiased baseline."""
    n_res = len(c1_record.canonical_sequence)
    llr_biased = np.full((n_res, 20), -3.0, dtype=np.float64)
    # Strongly favor Arginine ('R') at position 6 (0-based 5) and Lysine ('K') at position 9 (0-based 8)
    r_idx = ALL_CANONICAL_AAS.index("R")
    k_idx = ALL_CANONICAL_AAS.index("K")
    llr_biased[5, r_idx] = 6.0
    llr_biased[8, k_idx] = 6.0

    common_kw = dict(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=9.0,
        target_y=0.74,
        max_mutations=3,
        pop_size=24,
        n_generations=4,
        random_seed=42,
        monomer_dict=monomer_dict,
        algorithm="sms_emoa",
    )
    res_biased = run_infill_mutator_nsga2(**common_kw, llr_matrix_override=llr_biased)
    res_unbiased = run_infill_mutator_nsga2(**common_kw, use_esm2_llr=False)

    assert res_biased["llr_source"] == "Custom_LLR_Matrix"

    def _hit_rate(res_dict):
        hits = [
            c
            for c in res_dict["all_candidates"]
            if (c.record.canonical_sequence[5] == "R") or (c.record.canonical_sequence[8] == "K")
        ]
        return len(hits) / max(len(res_dict["all_candidates"]), 1)

    rate_biased = _hit_rate(res_biased)
    rate_unbiased = _hit_rate(res_unbiased)
    assert rate_biased >= 0.30
    assert rate_biased > rate_unbiased * 2.5


def test_extended_spps_chemical_alphabet_d_aa_and_nnaa_constraints(c1_record, monomer_dict):
    """SPPS extended alphabet generates valid D-aa/NNAA mutants respecting max_non_canonical_edits."""
    locked = [1, 2]
    res = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="half_life_min",
        y_col="hc50_um",
        target_x=35.0,
        target_y=220.0,
        max_mutations=4,
        locked_positions=locked,
        pop_size=24,
        n_generations=5,
        random_seed=31,
        monomer_dict=monomer_dict,
        algorithm="sms_emoa",
        chemical_alphabet_mode="d_aa_and_nnaa",
        max_non_canonical_edits=2,
        use_esm2_llr=False,
    )
    assert res["chemical_alphabet_mode"] == "d_aa_and_nnaa"
    assert len(res["all_candidates"]) >= 10

    nc_found = 0
    for cand in res["all_candidates"]:
        assert 1 <= cand.hamming_distance <= 4
        assert not (set(cand.mutated_positions) & set(locked))
        nnaas = cand.record.chem_info.non_natural_positions or {}
        assert len(nnaas) <= 2
        if nnaas:
            nc_found += 1
            assert "[" in cand.record.raw_sequence
            assert cand.record.descriptors.mw > 0
    assert nc_found >= 1


def test_pareto_free_mode_knee_points_map_elites_and_plots(c1_record, monomer_dict):
    """Validates Free-Pareto 3-Obj mode, Knee Point detection, MAP-Elites archive, and Plotly visuals."""
    res = run_infill_mutator_nsga2(
        seed_record=c1_record,
        x_col="net_charge_ph7_4",
        y_col="mu_h",
        target_x=8.0,
        target_y=0.72,
        max_mutations=3,
        pop_size=24,
        n_generations=5,
        random_seed=11,
        monomer_dict=monomer_dict,
        algorithm="sms_emoa",
        objective_mode="pareto_free_3obj",
        use_esm2_llr=False,
        early_stop_patience=4,
    )
    assert res["objective_mode"] == "pareto_free_3obj"
    assert len(res["knee_candidates"]) >= 1
    assert all(c.is_knee_point and c.pareto_rank == 1 for c in res["knee_candidates"])

    me = res["map_elites"]
    assert me["coverage_pct"] > 0.0
    assert me["qd_score"] > 0.0
    assert len(me["elites"]) >= 1
    # MAP-Elites elites must have unique raw sequences
    elite_seqs = [c.record.raw_sequence for c in me["elites"]]
    assert len(elite_seqs) == len(set(elite_seqs))

    # All 4 Plotly visualizations build cleanly
    fig_traj = plot_infill_chemical_space_trajectory(c1_record, [c1_record], res)
    fig_par = plot_pareto_front_tradeoff(res["all_candidates"][:25], objective_mode="pareto_free_3obj")
    fig_hv = plot_nsga_convergence_history(res["convergence_history"], algorithm_label="SMS-EMOA")
    fig_me = plot_map_elites_grid(me)
    assert len(fig_traj.data) >= 3
    assert len(fig_par.data) >= 1
    assert len(fig_hv.data) == 2
    assert len(fig_me.data) == 1
