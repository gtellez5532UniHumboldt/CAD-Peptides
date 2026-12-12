"""
Motor B — Explorador Multiobjetivo Discreto (SMS-EMOA / NSGA-II / NSGA-III + fallback nativo)
para Infill de Espacios Vacíos y Optimización Libre de Pareto.
"""

from __future__ import annotations

import random
import time as _time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.embeddings_plm import PLMEmbeddingEngine
from src.ingest_panel0 import load_monomer_dictionary
from src.models import FilterConfig, MutantCandidate, PeptideRecord
from src.mutator.alphabet import (
    HAS_PYMOO,
    NSGA2,
    NSGA3,
    SMSEMOA,
    Callback,
    Crossover,
    ElementwiseDuplicateElimination,
    Mutation,
    Problem,
    Sampling,
    TournamentSelection,
    _build_map_elites_archive,
    _compute_crowding_distance,
    _compute_normalized_hypervolume,
    _constrained_non_dominated_sort,
    _identify_pareto_knee_points,
    _select_das_dennis_partitions,
    get_reference_directions,
    pymoo_minimize,
)
from src.mutator.infill_context import _InfillSearchContext, _prepare_infill_search_space


def _make_peptide_batch_problem(ctx: _InfillSearchContext) -> Any:
    pen_f = np.concatenate([[10.0], np.ones(ctx.n_obj - 1, dtype=float)])
    pen_g = np.array([5.0, 5.0], dtype=float)

    class _PeptideBatchProblem(Problem):  # type: ignore
        def __init__(self) -> None:
            super().__init__(
                n_var=ctx.n_edit, n_obj=ctx.n_obj, n_ieq_constr=2, xl=0, xu=ctx.n_tok - 1, vtype=int
            )

        def _evaluate(self, X: np.ndarray, out: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
            decoded = [ctx.decode_vec(row) for row in X]
            ctx.evaluate_decoded_batch(decoded)
            F_mat = np.zeros((len(X), ctx.n_obj), dtype=float)
            G_mat = np.zeros((len(X), 2), dtype=float)
            for i, (_, _, rk) in enumerate(decoded):
                if rk == ctx.base_raw_key or rk not in ctx.eval_cache:
                    F_mat[i], G_mat[i] = pen_f, pen_g
                else:
                    F_mat[i], G_mat[i], _ = ctx.eval_cache[rk]
            out["F"], out["G"] = F_mat, G_mat

    return _PeptideBatchProblem()


def _make_warm_start_sampling(ctx: _InfillSearchContext, op_rng: random.Random) -> Any:
    class _WarmStartDiscreteSampling(Sampling):  # type: ignore
        def _do(self, problem: Any, n_samples: int, **kwargs: Any) -> np.ndarray:
            X = np.zeros((n_samples, ctx.n_edit), dtype=int)
            seen: set[str] = set()
            warm_list = ctx.build_warm_start_vectors(max(1, int(round(n_samples * 0.35))), op_rng)
            idx_out = 0
            for wv in warm_list[:n_samples]:
                seen.add(ctx.decode_vec(wv)[2])
                X[idx_out, :] = wv
                idx_out += 1
            while idx_out < n_samples:
                vec = ctx.random_valid_vec(op_rng)
                for _ in range(8):
                    if ctx.decode_vec(vec)[2] not in seen:
                        break
                    vec = ctx.random_valid_vec(op_rng)
                seen.add(ctx.decode_vec(vec)[2])
                X[idx_out, :] = vec
                idx_out += 1
            return X

    return _WarmStartDiscreteSampling()


def _make_helical_crossover(ctx: _InfillSearchContext, op_rng: random.Random) -> Any:
    class _HelicalFaceDiscreteCrossover(Crossover):  # type: ignore
        def __init__(self) -> None:
            super().__init__(n_parents=2, n_offsprings=2)

        def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
            _, n_matings, n_var = X.shape
            Y = np.zeros((2, n_matings, n_var), dtype=int)
            for k in range(n_matings):
                p1, p2 = X[0, k], X[1, k]
                if ctx.helical_crossover and op_rng.random() < 0.55:
                    c1 = np.where(ctx.polar_var_mask, p1, p2)
                    c2 = np.where(ctx.polar_var_mask, p2, p1)
                else:
                    c1, c2 = ctx.base_edit_vec.copy(), ctx.base_edit_vec.copy()
                    for vi in range(n_var):
                        if int(p1[vi]) != int(ctx.base_edit_vec[vi]) or int(p2[vi]) != int(ctx.base_edit_vec[vi]):
                            c1[vi], c2[vi] = (p1[vi], p2[vi]) if op_rng.random() < 0.5 else (p2[vi], p1[vi])
                Y[0, k] = ctx.repair_vec(c1, op_rng)
                Y[1, k] = ctx.repair_vec(c2, op_rng)
            return Y

    return _HelicalFaceDiscreteCrossover()


def _make_plm_mutation(ctx: _InfillSearchContext, op_rng: random.Random) -> Any:
    class _PLMGuidedDiscreteMutation(Mutation):  # type: ignore
        def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
            Y = X.copy()
            for i in range(len(Y)):
                if op_rng.random() < 0.78:
                    vi = ctx.sample_var_index(op_rng)
                    if op_rng.random() < 0.25 and int(Y[i, vi]) != int(ctx.base_edit_vec[vi]):
                        Y[i, vi] = ctx.base_edit_vec[vi]
                    else:
                        Y[i, vi] = ctx.sample_token_for_var(vi, op_rng, exclude_idx=int(Y[i, vi]))
                Y[i] = ctx.repair_vec(Y[i], op_rng)
            return Y

    return _PLMGuidedDiscreteMutation()


def _make_hypervolume_callback(ctx: _InfillSearchContext, early_stop_patience: int) -> Any:
    class _HypervolumeCallback(Callback):  # type: ignore
        def notify(self, algorithm_obj: Any) -> None:
            gen_n = int(getattr(algorithm_obj, "n_gen", len(ctx.convergence_history) + 1))
            ctx.record_generation_metrics(gen_n)
            if (
                early_stop_patience > 0
                and len(ctx.convergence_history) >= max(5, early_stop_patience + 1)
                and ctx.convergence_history[-1]["feasible_ratio"] > 0.0
            ):
                prev_hv = ctx.convergence_history[-1 - early_stop_patience]["hypervolume"]
                curr_hv = ctx.convergence_history[-1]["hypervolume"]
                if (curr_hv - prev_hv) < 1e-4:
                    algorithm_obj.termination.force_termination = True

    return _HypervolumeCallback()


def _build_pymoo_components(
    ctx: _InfillSearchContext,
    op_rng: random.Random,
    early_stop_patience: int,
) -> Tuple[Any, Dict[str, Any], Any]:
    class _PeptideDuplicateElimination(ElementwiseDuplicateElimination):  # type: ignore
        def is_equal(self, a: Any, b: Any) -> bool:
            return bool(np.array_equal(a.X, b.X))

    common_ops = dict(
        sampling=_make_warm_start_sampling(ctx, op_rng),
        crossover=_make_helical_crossover(ctx, op_rng),
        mutation=_make_plm_mutation(ctx, op_rng),
        eliminate_duplicates=_PeptideDuplicateElimination(),
    )
    return _make_peptide_batch_problem(ctx), common_ops, _make_hypervolume_callback(ctx, early_stop_patience)


def _build_pymoo_algorithm(
    ctx: _InfillSearchContext,
    pop_size: int,
    random_seed: int,
    common_ops: Dict[str, Any],
) -> Tuple[Any, str]:
    if ctx.algo_key == "sms_emoa":
        return SMSEMOA(pop_size=pop_size, n_offsprings=pop_size, **common_ops), "pymoo SMS-EMOA Discreto (Hipervolumen"

    if ctx.algo_key == "nsga3":
        n_part = _select_das_dennis_partitions(ctx.n_obj, pop_size)
        ref_dirs = get_reference_directions("das-dennis", ctx.n_obj, n_partitions=n_part)
        eff_pop = max(pop_size, len(ref_dirs))

        def _det_nsga3_tournament(
            pop_arg: Any, P_arg: np.ndarray, random_state: Any = None, **kw_arg: Any
        ) -> np.ndarray:
            rng_t = random_state if random_state is not None else np.random.default_rng(random_seed)
            S_out = np.zeros(P_arg.shape[0], dtype=int)
            for idx_p in range(P_arg.shape[0]):
                a_i, b_i = int(P_arg[idx_p, 0]), int(P_arg[idx_p, 1])
                cva = float(pop_arg[a_i].CV[0]) if hasattr(pop_arg[a_i].CV, "__len__") else float(pop_arg[a_i].CV)
                cvb = float(pop_arg[b_i].CV[0]) if hasattr(pop_arg[b_i].CV, "__len__") else float(pop_arg[b_i].CV)
                if cva != cvb:
                    S_out[idx_p] = a_i if cva < cvb else b_i
                else:
                    S_out[idx_p] = a_i if float(rng_t.random()) < 0.5 else b_i
            return S_out[:, None]

        algo = NSGA3(
            ref_dirs=ref_dirs,
            pop_size=eff_pop,
            selection=TournamentSelection(func_comp=_det_nsga3_tournament),
            **common_ops,
        )
        return algo, f"pymoo NSGA-III Discreto ({len(ref_dirs)} RefDirs"

    return NSGA2(pop_size=pop_size, **common_ops), "pymoo NSGA-II Discreto (Restricciones Duras M2 + Desarrollabilidad"


def _run_pymoo_discrete_nsga(
    ctx: _InfillSearchContext,
    pop_size: int,
    n_generations: int,
    random_seed: int,
    early_stop_patience: int,
) -> Tuple[bool, str]:
    """Ejecuta optimización evolutiva discreta por lotes mediante pymoo (SMS-EMOA / NSGA-II / NSGA-III)."""
    backend_used = f"NSGA-II Discreto Integrado (Deb Constrained Dominance | {ctx.obj_mode})"
    if not HAS_PYMOO or Problem is None or pymoo_minimize is None:
        return False, backend_used

    try:
        op_rng = random.Random(random_seed + 101)  # noqa: S311  # deterministic scientific PRNG
        pymoo_prob, common_ops, hv_cb = _build_pymoo_components(ctx, op_rng, early_stop_patience)
        pymoo_algo, algo_title = _build_pymoo_algorithm(ctx, pop_size, random_seed, common_ops)
        pymoo_minimize(
            pymoo_prob,
            pymoo_algo,
            ("n_gen", max(1, n_generations)),
            seed=random_seed,
            callback=hv_cb,
            verbose=False,
        )
        if ctx.eval_cache:
            ad_suffix = " + AD-Guarded Conformal LCB/UCB" if (ctx.ad_guarded and ctx.conformal_suite is not None) else ""
            llr_suffix = " + ESM-2 LLR" if ctx.has_active_llr else ""
            chem_suffix = f" + {ctx.chemical_alphabet_mode}" if ctx.chemical_alphabet_mode != "canonical" else ""
            return True, f"{algo_title}{llr_suffix}{chem_suffix}{ad_suffix})"
    except Exception as exc:
        backend_used = f"NSGA-II Discreto Integrado (Fallback de pymoo: {type(exc).__name__})"

    return False, backend_used


def _init_native_population(ctx: _InfillSearchContext, pop_size: int, rng_nat: random.Random) -> List[np.ndarray]:
    pop_vecs: List[np.ndarray] = ctx.build_warm_start_vectors(max(1, pop_size // 3), rng_nat)
    seen_nat: set[str] = {ctx.decode_vec(v)[2] for v in pop_vecs}
    attempts = 0
    while len(pop_vecs) < pop_size and attempts < pop_size * 6:
        attempts += 1
        v = ctx.random_valid_vec(rng_nat)
        rk = ctx.decode_vec(v)[2]
        if rk != ctx.base_raw_key and rk not in seen_nat:
            seen_nat.add(rk)
            pop_vecs.append(v)
    return pop_vecs or [ctx.random_valid_vec(rng_nat)]


def _generate_native_offspring(
    ctx: _InfillSearchContext,
    pop_vecs: Sequence[np.ndarray],
    pop_objs: np.ndarray,
    pop_cvs: np.ndarray,
    pop_size: int,
    rng_nat: random.Random,
) -> List[np.ndarray]:
    fronts = _constrained_non_dominated_sort(pop_objs, pop_cvs)
    rank_map: Dict[int, int] = {}
    crowd_map: Dict[int, float] = {}
    for f_idx, front in enumerate(fronts, start=1):
        c_dists = _compute_crowding_distance(pop_objs, front)
        for idx_p in front:
            rank_map[idx_p] = f_idx
            crowd_map[idx_p] = c_dists.get(idx_p, 0.0)

    def _tournament_select() -> np.ndarray:
        i1, i2 = rng_nat.randrange(len(pop_vecs)), rng_nat.randrange(len(pop_vecs))
        r1, r2 = rank_map.get(i1, 99), rank_map.get(i2, 99)
        if r1 != r2:
            return pop_vecs[i1] if r1 < r2 else pop_vecs[i2]
        return pop_vecs[i1] if crowd_map.get(i1, 0.0) >= crowd_map.get(i2, 0.0) else pop_vecs[i2]

    offspring_vecs: List[np.ndarray] = []
    attempts = 0
    max_attempts = max(pop_size * 12, 24)
    while len(offspring_vecs) < pop_size and attempts < max_attempts:
        attempts += 1
        p1, p2 = _tournament_select(), _tournament_select()
        if ctx.helical_crossover and rng_nat.random() < 0.55:
            child = np.where(ctx.polar_var_mask, p1, p2)
        else:
            child = np.where([rng_nat.random() < 0.5 for _ in range(ctx.n_edit)], p1, p2)
        if rng_nat.random() < 0.75:
            vi = ctx.sample_var_index(rng_nat)
            if rng_nat.random() < 0.25 and int(child[vi]) != int(ctx.base_edit_vec[vi]):
                child[vi] = ctx.base_edit_vec[vi]
            else:
                child[vi] = ctx.sample_token_for_var(vi, rng_nat, exclude_idx=int(child[vi]))
        child = ctx.repair_vec(child, rng_nat)
        if ctx.decode_vec(child)[2] != ctx.base_raw_key:
            offspring_vecs.append(child)
    return offspring_vecs


def _select_next_native_population(
    ctx: _InfillSearchContext,
    combined_vecs: Sequence[np.ndarray],
    pop_size: int,
) -> List[np.ndarray]:
    uniq_vecs: List[np.ndarray] = []
    uniq_keys: List[str] = []
    seen_comb: set[str] = set()
    decoded_comb: List[Tuple[str, Dict[int, str], str]] = []
    for v in combined_vecs:
        dec = ctx.decode_vec(v)
        if dec[2] != ctx.base_raw_key and dec[2] not in seen_comb:
            seen_comb.add(dec[2])
            uniq_vecs.append(v)
            uniq_keys.append(dec[2])
            decoded_comb.append(dec)

    ctx.evaluate_decoded_batch(decoded_comb)
    comb_objs = np.array([ctx.eval_cache[rk][0] for rk in uniq_keys], dtype=float)
    comb_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[rk][1]))) for rk in uniq_keys], dtype=float)
    comb_fronts = _constrained_non_dominated_sort(comb_objs, comb_cvs)

    next_pop: List[np.ndarray] = []
    for front in comb_fronts:
        if len(next_pop) + len(front) <= pop_size:
            next_pop.extend(uniq_vecs[idx_f] for idx_f in front)
        else:
            c_dists = _compute_crowding_distance(comb_objs, front)
            sorted_by_crowd = sorted(front, key=lambda idx_f: c_dists.get(idx_f, 0.0), reverse=True)
            next_pop.extend(uniq_vecs[idx_f] for idx_f in sorted_by_crowd[: pop_size - len(next_pop)])
            break
    return next_pop


def _run_native_discrete_nsga(
    ctx: _InfillSearchContext,
    pop_size: int,
    n_generations: int,
    random_seed: int,
) -> None:
    """Ejecuta el fallback nativo vectorizado por lotes de NSGA-II con cota estricta de lazos."""
    rng_nat = random.Random(random_seed)  # noqa: S311  # deterministic scientific PRNG
    pop_vecs = _init_native_population(ctx, pop_size, rng_nat)

    for gen_idx in range(1, max(1, n_generations) + 1):
        decoded_pop = [ctx.decode_vec(v) for v in pop_vecs]
        ctx.evaluate_decoded_batch(decoded_pop)
        pop_keys = [d[2] for d in decoded_pop]
        pop_objs = np.array([ctx.eval_cache[rk][0] for rk in pop_keys], dtype=float)
        pop_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[rk][1]))) for rk in pop_keys], dtype=float)

        offspring_vecs = _generate_native_offspring(ctx, pop_vecs, pop_objs, pop_cvs, pop_size, rng_nat)
        if not offspring_vecs and not pop_vecs:
            break

        pop_vecs = _select_next_native_population(ctx, pop_vecs + offspring_vecs, pop_size)
        ctx.record_generation_metrics(gen_idx)


def _finalize_infill_pareto_result(
    ctx: _InfillSearchContext,
    backend_used: str,
    t_start: float,
) -> Dict[str, Any]:
    """Ordena el archivo completo por dominancia restringida, knee points y MAP-Elites."""
    all_keys = list(ctx.eval_cache.keys())
    all_objs = np.array([ctx.eval_cache[k][0] for k in all_keys], dtype=float)
    all_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[k][1]))) for k in all_keys], dtype=float)
    final_fronts = _constrained_non_dominated_sort(all_objs, all_cvs)

    all_candidates: List[MutantCandidate] = []
    obj_by_key: Dict[str, np.ndarray] = {k: ctx.eval_cache[k][0] for k in all_keys}
    for f_rank, front in enumerate(final_fronts, start=1):
        c_dists = _compute_crowding_distance(all_objs, front)
        for idx_s in front:
            key_s = all_keys[idx_s]
            _, _, cand_obj = ctx.eval_cache[key_s]
            cand_obj.pareto_rank = f_rank
            cand_obj.crowding_distance = round(float(c_dists.get(idx_s, 0.0)), 3)
            all_candidates.append(cand_obj)

    knee_keys = _identify_pareto_knee_points(all_candidates, obj_by_key, max_knees=3)
    knee_set = set(knee_keys)

    all_candidates.sort(
        key=lambda c: (
            c.pareto_rank,
            not (c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass),
            not c.is_knee_point,
            c.target_distance_xy if ctx.obj_mode != "pareto_free_3obj" else -c.potency_score,
            -(c.record.functional.conservative_desirability or c.record.functional.desirability_score),
            c.hamming_distance,
        )
    )

    pareto_candidates = [c for c in all_candidates if c.pareto_rank == 1]
    if len(pareto_candidates) < 5:
        pareto_candidates = all_candidates[:12]

    knee_candidates = [c for c in all_candidates if c.record.raw_sequence in knee_set]
    final_hv = (
        ctx.convergence_history[-1]["hypervolume"]
        if ctx.convergence_history
        else _compute_normalized_hypervolume(all_objs, all_cvs, ctx.hv_ref_point)
    )
    map_elites = _build_map_elites_archive(
        candidates=all_candidates,
        x_col=ctx.x_col,
        y_col=ctx.y_col,
        objective_mode=ctx.obj_mode,
        target_x=ctx.target_x,
        target_y=ctx.target_y,
        grid_size=5,
    )

    return {
        "pareto_candidates": pareto_candidates[:20],
        "all_candidates": all_candidates,
        "knee_candidates": knee_candidates,
        "backend_used": backend_used,
        "algorithm": ctx.algo_key,
        "objective_mode": ctx.obj_mode,
        "chemical_alphabet_mode": ctx.chemical_alphabet_mode,
        "llr_source": ctx.llr_source,
        "x_col": ctx.x_col,
        "y_col": ctx.y_col,
        "target_x": ctx.target_x,
        "target_y": ctx.target_y,
        "tol_x": ctx.eff_tol_x,
        "tol_y": ctx.eff_tol_y,
        "convergence_history": ctx.convergence_history,
        "final_hypervolume": final_hv,
        "map_elites": map_elites,
        "runtime_sec": round(_time.perf_counter() - t_start, 3),
        "n_unique_evaluated": len(ctx.eval_cache),
    }


def run_infill_mutator_nsga2(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    tol_x: Optional[float] = None,
    tol_y: Optional[float] = None,
    max_mutations: int = 5,
    locked_positions: Optional[Sequence[int]] = None,
    pop_size: int = 36,
    n_generations: int = 12,
    random_seed: int = 42,
    monomer_dict: Optional[Dict[str, Any]] = None,
    filter_cfg: Optional[FilterConfig] = None,
    use_pymoo: bool = True,
    conformal_suite: Optional[Any] = None,
    ad_guarded: bool = False,
    plm_engine: Optional[PLMEmbeddingEngine] = None,
    algorithm: str = "nsga2",
    objective_mode: str = "infill_3obj",
    use_esm2_llr: bool = True,
    helical_crossover: bool = True,
    chemical_alphabet_mode: str = "canonical",
    max_non_canonical_edits: int = 2,
    early_stop_patience: int = 0,
    llr_matrix_override: Optional[np.ndarray] = None,
    entropy_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Motor B v2 (Infill & Pareto Multiobjetivo Discreto con Evaluación Vectorizada por Lotes).
    """
    t_start = _time.perf_counter()
    eff_monomer = monomer_dict if monomer_dict is not None else load_monomer_dictionary()
    eff_filter = filter_cfg if filter_cfg is not None else FilterConfig()

    ctx = _prepare_infill_search_space(
        seed_record=seed_record,
        x_col=x_col,
        y_col=y_col,
        target_x=target_x,
        target_y=target_y,
        tol_x=tol_x,
        tol_y=tol_y,
        max_mutations=max_mutations,
        locked_positions=locked_positions,
        monomer_dict=eff_monomer,
        filter_cfg=eff_filter,
        conformal_suite=conformal_suite,
        ad_guarded=ad_guarded,
        plm_engine=plm_engine,
        algorithm=algorithm,
        objective_mode=objective_mode,
        use_esm2_llr=use_esm2_llr,
        helical_crossover=helical_crossover,
        chemical_alphabet_mode=chemical_alphabet_mode,
        max_non_canonical_edits=max_non_canonical_edits,
        llr_matrix_override=llr_matrix_override,
        entropy_override=entropy_override,
    )
    if ctx is None:
        algo_key = (algorithm or "nsga2").strip().lower()
        obj_mode = (objective_mode or "infill_3obj").strip().lower()
        return {
            "pareto_candidates": [],
            "all_candidates": [],
            "knee_candidates": [],
            "backend_used": "Blocked (All positions locked)",
            "algorithm": algo_key if algo_key in ("sms_emoa", "nsga2", "nsga3") else "nsga2",
            "objective_mode": obj_mode if obj_mode in ("infill_3obj", "infill_4obj", "pareto_free_3obj") else "infill_3obj",
            "chemical_alphabet_mode": chemical_alphabet_mode,
            "llr_source": "None",
            "x_col": x_col,
            "y_col": y_col,
            "target_x": target_x,
            "target_y": target_y,
            "tol_x": tol_x or 0.1,
            "tol_y": tol_y or 0.1,
            "convergence_history": [],
            "final_hypervolume": 0.0,
            "map_elites": _build_map_elites_archive([], x_col, y_col, obj_mode, target_x, target_y),
            "runtime_sec": round(_time.perf_counter() - t_start, 3),
            "n_unique_evaluated": 0,
        }

    pymoo_succeeded, backend_used = (
        _run_pymoo_discrete_nsga(ctx, pop_size, n_generations, random_seed, early_stop_patience)
        if (HAS_PYMOO and use_pymoo)
        else (False, f"NSGA-II Discreto Integrado (Deb Constrained Dominance | {ctx.obj_mode})")
    )
    if not pymoo_succeeded:
        _run_native_discrete_nsga(ctx, pop_size, n_generations, random_seed)

    return _finalize_infill_pareto_result(ctx, backend_used=backend_used, t_start=t_start)
