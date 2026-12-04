"""
Panel 4: Rediseño, Cruce Multidimensional, Mutador Dirigido e Infill Mutator NSGA-II (src/mutator_panel4.py).

Fachada de compatibilidad sobre el paquete modular `src.mutator`.
"""

from __future__ import annotations

from src.constants import AA_TO_IDX
from src.mutator.alphabet import (
    ALL_CANONICAL_AAS,
    CHEMICAL_ALPHABET_MODES,
    HAS_PYMOO,
    INTENTION_MODES,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
    _build_discrete_alphabet,
    _build_map_elites_archive,
    _build_mutant_record,
    _compute_biophysical_preference_matrix,
    _compute_crowding_distance,
    _compute_normalized_hypervolume,
    _compute_potency_and_safety_scores,
    _constrained_non_dominated_sort,
    _identify_pareto_knee_points,
    _select_das_dennis_partitions,
    compute_mutations_list,
)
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

__all__ = [
    "AA_TO_IDX",
    "ALL_CANONICAL_AAS",
    "CHEMICAL_ALPHABET_MODES",
    "HAS_PYMOO",
    "INTENTION_MODES",
    "MOTOR_B_ALGORITHMS",
    "OBJECTIVE_MODES",
    "_build_discrete_alphabet",
    "_build_map_elites_archive",
    "_build_mutant_record",
    "_compute_biophysical_preference_matrix",
    "_compute_crowding_distance",
    "_compute_normalized_hypervolume",
    "_compute_potency_and_safety_scores",
    "_constrained_non_dominated_sort",
    "_identify_pareto_knee_points",
    "_select_das_dennis_partitions",
    "build_cross_module_summary_df",
    "candidates_to_dataframe",
    "compute_mutations_list",
    "compute_positional_conservation_guide",
    "plot_infill_chemical_space_trajectory",
    "plot_map_elites_grid",
    "plot_mutation_alignment_matrix",
    "plot_nsga_convergence_history",
    "plot_pareto_front_tradeoff",
    "reinject_mutants_into_pool",
    "run_infill_mutator_nsga2",
    "run_physicochemical_intention_mutator",
]
