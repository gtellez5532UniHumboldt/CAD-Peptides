"""Paquete modular del Panel 4 (Mutador por intencionalidad, Motor B NSGA y visualizaciones)."""

from __future__ import annotations

from src.mutator.alphabet import (
    ALL_CANONICAL_AAS,
    CHEMICAL_ALPHABET_MODES,
    HAS_PYMOO,
    INTENTION_MODES,
    MOTOR_B_ALGORITHMS,
    OBJECTIVE_MODES,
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
    "ALL_CANONICAL_AAS",
    "CHEMICAL_ALPHABET_MODES",
    "HAS_PYMOO",
    "INTENTION_MODES",
    "MOTOR_B_ALGORITHMS",
    "OBJECTIVE_MODES",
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
