"""Normal GA solver for GEO rendezvous sequence planning.

This module does not change `tool_cal` and only consumes definitions from
`calculate_nomalGA.problem`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from calculate_nomalGA.problem import (
    FitnessFn,
    NormalGAConfig,
    ProblemEvalConfig,
    SequenceProblem,
    evaluate_problem_sequence_fitness,
)
from tool_cal.sequence_mission import evaluate_sequence_total_dv


@dataclass(frozen=True)
class NormalGAOnceResult:
    """Result of one normal-GA restart."""

    restart_index: int
    seed: int
    best_generation: int
    best_sequence: list[int]
    best_total_dv_mps: float
    best_total_dv_kmps: float
    best_total_time_s: float
    mission_legs_count: int
    return_leg_dv_mps: float
    return_leg_time_s: float
    generations: int
    population_size: int


@dataclass(frozen=True)
class NormalGAMultiRestartResult:
    """Result summary across multiple restarts."""

    ga_config: NormalGAConfig
    eval_config: ProblemEvalConfig
    best_run: NormalGAOnceResult
    runs: list[NormalGAOnceResult]


def _validate_ga_config(ga_cfg: NormalGAConfig) -> None:
    if ga_cfg.population_size < 2:
        raise ValueError("population_size must be >= 2.")
    if ga_cfg.generations < 0:
        raise ValueError("generations must be >= 0.")
    if ga_cfg.restarts < 1:
        raise ValueError("restarts must be >= 1.")
    if ga_cfg.elite_size < 1:
        raise ValueError("elite_size must be >= 1.")
    if ga_cfg.elite_size >= ga_cfg.population_size:
        raise ValueError("elite_size must be < population_size.")
    if ga_cfg.tournament_size < 2:
        raise ValueError("tournament_size must be >= 2.")
    if not (0.0 <= ga_cfg.crossover_rate <= 1.0):
        raise ValueError("crossover_rate must be in [0, 1].")
    if not (0.0 <= ga_cfg.mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in [0, 1].")


def _initial_population(rng: np.random.Generator, population_size: int, n_targets: int) -> np.ndarray:
    base = np.arange(1, n_targets + 1, dtype=np.int32)
    pop = np.empty((population_size, n_targets), dtype=np.int32)
    for i in range(population_size):
        pop[i] = rng.permutation(base)
    return pop


def _batch_fitness(
    population: np.ndarray,
    problem: SequenceProblem,
    eval_cfg: ProblemEvalConfig,
    fitness_fn: FitnessFn,
) -> np.ndarray:
    fit = np.empty((population.shape[0],), dtype=np.float64)
    for i, sequence in enumerate(population):
        fit[i] = float(fitness_fn(sequence, problem, eval_cfg))
    return fit


def _tournament_select_index(
    rng: np.random.Generator,
    fitness: np.ndarray,
    tournament_size: int,
) -> int:
    pop_size = int(fitness.shape[0])
    size = min(max(2, tournament_size), pop_size)
    contenders = rng.choice(pop_size, size=size, replace=False)
    winner_local_idx = int(np.argmin(fitness[contenders]))
    return int(contenders[winner_local_idx])


def _repair_permutation(candidate: np.ndarray, n_targets: int) -> np.ndarray:
    arr = np.asarray(candidate, dtype=np.int32).copy()
    missing = [x for x in range(1, n_targets + 1) if x not in arr]
    seen: set[int] = set()
    miss_ptr = 0
    for i, gene in enumerate(arr):
        gene_i = int(gene)
        if gene_i < 1 or gene_i > n_targets or gene_i in seen:
            arr[i] = int(missing[miss_ptr])
            miss_ptr += 1
        else:
            seen.add(gene_i)
    return arr


def _ox_child(parent_a: np.ndarray, parent_b: np.ndarray, start: int, end: int) -> np.ndarray:
    n_targets = int(parent_a.size)
    child = np.full((n_targets,), -1, dtype=np.int32)
    child[start : end + 1] = parent_a[start : end + 1]
    segment = set(int(x) for x in child[start : end + 1] if int(x) != -1)

    fill_values = [int(x) for x in parent_b if int(x) not in segment]
    pos = (end + 1) % n_targets
    for value in fill_values:
        child[pos] = value
        pos = (pos + 1) % n_targets
    return child


def _order_crossover(
    rng: np.random.Generator,
    parent1: np.ndarray,
    parent2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_targets = int(parent1.size)
    if n_targets < 2:
        return parent1.copy(), parent2.copy()
    cut1, cut2 = sorted(rng.choice(n_targets, size=2, replace=False).tolist())
    child1 = _ox_child(parent1, parent2, cut1, cut2)
    child2 = _ox_child(parent2, parent1, cut1, cut2)
    return child1, child2


def _swap_mutation(
    rng: np.random.Generator,
    candidate: np.ndarray,
    mutation_rate: float,
) -> np.ndarray:
    out = candidate.copy()
    n_targets = int(out.size)
    if n_targets < 2:
        return out
    if rng.random() < mutation_rate:
        i, j = rng.choice(n_targets, size=2, replace=False)
        out[i], out[j] = out[j], out[i]
    return out


def _evaluate_sequence(
    sequence: list[int],
    problem: SequenceProblem,
    eval_cfg: ProblemEvalConfig,
):
    return evaluate_sequence_total_dv(
        problem.service_oe,
        problem.targets_oe,
        sequence,
        kphase=eval_cfg.kphase,
        t_service=eval_cfg.t_service,
        propagation_mode=eval_cfg.propagation_mode,
        sequence_base=eval_cfg.sequence_base,
    )


def run_normal_ga_once(
    problem: SequenceProblem,
    restart_index: int,
    ga_cfg: NormalGAConfig,
    eval_cfg: ProblemEvalConfig,
    seed: int,
    fitness_fn: FitnessFn = evaluate_problem_sequence_fitness,
) -> NormalGAOnceResult:
    """Run one normal-GA restart and return the best mission result."""
    _validate_ga_config(ga_cfg)
    n_targets = int(problem.targets_oe.shape[0])
    if n_targets <= 0:
        raise ValueError("No targets found in problem definition.")

    rng = np.random.default_rng(seed)
    population = _initial_population(rng, ga_cfg.population_size, n_targets)
    fitness = _batch_fitness(population, problem, eval_cfg, fitness_fn)

    best_idx = int(np.argmin(fitness))
    best_fitness = float(fitness[best_idx])
    best_sequence = population[best_idx].astype(int).tolist()
    best_generation = 0

    for generation in range(1, ga_cfg.generations + 1):
        sorted_idx = np.argsort(fitness)
        elites = population[sorted_idx[: ga_cfg.elite_size]].copy()

        next_population: list[np.ndarray] = [elite.copy() for elite in elites]
        while len(next_population) < ga_cfg.population_size:
            p1_idx = _tournament_select_index(rng, fitness, ga_cfg.tournament_size)
            p2_idx = _tournament_select_index(rng, fitness, ga_cfg.tournament_size)
            parent1 = population[p1_idx]
            parent2 = population[p2_idx]

            if rng.random() < ga_cfg.crossover_rate:
                child1, child2 = _order_crossover(rng, parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            child1 = _swap_mutation(rng, child1, ga_cfg.mutation_rate)
            child2 = _swap_mutation(rng, child2, ga_cfg.mutation_rate)
            child1 = _repair_permutation(child1, n_targets)
            child2 = _repair_permutation(child2, n_targets)

            next_population.append(child1)
            if len(next_population) < ga_cfg.population_size:
                next_population.append(child2)

        population = np.asarray(next_population, dtype=np.int32)
        fitness = _batch_fitness(population, problem, eval_cfg, fitness_fn)

        gen_best_idx = int(np.argmin(fitness))
        gen_best_fit = float(fitness[gen_best_idx])
        if gen_best_fit < best_fitness:
            best_fitness = gen_best_fit
            best_sequence = population[gen_best_idx].astype(int).tolist()
            best_generation = generation

    mission = _evaluate_sequence(best_sequence, problem, eval_cfg)
    return_leg = mission.legs[-1]
    return NormalGAOnceResult(
        restart_index=int(restart_index),
        seed=int(seed),
        best_generation=int(best_generation),
        best_sequence=best_sequence,
        best_total_dv_mps=float(mission.total_dv_mps),
        best_total_dv_kmps=float(mission.total_dv_mps / 1000.0),
        best_total_time_s=float(mission.total_time_s),
        mission_legs_count=int(len(mission.legs)),
        return_leg_dv_mps=float(return_leg.dv_mps),
        return_leg_time_s=float(return_leg.leg_time_s),
        generations=int(ga_cfg.generations),
        population_size=int(ga_cfg.population_size),
    )


def run_normal_ga_multi_restart(
    problem: SequenceProblem,
    ga_cfg: NormalGAConfig | None = None,
    eval_cfg: ProblemEvalConfig | None = None,
    fitness_fn: FitnessFn = evaluate_problem_sequence_fitness,
) -> NormalGAMultiRestartResult:
    """Run normal GA across multiple restarts and pick the global best."""
    cfg_ga = ga_cfg if ga_cfg is not None else problem.ga_config
    cfg_eval = eval_cfg if eval_cfg is not None else problem.eval_config
    _validate_ga_config(cfg_ga)

    runs: list[NormalGAOnceResult] = []
    for restart_index in range(cfg_ga.restarts):
        run_seed = int(cfg_ga.seed + restart_index)
        run_result = run_normal_ga_once(
            problem=problem,
            restart_index=restart_index,
            ga_cfg=cfg_ga,
            eval_cfg=cfg_eval,
            seed=run_seed,
            fitness_fn=fitness_fn,
        )
        runs.append(run_result)

    best_run = min(runs, key=lambda r: r.best_total_dv_mps)
    return NormalGAMultiRestartResult(
        ga_config=cfg_ga,
        eval_config=cfg_eval,
        best_run=best_run,
        runs=runs,
    )


def result_to_dict(result: NormalGAMultiRestartResult) -> dict:
    """Convert dataclass result to a JSON-serializable dict."""
    return asdict(result)

