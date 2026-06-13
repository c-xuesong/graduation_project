"""Inner-rollout adapters for continuous/discrete LGA variants."""

from __future__ import annotations

from typing import Any, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from lga.algorithms.population_based.learned_ga import LearnedGA
from lga_discrete.algorithms.population_based.learned_ga import DiscreteLearnedGA
from tool_cal.sequence_mission import evaluate_sequence_total_dv

from train.config import InnerRolloutConfig, MissionEvalConfig, Variant
from train.task_distribution import RendezvousTask


def _validate_sequence(sequence: np.ndarray | list[int], n_targets: int) -> list[int]:
    seq = [int(x) for x in np.asarray(sequence).reshape(-1).tolist()]
    expected = list(range(1, n_targets + 1))
    if len(seq) != n_targets:
        raise ValueError(f"Expected sequence length {n_targets}, got {len(seq)}.")
    if sorted(seq) != expected:
        raise ValueError(f"Expected 1-based permutation of {expected}, got {seq}.")
    return seq


def _decode_continuous_to_sequence(x: np.ndarray | jax.Array, n_targets: int) -> list[int]:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size != n_targets:
        raise ValueError(f"Expected vector size {n_targets}, got {arr.size}.")
    order = np.argsort(arr, kind="mergesort")
    return (order + 1).astype(int).tolist()


def _mission_total_dv(
    task: RendezvousTask,
    sequence: list[int],
    eval_cfg: MissionEvalConfig,
) -> float:
    mission = evaluate_sequence_total_dv(
        task.service_oe,
        task.targets_oe,
        sequence,
        kphase=eval_cfg.kphase,
        t_service=eval_cfg.t_service,
        propagation_mode=eval_cfg.propagation_mode,
        sequence_base=eval_cfg.sequence_base,
    )
    return float(mission.total_dv_mps)


def _discrete_batch_fitness(
    population: np.ndarray | jax.Array,
    task: RendezvousTask,
    eval_cfg: MissionEvalConfig,
) -> jax.Array:
    pop_np = np.asarray(population, dtype=np.int32)
    fit = np.empty((pop_np.shape[0],), dtype=np.float32)
    n_targets = int(task.targets_oe.shape[0])
    for i, seq in enumerate(pop_np):
        sequence = _validate_sequence(seq, n_targets=n_targets)
        fit[i] = _mission_total_dv(task, sequence, eval_cfg)
    return jnp.asarray(fit)


def _continuous_batch_fitness(
    population: np.ndarray | jax.Array,
    task: RendezvousTask,
    eval_cfg: MissionEvalConfig,
) -> jax.Array:
    pop_np = np.asarray(population, dtype=float)
    fit = np.empty((pop_np.shape[0],), dtype=np.float32)
    n_targets = int(task.targets_oe.shape[0])
    for i, candidate in enumerate(pop_np):
        sequence = _decode_continuous_to_sequence(candidate, n_targets=n_targets)
        fit[i] = _mission_total_dv(task, sequence, eval_cfg)
    return jnp.asarray(fit)


def _initial_discrete_population(
    key: jax.Array,
    population_size: int,
    n_targets: int,
) -> jax.Array:
    base = jnp.arange(1, n_targets + 1, dtype=jnp.int32)
    keys = jax.random.split(key, population_size)
    return jax.vmap(lambda k: jax.random.permutation(k, base))(keys)


def _run_discrete_once(
    meta_params: Any,
    task: RendezvousTask,
    inner_cfg: InnerRolloutConfig,
    eval_cfg: MissionEvalConfig,
    seed: int,
) -> float:
    n_targets = int(task.targets_oe.shape[0])
    solution_template = jnp.arange(1, n_targets + 1, dtype=jnp.int32)
    algo = DiscreteLearnedGA(
        population_size=inner_cfg.population_size,
        solution=solution_template,
        params=meta_params,
    )
    params = algo.default_params

    key = jax.random.PRNGKey(seed)
    key, init_pop_key, init_state_key = jax.random.split(key, 3)
    init_pop = _initial_discrete_population(init_pop_key, algo.num_elites, n_targets)
    init_fit = _discrete_batch_fitness(init_pop, task, eval_cfg)
    state = algo.init(init_state_key, init_pop, init_fit, params)

    for _ in range(inner_cfg.generations):
        key, ask_key, tell_key = jax.random.split(key, 3)
        pop, state = algo.ask(ask_key, state, params)
        fit = _discrete_batch_fitness(pop, task, eval_cfg)
        state, _ = algo.tell(tell_key, pop, fit, state, params)

    best_sequence = _validate_sequence(state.best_solution, n_targets=n_targets)
    return _mission_total_dv(task, best_sequence, eval_cfg)


def _run_continuous_once(
    meta_params: Any,
    task: RendezvousTask,
    inner_cfg: InnerRolloutConfig,
    eval_cfg: MissionEvalConfig,
    seed: int,
) -> float:
    n_targets = int(task.targets_oe.shape[0])
    solution_template = jnp.zeros((n_targets,), dtype=jnp.float32)
    algo = LearnedGA(
        population_size=inner_cfg.population_size,
        solution=solution_template,
        params=meta_params,
    )
    params = algo.default_params

    key = jax.random.PRNGKey(seed)
    key, init_pop_key, init_state_key = jax.random.split(key, 3)
    init_pop = jax.random.normal(init_pop_key, (algo.num_elites, n_targets), dtype=jnp.float32)
    init_fit = _continuous_batch_fitness(init_pop, task, eval_cfg)
    state = algo.init(init_state_key, init_pop, init_fit, params)

    for _ in range(inner_cfg.generations):
        key, ask_key, tell_key = jax.random.split(key, 3)
        pop, state = algo.ask(ask_key, state, params)
        fit = _continuous_batch_fitness(pop, task, eval_cfg)
        state, _ = algo.tell(tell_key, pop, fit, state, params)

    best_vector = np.asarray(state.best_solution)
    if np.isnan(best_vector).any():
        best_idx = int(np.argmin(np.asarray(init_fit)))
        best_vector = np.asarray(init_pop[best_idx])
    best_sequence = _decode_continuous_to_sequence(best_vector, n_targets=n_targets)
    return _mission_total_dv(task, best_sequence, eval_cfg)


def run_inner_rollout(
    meta_params: Any,
    task: RendezvousTask,
    variant: Variant,
    inner_cfg: InnerRolloutConfig,
    eval_cfg: MissionEvalConfig,
    seed: int,
) -> float:
    """Run inner LGA rollouts and return best mission total dv (m/s)."""
    if inner_cfg.population_size <= 0:
        raise ValueError("inner_cfg.population_size must be >= 1.")
    if inner_cfg.generations < 0:
        raise ValueError("inner_cfg.generations must be >= 0.")
    if inner_cfg.restarts <= 0:
        raise ValueError("inner_cfg.restarts must be >= 1.")

    best_score = float("inf")
    for restart_idx in range(inner_cfg.restarts):
        run_seed = int(seed + restart_idx)
        if variant == "discrete":
            score = _run_discrete_once(meta_params, task, inner_cfg, eval_cfg, run_seed)
        elif variant == "continuous":
            score = _run_continuous_once(meta_params, task, inner_cfg, eval_cfg, run_seed)
        else:
            raise ValueError(f"Unknown variant: {variant}")
        if score < best_score:
            best_score = score
    return float(best_score)


def evaluate_meta_params_on_tasks(
    meta_params: Any,
    tasks: Iterable[RendezvousTask],
    variant: Variant,
    inner_cfg: InnerRolloutConfig,
    eval_cfg: MissionEvalConfig,
    seed_base: int,
) -> list[float]:
    """Evaluate one checkpoint on a task list and return per-task scores (m/s)."""
    scores: list[float] = []
    for i, task in enumerate(tasks):
        score = run_inner_rollout(
            meta_params=meta_params,
            task=task,
            variant=variant,
            inner_cfg=inner_cfg,
            eval_cfg=eval_cfg,
            seed=int(seed_base + i),
        )
        scores.append(float(score))
    return scores


def summarize_scores(scores: np.ndarray | list[float]) -> dict:
    """Return scalar summary statistics for score arrays."""
    arr = np.asarray(scores, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("scores must not be empty.")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "best": float(np.min(arr)),
        "worst": float(np.max(arr)),
        "count": int(arr.size),
    }

