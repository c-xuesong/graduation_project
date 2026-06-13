"""Discrete-LGA solver for GEO rendezvous sequence planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from lga_discrete.algorithms.population_based.learned_ga import DiscreteLearnedGA
from tool_cal.sequence_mission import evaluate_sequence_total_dv


DEFAULT_CHECKPOINT = "lga/algorithms/population_based/2023_04_lga_v4.pkl"


PropagationMode = Literal["two_body", "full_state"]
SequenceBase = Literal["auto", "zero", "one"]
FitnessFn = Callable[[np.ndarray | jax.Array | list[int], object, object], float]


@dataclass(frozen=True)
class EvalConfig:
    """Mission evaluation configuration."""

    kphase: int = 3
    t_service: float = 0.0
    propagation_mode: PropagationMode = "two_body"
    sequence_base: SequenceBase = "one"


@dataclass(frozen=True)
class LGAConfig:
    """Discrete LGA optimization configuration."""

    population_size: int = 64
    generations: int = 300
    restarts: int = 3
    seed: int = 42
    params_path: str = DEFAULT_CHECKPOINT


@dataclass(frozen=True)
class LGAOnceResult:
    """Result of one discrete-LGA restart."""

    restart_index: int
    seed: int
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
class LGAMultiRestartResult:
    """Result summary across multiple restarts."""

    lga_config: LGAConfig
    eval_config: EvalConfig
    best_run: LGAOnceResult
    runs: list[LGAOnceResult]


def patch_legacy_jax_pickle() -> None:
    """Patch legacy checkpoint deserialization for newer JAX versions."""
    import jax._src.array as jax_array

    patched_flag = "_legacy_pickle_patch_applied"
    if getattr(jax_array, patched_flag, False):
        return

    original_fn = jax_array._reconstruct_array

    def _reconstruct_array_compat(fun, args, arr_state, aval_state):
        np_value = fun(*args)
        np_value.__setstate__(arr_state)
        jnp_value = jax.device_put(np_value)

        if isinstance(aval_state, dict):
            aval_state = dict(aval_state)
            aval_state.pop("named_shape", None)

        jnp_value.aval = jnp_value.aval.update(**aval_state)
        return jnp_value

    jax_array._legacy_pickle_patch_original = original_fn
    jax_array._reconstruct_array = _reconstruct_array_compat
    setattr(jax_array, patched_flag, True)


def normalize_sequence(
    sequence: np.ndarray | jax.Array | list[int],
    n_targets: int,
) -> list[int]:
    """Validate and normalize a 1-based target permutation."""
    seq = [int(x) for x in np.asarray(sequence).reshape(-1).tolist()]
    expected = list(range(1, n_targets + 1))
    if len(seq) != n_targets:
        raise ValueError(f"Expected sequence length {n_targets}, got {len(seq)}.")
    if sorted(seq) != expected:
        raise ValueError(f"Expected a 1-based permutation of {expected}, got {seq}.")
    return seq


def _evaluate_sequence(sequence: list[int], case, eval_cfg: EvalConfig):
    return evaluate_sequence_total_dv(
        case.service_oe,
        case.targets_oe,
        sequence,
        kphase=eval_cfg.kphase,
        t_service=eval_cfg.t_service,
        propagation_mode=eval_cfg.propagation_mode,
        sequence_base=eval_cfg.sequence_base,
    )


def evaluate_sequence_fitness(
    sequence: np.ndarray | jax.Array | list[int],
    case,
    eval_cfg: EvalConfig,
) -> float:
    """Evaluate a 1-based permutation by mission total delta-v (m/s)."""
    n_targets = int(np.asarray(case.targets_oe).shape[0])
    seq = normalize_sequence(sequence, n_targets=n_targets)
    mission = _evaluate_sequence(seq, case, eval_cfg)
    return float(mission.total_dv_mps)


def _batch_fitness(
    population: np.ndarray | jax.Array,
    case,
    eval_cfg: EvalConfig,
    fitness_fn: FitnessFn = evaluate_sequence_fitness,
) -> jax.Array:
    pop_np = np.asarray(population, dtype=np.int32)
    fit_np = np.empty((pop_np.shape[0],), dtype=np.float32)
    for i, candidate in enumerate(pop_np):
        fit_np[i] = fitness_fn(candidate, case, eval_cfg)
    return jnp.asarray(fit_np)


def _initial_population(
    key: jax.Array,
    population_size: int,
    n_targets: int,
) -> jax.Array:
    base = jnp.arange(1, n_targets + 1, dtype=jnp.int32)
    keys = jax.random.split(key, population_size)
    return jax.vmap(lambda k: jax.random.permutation(k, base))(keys)


def run_lga_once(
    case,
    restart_index: int,
    lga_cfg: LGAConfig,
    eval_cfg: EvalConfig,
    seed: int,
    fitness_fn: FitnessFn = evaluate_sequence_fitness,
) -> LGAOnceResult:
    patch_legacy_jax_pickle()

    n_targets = int(np.asarray(case.targets_oe).shape[0])
    if n_targets <= 0:
        raise ValueError("No targets found in case data.")

    solution_template = jnp.arange(1, n_targets + 1, dtype=jnp.int32)
    algo = DiscreteLearnedGA(
        population_size=lga_cfg.population_size,
        solution=solution_template,
        params_path=lga_cfg.params_path,
    )
    params = algo.default_params

    key = jax.random.PRNGKey(seed)
    key, init_pop_key, init_state_key = jax.random.split(key, 3)

    init_population = _initial_population(init_pop_key, algo.num_elites, n_targets)
    init_fitness = _batch_fitness(init_population, case, eval_cfg, fitness_fn=fitness_fn)
    state = algo.init(init_state_key, init_population, init_fitness, params)

    for _ in range(lga_cfg.generations):
        key, ask_key, tell_key = jax.random.split(key, 3)
        population, state = algo.ask(ask_key, state, params)
        fitness = _batch_fitness(population, case, eval_cfg, fitness_fn=fitness_fn)
        state, _ = algo.tell(tell_key, population, fitness, state, params)

    best_sequence = normalize_sequence(state.best_solution, n_targets=n_targets)
    mission = _evaluate_sequence(best_sequence, eval_cfg=eval_cfg, case=case)
    return_leg = mission.legs[-1]

    return LGAOnceResult(
        restart_index=int(restart_index),
        seed=int(seed),
        best_sequence=best_sequence,
        best_total_dv_mps=float(mission.total_dv_mps),
        best_total_dv_kmps=float(mission.total_dv_mps / 1000.0),
        best_total_time_s=float(mission.total_time_s),
        mission_legs_count=int(len(mission.legs)),
        return_leg_dv_mps=float(return_leg.dv_mps),
        return_leg_time_s=float(return_leg.leg_time_s),
        generations=int(lga_cfg.generations),
        population_size=int(lga_cfg.population_size),
    )


def run_lga_multi_restart(
    case,
    lga_cfg: LGAConfig,
    eval_cfg: EvalConfig,
    fitness_fn: FitnessFn = evaluate_sequence_fitness,
) -> LGAMultiRestartResult:
    """Run discrete LGA across multiple restarts and pick the global best."""
    if lga_cfg.restarts <= 0:
        raise ValueError("restarts must be >= 1.")
    if lga_cfg.population_size <= 0:
        raise ValueError("population_size must be >= 1.")
    if lga_cfg.generations < 0:
        raise ValueError("generations must be >= 0.")

    runs: list[LGAOnceResult] = []
    for restart_index in range(lga_cfg.restarts):
        run_seed = int(lga_cfg.seed + restart_index)
        run_result = run_lga_once(
            case=case,
            restart_index=restart_index,
            lga_cfg=lga_cfg,
            eval_cfg=eval_cfg,
            seed=run_seed,
            fitness_fn=fitness_fn,
        )
        runs.append(run_result)

    best_run = min(runs, key=lambda r: r.best_total_dv_mps)
    return LGAMultiRestartResult(
        lga_config=lga_cfg,
        eval_config=eval_cfg,
        best_run=best_run,
        runs=runs,
    )


def result_to_dict(result: LGAMultiRestartResult) -> dict:
    """Convert dataclass result to a JSON-serializable dict."""
    return asdict(result)

