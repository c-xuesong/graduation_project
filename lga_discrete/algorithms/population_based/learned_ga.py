"""Discrete Learned Genetic Algorithm.

This variant keeps the learned sampling, selection, and mutation-strength
networks from the continuous LGA, but represents each individual directly as a
1-based integer permutation. The mutation strength only selects which discrete
operator to apply: swap, reverse, or move.
"""

from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import struct

from lga_discrete.core.fitness_shaping import identity_fitness_shaping_fn
from lga_discrete.types import Fitness, Population, PyTree, Solution

from lga_discrete.learned_evolution.les_tools import (
    FitnessFeatures,
    load_pkl_object,
)
from lga_discrete.learned_evolution.lga_tools import (
    MutationAttention,
    SamplingAttention,
    SelectionAttention,
    tanh_age,
)
from lga_discrete.base import update_best_solution_and_fitness
from lga_discrete.algorithms.population_based.base import (
    Params as BaseParams,
    PopulationBasedAlgorithm,
    State as BaseState,
    metrics_fn,
)


@struct.dataclass
class State(BaseState):
    population: jax.Array
    fitness: jax.Array
    std: jax.Array
    age: jax.Array
    std_C: jax.Array
    best_solution_shaped: Solution
    best_fitness_shaped: float


@struct.dataclass
class Params(BaseParams):
    std_init: float
    crossover_rate: float
    params: PyTree


class DiscreteLearnedGA(PopulationBasedAlgorithm):
    """Learned GA with direct integer-permutation individuals."""

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        params: PyTree | None = None,
        params_path: str | None = None,
        fitness_shaping_fn: Callable = identity_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)
        self.elite_ratio = 1.0

        self.fitness_features = FitnessFeatures(centered_rank=True, z_score=True)
        self.selection_layer = SelectionAttention(2, 16)
        self.sampling_layer = SamplingAttention(2, 16)
        self.mutation_layer = MutationAttention(2, 16)

        if params is not None:
            self.lga_params = params
        else:
            ckpt_path = params_path if params_path is not None else self._default_ckpt_path()
            self.lga_params = load_pkl_object(ckpt_path)

    def _default_ckpt_path(self) -> str:
        ckpt_fname = "2023_04_lga_v7.pkl" if self.num_dims > 50 else "2023_04_lga_v4.pkl"
        repo_root = Path(__file__).resolve().parents[3]
        return str(repo_root / "lga" / "algorithms" / "population_based" / ckpt_fname)

    @property
    def _default_params(self) -> Params:
        return Params(
            std_init=1.0,
            crossover_rate=0.0,
            params=self.lga_params,
        )

    def _init(self, key: jax.Array, params: Params) -> State:
        del key
        empty_solution = jnp.full((self.num_dims,), -1, dtype=jnp.int32)
        return State(
            population=jnp.full((self.num_elites, self.num_dims), -1, dtype=jnp.int32),
            fitness=jnp.full(self.num_elites, jnp.inf),
            std=params.std_init * jnp.ones((self.num_elites,)),
            age=jnp.zeros(self.num_elites),
            std_C=jnp.zeros((self.population_size,)),
            best_solution_shaped=empty_solution,
            best_fitness_shaped=jnp.inf,
            best_solution=empty_solution,
            best_fitness=jnp.inf,
            generation_counter=0,
        )

    def _ask(
        self,
        key: jax.Array,
        state: State,
        params: Params,
    ) -> tuple[Population, State]:
        key_idx, key_mutation = jax.random.split(key)

        age_features = tanh_age(state.age, state.generation_counter + 1e-8)
        F_E = self.fitness_features.apply(
            state.population, state.fitness, state.best_fitness_shaped
        )
        F_E = jnp.concatenate([F_E, age_features[..., None]], axis=-1)
        p = self.sampling_layer.apply(params.params["sampling"], F_E)
        idx = jax.random.choice(key_idx, self.num_elites, (self.population_size,), p=p)

        X_C = state.population[idx]
        f_C = state.fitness[idx]
        std_C = state.std[idx]

        F_C_tilde = self.fitness_features.apply(X_C, f_C, state.best_fitness_shaped)
        std_C = self.mutation_layer.apply(
            params.params["mutation"], std_C[..., None], F_C_tilde
        )
        std_C = jnp.squeeze(std_C, axis=-1)

        std_norm = self._normalize_std(std_C)
        keys = jax.random.split(key_mutation, self.population_size)
        x = jax.vmap(self._mutate_one, in_axes=(0, 0, 0))(keys, X_C, std_norm)
        return x.astype(jnp.int32), state.replace(std_C=std_C)

    def _tell(
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        fitness_all = jnp.concatenate([fitness, state.fitness])
        solution_all = jnp.concatenate([population, state.population])
        fitness_features = self.fitness_features.apply(
            solution_all, fitness_all, state.best_fitness_shaped
        )

        F_X = fitness_features[: self.population_size]
        F_E = fitness_features[self.population_size :]
        select = self.selection_layer.apply(params.params["selection"], key, F_X, F_E)
        keep_parent = jnp.sum(select, axis=-1) == 0

        population = select @ population + keep_parent[:, None] * state.population
        population = jnp.rint(population).astype(jnp.int32)
        fitness = select @ fitness + keep_parent * state.fitness
        std = select @ state.std_C[:, None] + keep_parent[:, None] * state.std[:, None]
        age = jnp.where(keep_parent, state.age + 1, 0)

        best_solution_shaped, best_fitness_shaped = update_best_solution_and_fitness(
            population, fitness, state.best_solution_shaped, state.best_fitness_shaped
        )

        return state.replace(
            population=population,
            fitness=fitness,
            std=jnp.squeeze(std, axis=-1),
            age=age,
            best_solution_shaped=best_solution_shaped,
            best_fitness_shaped=best_fitness_shaped,
        )

    def _normalize_std(self, std: jax.Array) -> jax.Array:
        std_min = jnp.nanmin(std)
        std_max = jnp.nanmax(std)
        denom = std_max - std_min
        return jnp.where(
            jnp.allclose(denom, 0.0),
            jnp.full_like(std, 0.5),
            (std - std_min) / denom,
        )

    def _mutate_one(
        self,
        key: jax.Array,
        candidate: jax.Array,
        std_norm: jax.Array,
    ) -> jax.Array:
        return jax.lax.cond(
            std_norm < 0.25,
            lambda args: self._swap_mutation(*args),
            lambda args: jax.lax.cond(
                std_norm > 0.75,
                lambda inner_args: self._reverse_mutation(*inner_args),
                lambda inner_args: self._move_mutation(*inner_args),
                args,
            ),
            (key, candidate),
        )

    def _two_positions(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        idx = jax.random.choice(key, self.num_dims, (2,), replace=False)
        return idx[0], idx[1]

    def _swap_mutation(self, key: jax.Array, candidate: jax.Array) -> jax.Array:
        i, j = self._two_positions(key)
        value_i = candidate[i]
        value_j = candidate[j]
        return candidate.at[i].set(value_j).at[j].set(value_i)

    def _reverse_mutation(self, key: jax.Array, candidate: jax.Array) -> jax.Array:
        i, j = self._two_positions(key)
        start = jnp.minimum(i, j)
        end = jnp.maximum(i, j)
        positions = jnp.arange(self.num_dims)
        take_idx = jnp.where(
            (positions >= start) & (positions <= end),
            start + end - positions,
            positions,
        )
        return candidate[take_idx]

    def _move_mutation(self, key: jax.Array, candidate: jax.Array) -> jax.Array:
        src, dst = self._two_positions(key)
        positions = jnp.arange(self.num_dims)

        src_before_dst = src < dst
        take_when_forward = jnp.where(
            (positions < src) | (positions > dst),
            positions,
            jnp.where(positions < dst, positions + 1, src),
        )
        take_when_backward = jnp.where(
            (positions < dst) | (positions > src),
            positions,
            jnp.where(positions == dst, src, positions - 1),
        )
        take_idx = jnp.where(src_before_dst, take_when_forward, take_when_backward)
        return candidate[take_idx]
