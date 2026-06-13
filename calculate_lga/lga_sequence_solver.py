"""LGA-based solver for GEO rendezvous sequence planning.

This module intentionally wraps existing tools without modifying:
- `lga` (optimizer implementation)
- `tool_cal` (mission delta-v evaluation)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from lga.algorithms.population_based.learned_ga import LearnedGA
from tool_cal.sequence_mission import evaluate_sequence_total_dv


DEFAULT_CHECKPOINT = "lga/algorithms/population_based/2023_04_lga_v4.pkl"


PropagationMode = Literal["two_body", "full_state"]
SequenceBase = Literal["auto", "zero", "one"]
FitnessFn = Callable[[np.ndarray | jax.Array | list[float], object, object], float]


@dataclass(frozen=True)
class EvalConfig:
    """Mission evaluation configuration."""

    kphase: int = 3
    t_service: float = 0.0
    propagation_mode: PropagationMode = "two_body"
    sequence_base: SequenceBase = "one"


@dataclass(frozen=True)
class LGAConfig:
    """LGA optimization configuration."""

    population_size: int = 64
    generations: int = 300
    restarts: int = 3
    seed: int = 42
    params_path: str = DEFAULT_CHECKPOINT ##网络参数


@dataclass(frozen=True)
class LGAOnceResult:
    """Result of one LGA restart."""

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
    """为旧版检查点文件修补 JAX 的 pickle 反序列化逻辑。
部分早期保存的检查点在 aval_state 中包含 named_shape 字段，而新版 JAX 中的 ShapedArray 已
不再接受该参数。此补丁会在运行时重建数组的过程中，自动移除这个无效键值。
    """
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


def decode_vector_to_sequence(
    x: np.ndarray | jax.Array | list[float],
    n_targets: int,
) -> list[int]:
    """Decode a continuous vector to a 1-based rendezvous permutation.

    A stable mergesort is used for deterministic tie handling.
    """
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size != n_targets:
        raise ValueError(
            f"Solution vector size mismatch: expected {n_targets}, got {arr.size}."
        )

    order = np.argsort(arr, kind="mergesort")
    return (order + 1).astype(int).tolist()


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
    x: np.ndarray | jax.Array | list[float],
    case,
    eval_cfg: EvalConfig,
) -> float:
    """Evaluate a candidate vector by mission total delta-v (m/s)."""
    n_targets = int(np.asarray(case.targets_oe).shape[0])
    sequence = decode_vector_to_sequence(x, n_targets=n_targets)
    mission = _evaluate_sequence(sequence, case, eval_cfg)
    return float(mission.total_dv_mps)


def _batch_fitness(
    population: np.ndarray | jax.Array,
    case,
    eval_cfg: EvalConfig,
    fitness_fn: FitnessFn = evaluate_sequence_fitness,
) -> jax.Array:
    pop_np = np.asarray(population, dtype=float)
    fit_np = np.empty((pop_np.shape[0],), dtype=np.float32)
    for i, candidate in enumerate(pop_np):
        fit_np[i] = fitness_fn(candidate, case, eval_cfg)
    return jnp.asarray(fit_np)


def run_lga_once(
    case,##任务案例
    restart_index: int,##重启次数
    lga_cfg: LGAConfig,##遗传算法配置
    eval_cfg: EvalConfig,##评估函数配置
    seed: int,
    fitness_fn: FitnessFn = evaluate_sequence_fitness,
) -> LGAOnceResult:
    # 功能：运行一次 LGA 重启，返回最优任务结果
    # 一次 = 初始化种群 → 进化 N 代 → 选出最优解 → 评估最优解 → 返回结果
    patch_legacy_jax_pickle()

    n_targets = int(np.asarray(case.targets_oe).shape[0])##目标数量
    if n_targets <= 0:
        raise ValueError("No targets found in case data.")

    # ===================== 2. 创建解的模板 =====================
    solution_template = jnp.zeros((n_targets,), dtype=jnp.float32)##遗传算法解模板

    # ===================== 3. 初始化遗传算法 =====================
    algo = LearnedGA(
        population_size=lga_cfg.population_size,
        solution=solution_template,
        params_path=lga_cfg.params_path,#训练的模型权重
    )
    params = algo.default_params # 加载算法默认超参数：突变率、交叉率、选择策略等
    # ===================== 4. JAX 随机数初始化 =====================
    key = jax.random.PRNGKey(seed)
    key, init_pop_key, init_state_key = jax.random.split(key, 3)
     # 把随机种子分成 3 份，分别给：
    # 1. 初始化种群
    # 2. 初始化算法状态
    # 3. 后续迭代使用
    # 避免随机数冲突


     # ===================== 5. 初始化初代种群 =====================
    init_population = jax.random.normal(
        init_pop_key, (algo.num_elites, n_targets), dtype=jnp.float32
    ) # 生成初始种群：
    # 正态分布随机数 → 形状 = (精英数量, 目标数量)
    # 每一行 = 一个“解”（访问顺序/权重向量）
    init_fitness = _batch_fitness(init_population, case, eval_cfg, fitness_fn=fitness_fn)#计算初代燃耗
    state = algo.init(init_state_key, init_population, init_fitness, params)
# 记录当前最优解、种群信息、进化轮次、精英个体等

 # ===================== 6. 核心：进化迭代（遗传算法主循环） =====================
 ##遵循： ask->计算适应度->tell机制
    for _ in range(lga_cfg.generations):
        key, ask_key, tell_key = jax.random.split(key, 3)#随机键
        population, state = algo.ask(ask_key, state, params)
        # ask = 算法“要”新的种群
        # 内部操作：采样、交叉、突变 → 生成新一代解
        fitness = _batch_fitness(population, case, eval_cfg, fitness_fn=fitness_fn)
        # 评估新一代所有解的适应度
        state, _ = algo.tell(tell_key, population, fitness, state, params)
        # tell = 把新种群和分数“告诉”算法
        # 内部操作：选择操作，更新最优解、更新精英池、更新进化状态

    # ===================== 7. 进化结束，取出最优解 =====================
    best_vector = np.asarray(state.best_solution)
    if np.isnan(best_vector).any():
        best_idx = int(np.argmin(np.asarray(init_fitness)))
        best_vector = np.asarray(init_population[best_idx])

    # ===================== 8. 解码：把算法向量 → 真实任务序列 =====================
    best_sequence = decode_vector_to_sequence(best_vector, n_targets=n_targets)
    mission = _evaluate_sequence(best_sequence, case, eval_cfg)
    # 完整仿真这个最优访问顺序的任务：
    # 计算总燃料消耗、总时间、每一段轨道机动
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
    """Run LGA across multiple restarts and pick the global best."""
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
