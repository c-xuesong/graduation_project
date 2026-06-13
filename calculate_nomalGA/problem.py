"""Problem and hyperparameter definitions for normal GA sequence optimization.

This module centralizes:
- Service/target orbital-element definitions
- Mission evaluation settings
- Normal-GA hyperparameters
- Fitness function declaration/implementation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from tool_cal.sequence_mission import evaluate_sequence_total_dv

PropagationMode = Literal["two_body", "full_state"]
SequenceBase = Literal["auto", "zero", "one"]


@dataclass(frozen=True)
class ProblemEvalConfig:
    """Mission evaluator settings bound to a problem."""

    kphase: int = 3
    t_service: float = 0.0
    propagation_mode: PropagationMode = "two_body"
    sequence_base: SequenceBase = "one"


@dataclass(frozen=True)
class NormalGAConfig:
    """Normal-GA hyperparameters."""

    population_size: int = 64
    generations: int = 300
    restarts: int = 3
    elite_size: int = 4
    tournament_size: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    seed: int = 42


@dataclass(frozen=True)
class SequenceProblem:
    """Container of optimization problem + default GA settings."""

    name: str
    service_count: int
    service_oe: np.ndarray
    targets_oe: np.ndarray
    eval_config: ProblemEvalConfig
    ga_config: NormalGAConfig


def _normalize_sequence(
    sequence: np.ndarray | list[int] | tuple[int, ...],
    n_targets: int,
) -> list[int]:
    seq = [int(x) for x in np.asarray(sequence).reshape(-1).tolist()]
    if len(seq) != n_targets:
        raise ValueError(f"Expected sequence length {n_targets}, got {len(seq)}.")
    if len(set(seq)) != n_targets:
        raise ValueError("Sequence has duplicate target ids.")
    if not all(1 <= x <= n_targets for x in seq):
        raise ValueError(f"Sequence ids must be in 1..{n_targets}.")
    return seq


def evaluate_problem_sequence_fitness(
    sequence: np.ndarray | list[int] | tuple[int, ...],
    problem: SequenceProblem,
    eval_cfg: ProblemEvalConfig | None = None,
) -> float:
    """Fitness function (m/s): minimize total mission delta-v."""
    cfg = eval_cfg if eval_cfg is not None else problem.eval_config
    n_targets = int(problem.targets_oe.shape[0])
    seq = _normalize_sequence(sequence, n_targets)
    mission = evaluate_sequence_total_dv(
        problem.service_oe,
        problem.targets_oe,
        seq,
        kphase=cfg.kphase,
        t_service=cfg.t_service,
        propagation_mode=cfg.propagation_mode,
        sequence_base=cfg.sequence_base,
    )
    return float(mission.total_dv_mps)


def _build_table3_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Build Table-III service + 20-target arrays."""
    service = np.array([7178.137, 0.0, 7.2/5, 144.0, 0.0, 144.0], dtype=float)
    table3 = {
        1: (12.3498, 141.4080, 339.1200),
        2: (3.0078, 251.3520, 14.4000),
        3: (11.9862, 280.6920, 355.6080),
        4: (4.8420, 136.8720, 68.2920),
        5: (14.4018, 291.7080, 7.7040),
        6: (15.1470, 154.9440, 337.3920),
        7: (4.1670, 82.3320, 77.6160),
        8: (9.7254, 30.0240, 225.4320),
        9: (0.0864, 42.0120, 12.8880),
        10: (14.5800, 85.5000, 89.5320),
        11: (9.0162, 77.1480, 307.0800),
        12: (12.2994, 289.8000, 211.6080),
        13: (7.8966, 82.1520, 246.8160),
        14: (2.2014, 168.1200, 151.6680),
        15: (5.8050, 65.1960, 300.3480),
        16: (3.9312, 75.7080, 269.6400),
        17: (3.6108, 347.5080, 188.6040),
        18: (12.6612, 186.6960, 299.4480),
        19: (15.5610, 81.9720, 57.4920),
        20: (4.8060, 157.0680, 283.1400),
    }
    targets = np.zeros((20, 6), dtype=float)
    for idx in range(1, 21):
        inc, raan, ta = table3[idx]
        targets[idx - 1] = [7178.137, 0.0, inc/5, raan, 0.0, ta]
    return service, targets


def build_paper_table3_problem(
    num_targets: int = 10,
    *,
    eval_config: ProblemEvalConfig | None = None,
    ga_config: NormalGAConfig | None = None,
    name: str | None = None,
) -> SequenceProblem:
    """Build paper Table-III sequence problem (first N targets)."""
    service, targets_all = _build_table3_arrays()
    if num_targets <= 0 or num_targets > int(targets_all.shape[0]):
        raise ValueError(f"num_targets must be in [1, {targets_all.shape[0]}], got {num_targets}.")

    cfg_eval = eval_config if eval_config is not None else ProblemEvalConfig()
    cfg_ga = ga_config if ga_config is not None else NormalGAConfig()
    problem_name = name if name is not None else f"paper_table3_first{num_targets}"
    return SequenceProblem(
        name=problem_name,
        service_count=1,
        service_oe=service.copy(),
        targets_oe=targets_all[:num_targets].copy(),
        eval_config=cfg_eval,
        ga_config=cfg_ga,
    )


def list_problem_names() -> list[str]:
    """Available registered problem names."""
    return [
        "paper_table3_first10",
        "paper_table3_first20",
    ]


def load_problem(name: str) -> SequenceProblem:
    """Load a registered problem with default eval + GA hyperparameters."""
    if name == "paper_table3_first10":
        return build_paper_table3_problem(num_targets=10, name=name)
    if name == "paper_table3_first20":
        return build_paper_table3_problem(num_targets=20, name=name)
    raise ValueError(f"Unknown problem name: {name}")


FitnessFn = Callable[[np.ndarray | list[int] | tuple[int, ...], SequenceProblem, ProblemEvalConfig | None], float]

