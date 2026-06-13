"""Rendezvous task distribution for meta-training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from train.config import TaskDistributionConfig


@dataclass(frozen=True)
class RendezvousTask:
    """One sampled rendezvous-sequence optimization task."""

    task_id: str
    service_oe: np.ndarray
    targets_oe: np.ndarray


def _build_table3_arrays() -> tuple[np.ndarray, np.ndarray]:
    service = np.array([42164.137, 0.0, 7.2, 144.0, 0.0, 144.0], dtype=float)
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
        targets[idx - 1] = [42164.137, 0.0, inc, raan, 0.0, ta]
    return service, targets


def _wrap_deg(angle_deg: np.ndarray) -> np.ndarray:
    return np.mod(angle_deg, 360.0)


def _sample_target_count(rng: np.random.Generator, cfg: TaskDistributionConfig) -> int:
    choices = np.asarray(cfg.target_choices, dtype=int)
    probs = np.asarray(cfg.target_choice_probs, dtype=float)
    probs = probs / probs.sum()
    return int(rng.choice(choices, p=probs))


def _perturb_targets(
    rng: np.random.Generator,
    targets_oe: np.ndarray,
    cfg: TaskDistributionConfig,
) -> np.ndarray:
    out = targets_oe.copy()
    n_targets = out.shape[0]

    inc_noise = rng.uniform(-cfg.inc_perturb_deg, cfg.inc_perturb_deg, size=n_targets)
    raan_noise = rng.uniform(-cfg.raan_perturb_deg, cfg.raan_perturb_deg, size=n_targets)
    ta_noise = rng.uniform(-cfg.ta_perturb_deg, cfg.ta_perturb_deg, size=n_targets)

    out[:, 2] = np.clip(out[:, 2] + inc_noise, 0.0, 90.0)
    out[:, 3] = _wrap_deg(out[:, 3] + raan_noise)
    out[:, 5] = _wrap_deg(out[:, 5] + ta_noise)
    return out


def sample_task_batch(
    rng: np.random.Generator,
    cfg: TaskDistributionConfig,
    batch_size: int,
    prefix: str = "train",
) -> list[RendezvousTask]:
    """Sample a batch of randomized rendezvous tasks."""
    if batch_size <= 0:
        raise ValueError("batch_size must be >= 1.")

    service, targets_all = _build_table3_arrays()
    tasks: list[RendezvousTask] = []
    for i in range(batch_size):
        n_targets = _sample_target_count(rng, cfg)
        targets = targets_all[:n_targets]
        perturbed = _perturb_targets(rng, targets, cfg)
        tasks.append(
            RendezvousTask(
                task_id=f"{prefix}_{i:04d}_n{n_targets}",
                service_oe=service.copy(),
                targets_oe=perturbed,
            )
        )
    return tasks


def build_validation_tasks(
    cfg: TaskDistributionConfig,
    count: int,
    seed: int,
) -> list[RendezvousTask]:
    """Build a fixed validation task set with deterministic seed."""
    if count <= 0:
        raise ValueError("count must be >= 1.")
    rng = np.random.default_rng(int(seed))
    return sample_task_batch(rng=rng, cfg=cfg, batch_size=count, prefix="val")


def summarize_target_counts(tasks: Iterable[RendezvousTask]) -> dict[int, int]:
    """Count tasks by number of targets for quick diagnostics."""
    stats: dict[int, int] = {}
    for task in tasks:
        n_targets = int(task.targets_oe.shape[0])
        stats[n_targets] = stats.get(n_targets, 0) + 1
    return stats

