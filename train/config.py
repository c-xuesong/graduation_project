"""Configuration dataclasses for attention-network meta-training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


Variant = Literal["discrete", "continuous"]
PropagationMode = Literal["two_body", "full_state"]
SequenceBase = Literal["auto", "zero", "one"]


@dataclass(frozen=True)
class MissionEvalConfig:
    """Mission evaluation configuration used inside inner rollouts."""

    kphase: int = 3
    t_service: float = 0.0
    propagation_mode: PropagationMode = "two_body"
    sequence_base: SequenceBase = "one"


@dataclass(frozen=True)
class InnerRolloutConfig:
    """Inner LGA rollout budget for one task."""

    population_size: int = 64
    generations: int = 60
    restarts: int = 1


@dataclass(frozen=True)
class TaskDistributionConfig:
    """Task sampler settings for rendezvous-domain meta-training."""

    target_choices: tuple[int, ...] = (10, 20)
    target_choice_probs: tuple[float, ...] = (0.5, 0.5)
    inc_perturb_deg: float = 0.15
    raan_perturb_deg: float = 1.5
    ta_perturb_deg: float = 1.5
    validation_seed_offset: int = 10_000


@dataclass(frozen=True)
class MetaESTrainConfig:
    """OpenAI-ES style outer-loop meta-training configuration."""

    variant: Variant = "discrete"
    init_ckpt: str = "lga/algorithms/population_based/2023_04_lga_v4.pkl"
    save_dir: str = "train/outputs"
    run_name: str = ""
    seed: int = 42

    outer_iterations: int = 200
    es_population: int = 24
    sigma: float = 0.02
    learning_rate: float = 0.01

    tasks_per_iteration: int = 6
    validation_tasks: int = 16
    validate_every: int = 5
    checkpoint_every: int = 10

    mission_eval: MissionEvalConfig = field(default_factory=MissionEvalConfig)
    inner_rollout: InnerRolloutConfig = field(default_factory=InnerRolloutConfig)
    task_distribution: TaskDistributionConfig = field(default_factory=TaskDistributionConfig)


def to_serializable_dict(cfg: MetaESTrainConfig) -> dict:
    """Convert config dataclass to a JSON-serializable dictionary."""
    return asdict(cfg)


def resolve_output_dir(cfg: MetaESTrainConfig) -> Path:
    """Return run output directory based on save_dir and run_name."""
    base = Path(cfg.save_dir)
    if cfg.run_name.strip():
        return base / cfg.run_name.strip()
    return base

