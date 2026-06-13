"""CLI entrypoint for training LGA attention-network checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train.config import (
    InnerRolloutConfig,
    MetaESTrainConfig,
    MissionEvalConfig,
    TaskDistributionConfig,
)
from train.meta_es_trainer import train_meta_es


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LGA attention networks with outer-loop ES.")
    parser.add_argument("--variant", choices=["discrete", "continuous"], default="discrete")
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default="lga/algorithms/population_based/2023_04_lga_v4.pkl",
        help="Initial checkpoint path.",
    )
    parser.add_argument("--save-dir", type=str, default="train/outputs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--outer-iterations", type=int, default=200)
    parser.add_argument("--es-population", type=int, default=24)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--learning-rate", type=float, default=0.01)

    parser.add_argument("--tasks-per-iter", type=int, default=6)
    parser.add_argument("--validation-tasks", type=int, default=16)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=10)

    parser.add_argument("--inner-population-size", type=int, default=64)
    parser.add_argument("--inner-generations", type=int, default=60)
    parser.add_argument("--inner-restarts", type=int, default=1)

    parser.add_argument("--kphase", type=int, default=3)
    parser.add_argument("--t-service", type=float, default=0.0)
    parser.add_argument("--propagation-mode", choices=["two_body", "full_state"], default="two_body")
    parser.add_argument("--sequence-base", choices=["auto", "zero", "one"], default="one")

    parser.add_argument("--target-choices", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--target-choice-probs", type=float, nargs="+", default=[0.5, 0.5])
    parser.add_argument("--inc-perturb-deg", type=float, default=0.15)
    parser.add_argument("--raan-perturb-deg", type=float, default=1.5)
    parser.add_argument("--ta-perturb-deg", type=float, default=1.5)
    return parser


def _build_config(args: argparse.Namespace) -> MetaESTrainConfig:
    if len(args.target_choices) != len(args.target_choice_probs):
        raise ValueError("--target-choices and --target-choice-probs must have same length.")

    mission_eval = MissionEvalConfig(
        kphase=args.kphase,
        t_service=args.t_service,
        propagation_mode=args.propagation_mode,
        sequence_base=args.sequence_base,
    )
    inner_rollout = InnerRolloutConfig(
        population_size=args.inner_population_size,
        generations=args.inner_generations,
        restarts=args.inner_restarts,
    )
    task_dist = TaskDistributionConfig(
        target_choices=tuple(int(x) for x in args.target_choices),
        target_choice_probs=tuple(float(x) for x in args.target_choice_probs),
        inc_perturb_deg=float(args.inc_perturb_deg),
        raan_perturb_deg=float(args.raan_perturb_deg),
        ta_perturb_deg=float(args.ta_perturb_deg),
    )
    return MetaESTrainConfig(
        variant=args.variant,
        init_ckpt=args.init_ckpt,
        save_dir=args.save_dir,
        run_name=args.run_name,
        seed=args.seed,
        outer_iterations=args.outer_iterations,
        es_population=args.es_population,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        tasks_per_iteration=args.tasks_per_iter,
        validation_tasks=args.validation_tasks,
        validate_every=args.validate_every,
        checkpoint_every=args.checkpoint_every,
        mission_eval=mission_eval,
        inner_rollout=inner_rollout,
        task_distribution=task_dist,
    )


def main() -> None:
    args = build_parser().parse_args()
    cfg = _build_config(args)
    result = train_meta_es(cfg)

    print("=== Attention Meta-Training Completed ===")
    print(f"Run dir                  : {result.run_dir}")
    print(f"Variant                  : {cfg.variant}")
    print(f"Baseline val mean (m/s)  : {result.baseline_val_mean_mps:.6f}")
    print(f"Best val mean (m/s)      : {result.best_val_mean_mps:.6f}")
    print(f"Best iteration           : {result.best_iteration}")
    print(f"Best checkpoint          : {result.best_ckpt}")
    print(f"Last checkpoint          : {result.last_ckpt}")


if __name__ == "__main__":
    main()
