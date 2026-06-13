"""Evaluate a trained checkpoint against baseline on fixed validation tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train.checkpoint_io import (
    assert_checkpoint_compatible,
    load_meta_params,
)
from train.config import InnerRolloutConfig, MissionEvalConfig, TaskDistributionConfig
from train.rollout_adapters import evaluate_meta_params_on_tasks, summarize_scores
from train.task_distribution import build_validation_tasks, summarize_target_counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate LGA attention checkpoint on fixed tasks.")
    parser.add_argument("--variant", choices=["discrete", "continuous"], default="discrete")
    parser.add_argument("--ckpt", type=str, required=True, help="Candidate checkpoint path.")
    parser.add_argument(
        "--baseline-ckpt",
        type=str,
        default="lga/algorithms/population_based/2023_04_lga_v4.pkl",
        help="Baseline checkpoint path for comparison.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-tasks", type=int, default=16)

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

    parser.add_argument("--output-json", type=str, default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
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

    baseline_params = load_meta_params(args.baseline_ckpt)
    candidate_params = load_meta_params(args.ckpt)
    assert_checkpoint_compatible(baseline_params, candidate_params)

    val_seed = int(args.seed + task_dist.validation_seed_offset)
    val_tasks = build_validation_tasks(task_dist, args.validation_tasks, val_seed)
    seed_base = int(args.seed + 900_000)

    baseline_scores = evaluate_meta_params_on_tasks(
        meta_params=baseline_params,
        tasks=val_tasks,
        variant=args.variant,
        inner_cfg=inner_rollout,
        eval_cfg=mission_eval,
        seed_base=seed_base,
    )
    candidate_scores = evaluate_meta_params_on_tasks(
        meta_params=candidate_params,
        tasks=val_tasks,
        variant=args.variant,
        inner_cfg=inner_rollout,
        eval_cfg=mission_eval,
        seed_base=seed_base,
    )

    baseline_summary = summarize_scores(baseline_scores)
    candidate_summary = summarize_scores(candidate_scores)
    delta_mean = float(candidate_summary["mean"] - baseline_summary["mean"])

    print("=== Checkpoint Evaluation ===")
    print(f"Variant                    : {args.variant}")
    print(f"Validation task count      : {len(val_tasks)}")
    print(f"Target count histogram     : {summarize_target_counts(val_tasks)}")
    print(f"Baseline ckpt              : {args.baseline_ckpt}")
    print(f"Candidate ckpt             : {args.ckpt}")
    print("Baseline (m/s):")
    print(
        f"  mean={baseline_summary['mean']:.6f}, std={baseline_summary['std']:.6f}, "
        f"best={baseline_summary['best']:.6f}, worst={baseline_summary['worst']:.6f}"
    )
    print("Candidate (m/s):")
    print(
        f"  mean={candidate_summary['mean']:.6f}, std={candidate_summary['std']:.6f}, "
        f"best={candidate_summary['best']:.6f}, worst={candidate_summary['worst']:.6f}"
    )
    print(f"Delta mean (candidate-baseline, m/s): {delta_mean:.6f}")

    payload = {
        "variant": args.variant,
        "validation_tasks": len(val_tasks),
        "target_count_hist": summarize_target_counts(val_tasks),
        "baseline_ckpt": args.baseline_ckpt,
        "candidate_ckpt": args.ckpt,
        "baseline_summary_mps": baseline_summary,
        "candidate_summary_mps": candidate_summary,
        "delta_mean_mps": delta_mean,
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved JSON                 : {out_path}")


if __name__ == "__main__":
    main()

