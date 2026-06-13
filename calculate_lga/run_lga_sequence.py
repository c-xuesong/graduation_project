"""GA runner entrypoint (execution flow only).

This file does not define problem data.
Problem definitions are centralized in `calculate_lga.problem`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calculate_lga.lga_sequence_solver import (
    DEFAULT_CHECKPOINT,
    LGAConfig,
    result_to_dict,
    run_lga_multi_restart,
)
from calculate_lga.problem import (
    evaluate_problem_sequence_fitness,
    list_problem_names,
    load_problem,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LGA on a registered sequence-optimization problem.",
    )
    parser.add_argument(
        "--problem",
        choices=list_problem_names(),
        default="paper_table3_first10",
        help="Problem name registered in calculate_lga.problem.",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=64,
        help="LGA population size (default: 64).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=300,
        help="Number of generations per restart (default: 300).",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=3,
        help="Number of restarts (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (restart i uses seed+i).",
    )
    parser.add_argument(
        "--params-path",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"LGA checkpoint path (default: {DEFAULT_CHECKPOINT}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calculate_lga/outputs/best_result.json",
        help="Output JSON path (default: calculate_lga/outputs/best_result.json).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    problem = load_problem(args.problem)
    lga_cfg = LGAConfig(
        population_size=args.population_size,
        generations=args.generations,
        restarts=args.restarts,
        seed=args.seed,
        params_path=args.params_path,
    )

    result = run_lga_multi_restart(
        case=problem,
        lga_cfg=lga_cfg,
        eval_cfg=problem.eval_config,
        fitness_fn=evaluate_problem_sequence_fitness,##适应度计算，也就是燃料消耗
    )
    best = result.best_run

    print("=== LGA Sequence Optimization ===")
    print(f"Problem                     : {problem.name}")
    print(f"Service spacecraft count    : {problem.service_count}")
    print(f"Targets count               : {problem.targets_oe.shape[0]}")
    print(
        "Config                      : "
        f"pop={lga_cfg.population_size}, gen={lga_cfg.generations}, "
        f"restarts={lga_cfg.restarts}, seed={lga_cfg.seed}"
    )
    print(
        "Eval                        : "
        f"mode={problem.eval_config.propagation_mode}, "
        f"kphase={problem.eval_config.kphase}, "
        f"t_service={problem.eval_config.t_service}, "
        f"sequence_base={problem.eval_config.sequence_base}"
    )
    print(f"Best restart                : #{best.restart_index} (seed={best.seed})")
    print(f"Best total dv               : {best.best_total_dv_kmps:.6f} km/s")
    print(f"Best total dv               : {best.best_total_dv_mps:.3f} m/s")
    print(f"Mission total time          : {best.best_total_time_s:.3f} s")
    print(f"Mission legs count          : {best.mission_legs_count}")
    print(f"Return leg dv               : {best.return_leg_dv_mps:.3f} m/s")
    print(f"Return leg time             : {best.return_leg_time_s:.3f} s")
    print(f"Best sequence (1-based)     : {best.best_sequence}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = result_to_dict(result)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON                  : {output_path}")


if __name__ == "__main__":
    main()

