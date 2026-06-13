"""Normal GA runner entrypoint (execution flow only).

This file does not define problem data or GA hyperparameter values.
They are centralized in `calculate_nomalGA.problem`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calculate_nomalGA.normal_ga_sequence_solver import (
    result_to_dict,
    run_normal_ga_multi_restart,
)
from calculate_nomalGA.problem import (
    evaluate_problem_sequence_fitness,
    list_problem_names,
    load_problem,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run normal GA on a registered sequence-optimization problem.",
    )
    parser.add_argument(
        "--problem",
        choices=list_problem_names(),
        default="paper_table3_first10",
        help="Problem name registered in calculate_nomalGA.problem.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calculate_nomalGA/outputs/best_result.json",
        help="Output JSON path.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    problem = load_problem(args.problem)
    result = run_normal_ga_multi_restart(
        problem=problem,
        ga_cfg=problem.ga_config,
        eval_cfg=problem.eval_config,
        fitness_fn=evaluate_problem_sequence_fitness,
    )
    best = result.best_run

    print("=== Normal GA Sequence Optimization ===")
    print(f"Problem                     : {problem.name}")
    print(f"Service spacecraft count    : {problem.service_count}")
    print(f"Targets count               : {problem.targets_oe.shape[0]}")
    print(
        "GA Config                   : "
        f"pop={problem.ga_config.population_size}, "
        f"gen={problem.ga_config.generations}, "
        f"restarts={problem.ga_config.restarts}, "
        f"elite={problem.ga_config.elite_size}, "
        f"tournament={problem.ga_config.tournament_size}, "
        f"crossover={problem.ga_config.crossover_rate}, "
        f"mutation={problem.ga_config.mutation_rate}, "
        f"seed={problem.ga_config.seed}"
    )
    print(
        "Eval                        : "
        f"mode={problem.eval_config.propagation_mode}, "
        f"kphase={problem.eval_config.kphase}, "
        f"t_service={problem.eval_config.t_service}, "
        f"sequence_base={problem.eval_config.sequence_base}"
    )
    print(f"Best restart                : #{best.restart_index} (seed={best.seed})")
    print(f"Best generation             : {best.best_generation}")
    print(f"Best total dv               : {best.best_total_dv_kmps:.6f} km/s")
    print(f"Best total dv               : {best.best_total_dv_mps:.3f} m/s")
    print(f"Mission total time          : {best.best_total_time_s:.3f} s")
    print(f"Mission legs count          : {best.mission_legs_count}")
    print(f"Return leg dv               : {best.return_leg_dv_mps:.3f} m/s")
    print(f"Return leg time             : {best.return_leg_time_s:.3f} s")
    print(f"Best sequence (1-based)     : {best.best_sequence}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result_to_dict(result), f, indent=2, ensure_ascii=False)
    print(f"Saved JSON                  : {output_path}")


if __name__ == "__main__":
    main()

