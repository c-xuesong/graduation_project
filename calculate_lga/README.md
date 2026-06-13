# LGA Solver for Paper-Case Rendezvous Sequence

This folder adds a wrapper layer only. It does not modify source code in:
- `lga`
- `tool_cal`

## What It Does
- Loads service spacecraft + paper targets from `tool_cal.test_paper_repro.build_paper_table3_case()`.
- By default, uses only the first 10 targets (`--num-targets 10`) for debugging.
- Uses `lga.algorithms.population_based.learned_ga.LearnedGA` for sequence search.
- Represents each individual as a length-N continuous vector and decodes with stable `argsort` to a 1-based sequence.
- Uses `evaluate_sequence_total_dv(...).total_dv_mps` as fitness (includes final return-to-origin leg).

## Files
- `calculate_lga/lga_sequence_solver.py`
  - `patch_legacy_jax_pickle()`: runtime compatibility patch for legacy checkpoint deserialization (`named_shape`).
  - `decode_vector_to_sequence(...)`: vector -> 1-based permutation.
  - `evaluate_sequence_fitness(...)`: mission total delta-v in m/s.
  - `run_lga_once(...)`: one restart of LGA.
  - `run_lga_multi_restart(...)`: multi-restart run and best-result aggregation.
- `calculate_lga/run_lga_sequence.py`
  - CLI entry point. Prints best result and writes JSON.

## Defaults
- Checkpoint: `lga/algorithms/population_based/2023_04_lga_v4.pkl`
- LGA: `population_size=64`, `generations=300`, `restarts=3`, `seed=42`
- Targets subset: `num_targets=10` (first 10 targets)
- Evaluator: `propagation_mode=two_body`, `kphase=3`, `t_service=0.0`, `sequence_base=one`

## Run
From project root:

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py
```

Default output JSON:

`calculate_lga/outputs/best_result.json`

## Useful Commands
Smoke run:

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py --population-size 16 --generations 3 --restarts 1
```

Run on all 20 targets:

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py --num-targets 20
```

Higher-fidelity propagation check (slower):

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py --propagation-mode full_state
```

## Checkpoint Compatibility Note
Current `v4/v7` checkpoint files contain legacy JAX serialized state including `named_shape`.
`patch_legacy_jax_pickle()` applies a runtime monkey patch to load them safely without changing `lga` source code.
