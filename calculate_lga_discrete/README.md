# Discrete LGA Solver for Rendezvous Sequence

This folder mirrors `calculate_lga`, but each optimizer individual is a direct
1-based integer permutation instead of a continuous random-key vector.

## What It Does

- Uses `lga_discrete.algorithms.population_based.learned_ga.DiscreteLearnedGA`.
- Keeps learned sampling, selection, and mutation-strength networks.
- Replaces Gaussian mutation with one discrete operator selected by normalized
  mutation strength:
  - `< 0.25`: swap two positions.
  - `> 0.75`: reverse a random segment.
  - otherwise: move one node to another position.
- Evaluates each integer sequence with `evaluate_sequence_total_dv(...).total_dv_mps`.

## Run

```powershell
.\.venv\Scripts\python.exe calculate_lga_discrete/run_lga_sequence.py
```

Smoke run:

```powershell
.\.venv\Scripts\python.exe calculate_lga_discrete/run_lga_sequence.py --population-size 8 --generations 2 --restarts 1
```
