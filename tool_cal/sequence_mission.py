"""Mission-level sequence evaluator built on the five orbital utility functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

try:
    from .cal_pos_real import cal_pos_real
    from .noncoplanar_transfer import noncoplanar_transfer
    from .state_rv_2_orbit_element import state_rv_2_orbit_element
    from .two_body_orbit import two_body_orbit
except ImportError:
    from cal_pos_real import cal_pos_real
    from noncoplanar_transfer import noncoplanar_transfer
    from state_rv_2_orbit_element import state_rv_2_orbit_element
    from two_body_orbit import two_body_orbit


PropagationMode = Literal["two_body", "full_state"]
SequenceBase = Literal["auto", "zero", "one"]


@dataclass(frozen=True)
class LegResult:
    target_id: int | str
    dv_mps: float
    t_wait_s: float
    t_phase_s: float
    t_service_s: float
    leg_time_s: float
    epoch_start_s: float
    epoch_end_s: float


@dataclass(frozen=True)
class MissionResult:
    total_dv_mps: float
    total_time_s: float
    legs: list[LegResult]
    final_service_oe: np.ndarray


def _as_oe(oe: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(oe, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError("Each orbit element set must have 6 values: [a, e, i, RAAN, omega, TA].")
    return arr.copy()


def _normalize_sequence(
    sequence: list[int] | tuple[int, ...] | np.ndarray,
    n_targets: int,
    sequence_base: SequenceBase,
) -> list[tuple[int, int]]:
    seq = [int(x) for x in list(sequence)]
    if not seq:
        raise ValueError("sequence must not be empty.")
    if len(set(seq)) != len(seq):
        raise ValueError("sequence contains duplicate target ids.")

    if sequence_base == "zero":
        if not all(0 <= x < n_targets for x in seq):
            raise ValueError(f"sequence_base='zero' requires ids in 0..{n_targets - 1}.")
        return [(x, x) for x in seq]
    if sequence_base == "one":
        if not all(1 <= x <= n_targets for x in seq):
            raise ValueError(f"sequence_base='one' requires ids in 1..{n_targets}.")
        return [(x, x - 1) for x in seq]

    # Auto mode:
    # - if any id is 0, treat as 0-based
    # - otherwise if all ids are in 1..n_targets, treat as 1-based
    # This prevents silently shifting paper-style sequences.
    if any(x == 0 for x in seq):
        if not all(0 <= x < n_targets for x in seq):
            raise ValueError("sequence has mixed/out-of-range ids for 0-based mode.")
        return [(x, x) for x in seq]
    if all(1 <= x <= n_targets for x in seq):
        return [(x, x - 1) for x in seq]
    if all(0 <= x < n_targets for x in seq):
        return [(x, x) for x in seq]
    raise ValueError(
        f"sequence ids are out of range. Use 0..{n_targets - 1} (0-based) or 1..{n_targets} (1-based)."
    )


def _propagate_oe(
    oe: np.ndarray,
    dt_s: float,
    mode: PropagationMode,
) -> np.ndarray:
    if dt_s == 0.0:
        return oe.copy()

    if mode == "two_body":
        oe_new, _ = two_body_orbit(oe, dt_s)
        return oe_new
    if mode == "full_state":
        r_vec, v_vec = cal_pos_real(oe, dt_s)
        return state_rv_2_orbit_element(r_vec, v_vec)
    raise ValueError("propagation_mode must be 'two_body' or 'full_state'.")


def _build_leg(
    target_id: int | str,
    target_oe: np.ndarray,
    service_oe: np.ndarray,
    epoch_start_s: float,
    t_service_s: float,
    kphase: int,
) -> tuple[LegResult, float]:
    _, _, _, _, _, t1, t2, total_dv, _ = noncoplanar_transfer(
        target_oe, service_oe, t0=0.0, kphase=kphase
    )

    t_wait = float(t1)
    t_phase = float(t2 - t1)
    if t_phase < -1e-9:
        raise ValueError(
            f"Encountered non-physical leg timing: t2({t2}) < t1({t1}) for target {target_id}."
        )
    if t_phase < 0.0:
        t_phase = 0.0

    leg_time = t_wait + t_phase + t_service_s
    leg = LegResult(
        target_id=target_id,
        dv_mps=float(total_dv),
        t_wait_s=t_wait,
        t_phase_s=t_phase,
        t_service_s=float(t_service_s),
        leg_time_s=float(leg_time),
        epoch_start_s=float(epoch_start_s),
        epoch_end_s=float(epoch_start_s + leg_time),
    )
    return leg, leg_time


def evaluate_sequence_total_dv(
    service_oe: np.ndarray | list[float] | tuple[float, ...],
    targets_oe: list[np.ndarray | list[float] | tuple[float, ...]]
    | tuple[np.ndarray | list[float] | tuple[float, ...], ...]
    | np.ndarray,
    sequence: list[int] | tuple[int, ...] | np.ndarray,
    kphase: int = 3,
    t_service: float = 0.0,
    propagation_mode: PropagationMode = "two_body",
    sequence_base: SequenceBase = "auto",
) -> MissionResult:
    """Evaluate a rendezvous sequence total delta-v and mission time.

    Parameters
    ----------
    service_oe
        Initial service spacecraft orbital elements [a, e, i, RAAN, omega, TA], angles in deg.
    targets_oe
        Target orbital elements list/array, each element has shape (6,).
    sequence
        Rendezvous order of target ids. Supports 0-based or 1-based ids.
    kphase
        Number of allowed phasing-orbit revolutions used by the transfer model.
    t_service
        Dwell/service time after each rendezvous, seconds.
    propagation_mode
        "two_body" or "full_state", controlling how unvisited targets are propagated.
    sequence_base
        Sequence id base selector:
        - "auto": infer from ids
        - "zero": force 0-based ids [0..N-1]
        - "one": force 1-based ids [1..N]
    """
    if t_service < 0.0:
        raise ValueError("t_service must be >= 0.")

    service_initial = _as_oe(service_oe)
    targets_matrix = np.asarray(targets_oe, dtype=float)
    if targets_matrix.ndim != 2 or targets_matrix.shape[1] != 6:
        raise ValueError("targets_oe must be an array-like of shape (N, 6).")
    n_targets = targets_matrix.shape[0]
    if n_targets == 0:
        raise ValueError("targets_oe must contain at least one target.")

    seq_pairs = _normalize_sequence(sequence, n_targets, sequence_base=sequence_base)
    remaining = {idx for _, idx in seq_pairs}

    service_now = service_initial.copy()
    targets_now = targets_matrix.copy()
    legs: list[LegResult] = []
    mission_epoch = 0.0

    for target_input_id, target_idx in seq_pairs:
        target_now = targets_now[target_idx].copy()
        leg, leg_time = _build_leg(
            target_id=target_input_id,
            target_oe=target_now,
            service_oe=service_now,
            epoch_start_s=mission_epoch,
            t_service_s=float(t_service),
            kphase=kphase,
        )
        legs.append(leg)
        mission_epoch += leg_time

        # Service spacecraft rendezvouses current target at leg end.
        target_end = _propagate_oe(target_now, leg_time, propagation_mode)
        service_now = target_end.copy()

        remaining.discard(target_idx)
        for idx in remaining:
            targets_now[idx] = _propagate_oe(targets_now[idx], leg_time, propagation_mode)

    # Return-to-initial-orbit leg (closed-loop mission).
    return_leg, return_time = _build_leg(
        target_id="return",
        target_oe=service_initial,
        service_oe=service_now,
        epoch_start_s=mission_epoch,
        t_service_s=0.0,
        kphase=kphase,
    )
    legs.append(return_leg)
    mission_epoch += return_time

    total_dv = float(sum(leg.dv_mps for leg in legs))
    result = MissionResult(
        total_dv_mps=total_dv,
        total_time_s=float(mission_epoch),
        legs=legs,
        final_service_oe=service_initial.copy(),
    )
    return result
