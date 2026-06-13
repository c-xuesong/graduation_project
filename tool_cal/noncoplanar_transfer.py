"""GEO non-coplanar maneuver calculation (MATLAB `NoncoplanarTransfer`)."""

from __future__ import annotations

import numpy as np

try:
    from .cal_pos_real import MU_EARTH, cal_pos_real
except ImportError:
    from cal_pos_real import MU_EARTH, cal_pos_real


def _norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def _clip_cos(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


def noncoplanar_transfer(
    elements_target: np.ndarray | list[float] | tuple[float, ...],
    elements_chaser: np.ndarray | list[float] | tuple[float, ...],
    t0: float = 0.0,
    kphase: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Python port of MATLAB `NoncoplanarTransfer`.

    Inputs follow [a, e, i, RAAN, omega, TA] with degree angles.
    """
    if int(kphase) < 1:
        raise ValueError("kphase must be >= 1.")
    kphase = int(kphase)
    elements_target = np.asarray(elements_target, dtype=float).reshape(-1)
    elements_chaser = np.asarray(elements_chaser, dtype=float).reshape(-1)
    if elements_target.size != 6 or elements_chaser.size != 6:
        raise ValueError("elements_target and elements_chaser must both have 6 elements.")

    # Keep MATLAB behavior (line 11): reset t0.
    t0 = 0.0
    # kphase controls the maximum phasing transfer time in target-orbit periods.
    max_transfer_time = float(kphase)
    mu = MU_EARTH

    # part1: orbit-plane-change impulse
    r0_t, v0_t = cal_pos_real(elements_target, t0, mu=mu)
    r0_c, v0_c = cal_pos_real(elements_chaser, t0, mu=mu)

    h_t = np.cross(r0_t, v0_t)
    h_c = np.cross(r0_c, v0_c)

    r_c_t1 = np.cross(h_c, h_t)
    r_c_t1 = r_c_t1 * _norm(r0_c) / _norm(r_c_t1)
    v_c_t1 = np.cross(h_c, r_c_t1)
    v_c_t1 = v_c_t1 * _norm(v0_c) / _norm(v_c_t1)

    r_t_t1 = r_c_t1.copy()
    v_t_t1 = np.cross(h_t, r_t_t1)
    v_t_t1 = v_t_t1 * _norm(v0_t) / _norm(v_t_t1)

    a_chaser = elements_chaser[0]
    t_chaser = 2.0 * np.pi * np.sqrt(a_chaser**3 / mu)
    sita1 = np.degrees(
        np.arccos(_clip_cos(np.dot(r0_c, r_c_t1) / (_norm(r0_c) * _norm(r_c_t1))))
    )
    a_vec = np.cross(r0_c, r_c_t1)
    if _norm(a_vec) == 0.0:
        dv1 = v_t_t1 - v_c_t1
        waiting_time = t_chaser * (sita1 / 360.0)
    else:
        angle_check = np.degrees(
            np.arccos(_clip_cos(np.dot(a_vec, h_c) / (_norm(a_vec) * _norm(h_c))))
        )
        if angle_check < 10.0:
            dv1 = v_t_t1 - v_c_t1
            waiting_time = t_chaser * (sita1 / 360.0)
        else:
            r_c_t1 = -r_c_t1
            v_c_t1 = -v_c_t1
            r_t_t1 = -r_t_t1
            v_t_t1 = -v_t_t1
            dv1 = v_t_t1 - v_c_t1
            waiting_time = t_chaser * ((180.0 - sita1) / 360.0)

    # part2: phasing transfer
    v_chaser = np.cross(h_t, r_t_t1)
    v_chaser = v_chaser * _norm(v0_t) / _norm(v_chaser)

    a_target = elements_target[0]
    t_target = 2.0 * np.pi * np.sqrt(a_target**3 / mu)
    max_trans_time = max_transfer_time * t_target

    p_target = np.mod(elements_target[5] + elements_target[3], 360.0)
    p_chaser = np.mod(elements_chaser[5] + elements_chaser[3], 360.0)
    d_p = p_target - p_chaser

    if 0.0 <= d_p < 180.0:
        trans_time = (360.0 - d_p) * t_target / 360.0
        chaser_circle = 1
    else:
        if d_p >= 180.0:
            trans_time = (360.0 - d_p) * t_target / 360.0
        else:
            trans_time = abs(d_p) * t_target / 360.0
        chaser_circle = 0

    while trans_time <= max_trans_time:
        trans_time += t_target
        chaser_circle += 1

    chaser_circle -= 1
    trans_time -= t_target
    if chaser_circle <= 0:
        # Guard against division by zero for very small kphase settings.
        chaser_circle = 1
        trans_time += t_target
    trans_t = trans_time / chaser_circle
    a_trans = (trans_t * np.sqrt(mu) / (2.0 * np.pi)) ** (2.0 / 3.0)
    r_c_trans = 2.0 * a_trans - elements_chaser[0]
    e_trans = (r_c_trans - elements_chaser[0]) / (r_c_trans + elements_chaser[0])
    h_trans = np.sqrt(elements_chaser[0] * mu * (1.0 + e_trans))
    v1_trans = h_trans / elements_chaser[0]

    if np.isnan(r_t_t1[0]):
        h_trans1 = np.sqrt(elements_chaser[0] * mu)
        v_chaser = np.array([h_trans1 / elements_chaser[0], 0.0, 0.0])

    dv = v1_trans - _norm(v_chaser)
    dv2 = dv * v_chaser / _norm(v_chaser)
    dv3 = -dv2

    # part3: merge pulses
    dv1_merged = (dv1 + dv2) * 1000.0
    t1 = t0 + waiting_time
    dv2_merged = dv3 * 1000.0
    t2 = t0 + trans_time
    total_dv = _norm(dv1_merged) + _norm(dv2_merged)
    total_dv2 = (_norm(dv1) + _norm(dv2) + _norm(dv3)) * 1000.0

    return dv1_merged, dv2_merged, dv1, dv2, dv3, t1, t2, total_dv, total_dv2
