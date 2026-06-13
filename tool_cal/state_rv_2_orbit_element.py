"""Cartesian state vector -> classical orbital elements."""

from __future__ import annotations

import numpy as np

try:
    from .orbit_element_2_state_rv import MU_EARTH, orbit_element_2_state_rv
except ImportError:
    from orbit_element_2_state_rv import MU_EARTH, orbit_element_2_state_rv


def _clip_cos(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


def state_rv_2_orbit_element(
    r_vec: np.ndarray | list[float] | tuple[float, ...],
    v_vec: np.ndarray | list[float] | tuple[float, ...],
    mu: float = MU_EARTH,
) -> np.ndarray:
    """Convert ECI position/velocity to [a, e, i, RAAN, omega, TA] (deg)."""
    eps = 1e-6

    r_vec = np.asarray(r_vec, dtype=float).reshape(3)
    v_vec = np.asarray(v_vec, dtype=float).reshape(3)

    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)
    vr = float(np.dot(r_vec, v_vec) / r)

    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    incl = np.arccos(_clip_cos(h_vec[2] / h))

    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    n = np.linalg.norm(n_vec)

    if abs(incl) <= 1e-6:
        raan = 0.0
    elif n != 0.0:
        raan = np.arccos(_clip_cos(n_vec[0] / n))
        if n_vec[1] < 0.0:
            raan = 2.0 * np.pi - raan
    else:
        raan = 0.0

    e_vec = ((v**2 - mu / r) * r_vec - r * vr * v_vec) / mu
    e = np.linalg.norm(e_vec)

    if abs(e) <= 1e-10:
        argp = 0.0
    elif n != 0.0:
        if e > eps:
            argp = np.arccos(_clip_cos(np.dot(n_vec, e_vec) / (n * e)))
            if e_vec[2] < 0.0:
                argp = 2.0 * np.pi - argp
        else:
            argp = 0.0
    else:
        argp = 0.0

    if e > eps:
        ta = np.arccos(_clip_cos(np.dot(e_vec, r_vec) / (e * r)))
        if vr < 0.0:
            ta = 2.0 * np.pi - ta
    else:
        if n != 0.0:
            ta = np.arccos(_clip_cos(np.dot(n_vec, r_vec) / (n * r)))
        else:
            # Circular equatorial orbit singularity: use true longitude.
            ta = np.arctan2(r_vec[1], r_vec[0])
            if ta < 0.0:
                ta += 2.0 * np.pi

    a = h**2 / (mu * (1.0 - e**2))
    coe = np.array([a, e, np.rad2deg(incl), np.rad2deg(raan), np.rad2deg(argp), np.rad2deg(ta)])

    # Keep consistency with MATLAB version's post-check on true anomaly branch.
    r_check, _ = orbit_element_2_state_rv(coe, mu=mu)
    if np.linalg.norm(r_check - r_vec) > 1.0:
        coe[5] = 360.0 - coe[5]
    return coe
