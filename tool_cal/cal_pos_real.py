"""Compute ECI position/velocity from orbital elements after a time step."""

from __future__ import annotations

import numpy as np

try:
    from .orbit_element_2_state_rv import MU_EARTH, orbit_element_2_state_rv
except ImportError:
    from orbit_element_2_state_rv import MU_EARTH, orbit_element_2_state_rv


def _stumpff(z: float) -> tuple[float, float]:
    if z > 0.0:
        sqrt_z = np.sqrt(z)
        sz = (sqrt_z - np.sin(sqrt_z)) / (sqrt_z**3)
        cz = (1.0 - np.cos(sqrt_z)) / z
    elif z < 0.0:
        sqrt_neg_z = np.sqrt(-z)
        sz = (np.sinh(sqrt_neg_z) - sqrt_neg_z) / (sqrt_neg_z**3)
        cz = (np.cosh(sqrt_neg_z) - 1.0) / (-z)
    else:
        sz = 1.0 / 6.0
        cz = 1.0 / 2.0
    return float(sz), float(cz)


def cal_pos_real(
    param: np.ndarray | list[float] | tuple[float, ...],
    dt: float,
    mu: float = MU_EARTH,
) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB `cal_pos_real` Python version.

    Parameters
    ----------
    param
        Orbital elements: [a, e, i, RAAN, omega, theta], angles in deg.
    dt
        Propagation duration in seconds.
    """
    param = np.asarray(param, dtype=float).reshape(-1)
    if param.size != 6:
        raise ValueError("param must contain 6 elements: [a, e, i, RAAN, omega, theta].")

    # MATLAB indexing mapping preserved:
    # a=1, e=2, i=3, omiga(RAAN)=4, w=5, theta=6
    a = param[0]
    e = param[1]
    i = param[2]
    omiga = param[3]
    w = param[4]
    theta = param[5]

    r0_vec, v0_vec = orbit_element_2_state_rv([a, e, i, omiga, w, theta], mu=mu)
    if dt == 0:
        return r0_vec, v0_vec

    r0 = np.linalg.norm(r0_vec)
    v0 = np.linalg.norm(v0_vec)
    vr0 = float(np.dot(r0_vec, v0_vec) / r0)
    alpha = 2.0 / r0 - v0**2 / mu

    xx = np.sqrt(mu) * abs(alpha) * dt
    ratio = 1.0
    for _ in range(200):
        if abs(ratio) <= 1e-9:
            break
        z = alpha * xx**2
        sz, cz = _stumpff(float(z))
        fxx = (
            (r0 * vr0 / np.sqrt(mu)) * xx**2 * cz
            + (1.0 - alpha * r0) * xx**3 * sz
            + r0 * xx
            - np.sqrt(mu) * dt
        )
        fpxx = (
            (r0 * vr0 / np.sqrt(mu)) * xx * (1.0 - z * sz)
            + (1.0 - alpha * r0) * xx**2 * cz
            + r0
        )
        ratio = fxx / fpxx
        xx -= ratio

    z = alpha * xx**2
    sz, cz = _stumpff(float(z))
    f = 1.0 - (xx**2 / r0) * cz
    g = dt - (xx**3 * sz) / np.sqrt(mu)

    r_vec = f * r0_vec + g * v0_vec
    r = np.linalg.norm(r_vec)

    fd = (np.sqrt(mu) / (r * r0)) * ((z * sz - 1.0) * xx)
    gd = 1.0 - (xx**2 / r) * cz
    v_vec = fd * r0_vec + gd * v0_vec
    return r_vec, v_vec
