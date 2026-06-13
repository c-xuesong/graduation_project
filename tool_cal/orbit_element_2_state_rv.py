"""Classical orbital elements -> Cartesian state vector."""

from __future__ import annotations

import numpy as np

MU_EARTH = 3.986004415e5  # km^3/s^2


def orbit_element_2_state_rv(
    coe: np.ndarray | list[float] | tuple[float, ...],
    mu: float = MU_EARTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert orbital elements to ECI position/velocity.

    Parameters
    ----------
    coe
        [a, e, i, RAAN, omega, TA], angles in degrees.
    mu
        Gravitational parameter, km^3/s^2.
    """
    coe = np.asarray(coe, dtype=float).reshape(-1)
    if coe.size != 6:
        raise ValueError("coe must contain 6 elements: [a, e, i, RAAN, omega, TA].")

    a, e, incl_deg, raan_deg, omega_deg, ta_deg = coe
    incl = np.deg2rad(incl_deg)
    raan = np.deg2rad(raan_deg)
    omega = np.deg2rad(omega_deg)
    ta = np.deg2rad(ta_deg)

    h = np.sqrt(a * mu * (1.0 - e**2))

    rp = (h**2 / mu) * (1.0 / (1.0 + e * np.cos(ta))) * np.array(
        [np.cos(ta), np.sin(ta), 0.0]
    )
    vp = (mu / h) * np.array([-np.sin(ta), e + np.cos(ta), 0.0])

    r3_raan = np.array(
        [
            [np.cos(raan), np.sin(raan), 0.0],
            [-np.sin(raan), np.cos(raan), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r1_incl = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(incl), np.sin(incl)],
            [0.0, -np.sin(incl), np.cos(incl)],
        ]
    )
    r3_omega = np.array(
        [
            [np.cos(omega), np.sin(omega), 0.0],
            [-np.sin(omega), np.cos(omega), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    q_px = r3_raan.T @ r1_incl.T @ r3_omega.T
    r = q_px @ rp
    v = q_px @ vp
    return r, v
