"""Fast two-body orbit update for true anomaly propagation."""

from __future__ import annotations

import numpy as np

GM_EARTH = 398600.4415  # km^3/s^2


def amend_deg(angle_deg: float, mode: str = "0 - 360") -> float:
    """Wrap angle in degrees."""
    if mode == "0 - 360":
        return float(np.mod(angle_deg, 360.0))
    raise ValueError(f"Unsupported mode: {mode}")


def true2mean(ecc: float, true_anomaly_deg: float) -> float:
    """Convert true anomaly (deg) to mean anomaly (deg) for elliptic orbit."""
    nu = np.deg2rad(true_anomaly_deg)
    e_anom = 2.0 * np.arctan2(
        np.sqrt(1.0 - ecc) * np.sin(nu / 2.0),
        np.sqrt(1.0 + ecc) * np.cos(nu / 2.0),
    )
    mean_anom = e_anom - ecc * np.sin(e_anom)
    return float(np.rad2deg(mean_anom))


def mean2true(ecc: float, mean_anomaly_deg: float, tol: float = 1e-12, max_iter: int = 100) -> float:
    """Convert mean anomaly (deg) to true anomaly (deg) for elliptic orbit."""
    m = np.deg2rad(mean_anomaly_deg)
    m = (m + np.pi) % (2.0 * np.pi) - np.pi

    e_anom = m if ecc < 0.8 else np.sign(m) * np.pi
    for _ in range(max_iter):
        f = e_anom - ecc * np.sin(e_anom) - m
        fp = 1.0 - ecc * np.cos(e_anom)
        delta = f / fp
        e_anom -= delta
        if abs(delta) < tol:
            break

    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(e_anom / 2.0),
        np.sqrt(1.0 - ecc) * np.cos(e_anom / 2.0),
    )
    return float(np.rad2deg(nu))


def two_body_orbit(
    coe0: np.ndarray | list[float] | tuple[float, ...],
    t: float,
    gm_earth: float = GM_EARTH,
) -> tuple[np.ndarray, None]:
    """Python version of MATLAB `twoBodyOrbit`.

    Parameters
    ----------
    coe0
        [a, e, i, RAAN, omega, TA], angles in degrees.
    t
        Propagation time in seconds.
    """
    coe = np.asarray(coe0, dtype=float).reshape(-1).copy()
    if coe.size != 6:
        raise ValueError("coe0 must contain 6 elements: [a, e, i, RAAN, omega, TA].")

    q = true2mean(coe[1], coe[5])
    t_period = 2.0 * np.pi * np.sqrt(coe[0] ** 3 / gm_earth)
    m = np.rad2deg(2.0 * np.pi / t_period * t)
    q = amend_deg(mean2true(coe[1], amend_deg(q + m, "0 - 360")), "0 - 360")

    coe[5] = q
    f_placeholder = None  # MATLAB function signature has F but never assigns it.
    return coe, f_placeholder
