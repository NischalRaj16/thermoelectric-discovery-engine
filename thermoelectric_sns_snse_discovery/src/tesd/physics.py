"""Transport identities and the Wiedemann-Franz constraint (spec 6.3).

All functions take SI units: sigma [S/m], S [V/K], kappa [W/(m K)], T [K].
They accept scalars or numpy arrays.
"""
from __future__ import annotations

import numpy as np

from .constants import L_NONDEGENERATE_MIN


def power_factor(S, sigma):
    """PF = S^2 sigma  [W/(m K^2)]."""
    return np.asarray(S) ** 2 * np.asarray(sigma)


def zT(S, sigma, kappa, T):
    """zT = S^2 sigma T / kappa (dimensionless)."""
    return power_factor(S, sigma) * np.asarray(T) / np.asarray(kappa)


def lorenz_kim2015(S):
    """Kim et al., APL Mater. 3, 041506 (2015): L = 1.5 + exp(-|S|/116 uV/K), x1e-8.

    S in V/K. Returns L in W Ohm K^-2.
    """
    s_uv = np.abs(np.asarray(S, dtype=float)) * 1e6
    return (1.5 + np.exp(-s_uv / 116.0)) * 1e-8


def lorenz(S, mode: str = "kim2015"):
    if mode == "kim2015":
        return lorenz_kim2015(S)
    if mode == "constant":
        return np.full_like(np.asarray(S, dtype=float), L_NONDEGENERATE_MIN)
    raise ValueError(f"unknown Lorenz mode {mode!r}")


def kappa_electronic(S, sigma, T, mode: str = "kim2015"):
    return lorenz(S, mode) * np.asarray(sigma) * np.asarray(T)


def wf_violation(S, sigma, kappa, T, kappa_L_min: float = 0.0, mode: str = "kim2015"):
    """True where kappa <= kappa_e + kappa_L_min (physically impossible)."""
    return np.asarray(kappa) <= kappa_electronic(S, sigma, T, mode) + kappa_L_min


def kappa_lattice(S, sigma, kappa, T, mode: str = "kim2015"):
    return np.asarray(kappa) - kappa_electronic(S, sigma, T, mode)
