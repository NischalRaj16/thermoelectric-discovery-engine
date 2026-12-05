"""Single-leg thermoelectric generator model (one-dimensional, steady state).

Takes temperature-dependent sigma(T), S(T), kappa(T) and returns the leg's power and
conversion efficiency between a hot and a cold reservoir. It solves the 1D heat equation
with Joule and Thomson heat,

    d/dx(kappa dT/dx) = -J^2 / sigma + J T (dS/dT) dT/dx,   T(0) = Th, T(L) = Tc,

with x running from the hot to the cold end and J the current density. The energy flux
E = S T J - kappa dT/dx gives the hot-side heat input Qh = A E(0) and the cold-side heat
rejection Qc = A E(L); the electrical output is P = Qh - Qc = I (int S dT - I R).

Idealised: no contact or interface resistance, no radiation or side losses, perfect heat
exchange at both ends. Real modules lose part of this (often 10-30 % relative), so read the
numbers as an upper bound for a leg of that material. For n-type legs |S| is used (the
equations are symmetric under S -> -S, J -> -J).

The same quantity is what TEGNet (Li et al., Nature 2026, doi 10.1038/s41586-026-10223-1)
emulates from finite-element runs; ml_pipeline/run_device_check.py compares the two on
TEGNet's own SnSe and SnS property curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import minimize_scalar


@dataclass
class LegProperties:
    """Tabulated properties in SI: T in K, sigma in S/m, S in V/K, kappa in W/(m K)."""
    T: np.ndarray
    sigma: np.ndarray
    S: np.ndarray
    kappa: np.ndarray

    def __post_init__(self):
        order = np.argsort(np.asarray(self.T, float))
        self.T = np.asarray(self.T, float)[order]
        self.sigma = np.asarray(self.sigma, float)[order]
        self.S = np.abs(np.asarray(self.S, float)[order])
        self.kappa = np.asarray(self.kappa, float)[order]
        if len(self.T) < 2:
            raise ValueError("need at least two temperatures")
        if np.any(self.sigma <= 0) or np.any(self.kappa <= 0):
            raise ValueError("sigma and kappa must be positive")
        self._dS = np.gradient(self.S, self.T)

    # Linear interpolation, held constant outside the tabulated range: no extrapolation of
    # trends the data does not show. Callers should keep Th/Tc inside T.min()..T.max().
    def sigma_at(self, T):
        return np.interp(T, self.T, self.sigma)

    def S_at(self, T):
        return np.interp(T, self.T, self.S)

    def kappa_at(self, T):
        return np.interp(T, self.T, self.kappa)

    def dSdT_at(self, T):
        return np.interp(T, self.T, self._dS)

    def zT(self):
        return self.S ** 2 * self.sigma * self.T / self.kappa


@dataclass
class LegResult:
    I: float
    V: float
    P: float
    Qh: float
    Qc: float
    efficiency: float
    converged: bool


def solve_leg(props: LegProperties, area_m2: float, length_m: float, Th: float, Tc: float,
              current: float, n_mesh: int = 60) -> LegResult:
    """Temperature profile and energy balance of one leg at a given current (A)."""
    if Th <= Tc:
        raise ValueError("Th must exceed Tc")
    J = current / area_m2
    x = np.linspace(0.0, length_m, n_mesh)
    y0 = np.vstack([Th + (Tc - Th) * x / length_m,
                    np.full_like(x, -props.kappa_at(0.5 * (Th + Tc)) * (Tc - Th) / length_m)])

    # state: y[0] = T, y[1] = q = -kappa dT/dx (Fourier heat flux along +x)
    def rhs(_x, y):
        T, q = y
        k = props.kappa_at(T)
        dTdx = -q / k
        dq = J ** 2 / props.sigma_at(T) - J * T * props.dSdT_at(T) * dTdx
        return np.vstack([dTdx, dq])

    def bc(ya, yb):
        return np.array([ya[0] - Th, yb[0] - Tc])

    sol = solve_bvp(rhs, bc, x, y0, tol=1e-6, max_nodes=20000)
    if not sol.success:  # kinks in piecewise-linear S(T) can stall the first attempt
        x2 = np.linspace(0.0, length_m, 4 * n_mesh)
        sol = solve_bvp(rhs, bc, x2, sol.sol(x2), tol=1e-5, max_nodes=100000)
    T0, q0 = sol.sol(0.0)
    TL, qL = sol.sol(length_m)
    Qh = area_m2 * (props.S_at(T0) * T0 * J + q0)
    Qc = area_m2 * (props.S_at(TL) * TL * J + qL)
    P = Qh - Qc
    V = P / current if current > 0 else float('nan')
    eff = P / Qh if Qh > 0 else float("nan")
    return LegResult(current, V, P, Qh, Qc, eff, bool(sol.success))


def _current_scale(props, area_m2, length_m, Th, Tc):
    """Short-circuit current estimate: open-circuit voltage / mean resistance."""
    t = np.linspace(Tc, Th, 400)
    U = np.trapezoid(props.S_at(t), t)
    rho = np.trapezoid(1.0 / props.sigma_at(t), t) / (Th - Tc)
    return U / (rho * length_m / area_m2)


def optimise_leg(props: LegProperties, area_m2: float, length_m: float, Th: float, Tc: float,
                 target: str = "efficiency") -> LegResult:
    """Best operating current for maximum efficiency (default) or maximum power."""
    if target not in ("efficiency", "power"):
        raise ValueError("target is 'efficiency' or 'power'")
    I_sc = _current_scale(props, area_m2, length_m, Th, Tc)

    def neg(I):
        r = solve_leg(props, area_m2, length_m, Th, Tc, I)
        v = r.efficiency if target == "efficiency" else r.P
        return -v if np.isfinite(v) else 0.0

    res = minimize_scalar(neg, bounds=(1e-4 * I_sc, 0.99 * I_sc), method="bounded",
                          options={"xatol": 1e-4 * I_sc})
    return solve_leg(props, area_m2, length_m, Th, Tc, float(res.x))


def ideal_efficiency(zT_mean: float, Th: float, Tc: float) -> float:
    """Constant-property maximum efficiency for a device figure of merit ZT_mean."""
    m = np.sqrt(1.0 + zT_mean)
    return (Th - Tc) / Th * (m - 1.0) / (m + Tc / Th)


def from_prediction(T_K, sigma_S_cm, S_uV_K, kappa_W_mK) -> LegProperties:
    """Build leg properties from the engine's consensus output units."""
    return LegProperties(T=np.asarray(T_K, float), sigma=np.asarray(sigma_S_cm, float) * 100.0,
                         S=np.asarray(S_uV_K, float) * 1e-6, kappa=np.asarray(kappa_W_mK, float))
