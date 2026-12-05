"""Inverse design: search (x, z, y) per discrete dopant family (spec 8.2).

The optimiser is model-agnostic: it takes `predict_fn(frame) -> DataFrame`
with columns zT_mean, zT_std, sigma_S_cm, S_uV_K, kappa_W_mK and wf_violation_any,
where `frame` is a candidates_frame(). Tree models are piecewise constant, so
a derivative-free optimiser (differential evolution) is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from .composition import Candidate, validate_candidate
from .constants import DEFAULT_WINDOWS, ISOVALENT_CATION, T_MAX, T_MIN, T_STEP, CompositionWindows
from .screening import candidates_frame

PENALTY = 1e3


@dataclass
class Family:
    host: str
    carriers: Tuple[str, ...]
    tuner: Optional[str] = None
    alloy: Optional[str] = None
    is_single_crystal: int = 0
    vacancy: bool = False  # optimise the Sn-site vacancy fraction too

    def bounds(self, w: CompositionWindows) -> List[Tuple[float, float]]:
        b = [(w.x_carrier.lo, w.x_carrier.hi)]
        if self.tuner:
            b.append((w.z_tuner.lo, w.z_tuner.hi))
        if self.alloy:
            win = w.y_anion[(self.host, self.alloy)]
            b.append((win.lo, win.hi))
        if self.vacancy:
            b.append((w.v_sn.lo, w.v_sn.hi))
        return b

    def candidate(self, v: Sequence[float]) -> Candidate:
        i = 0
        x = v[i]; i += 1
        tuner = None
        if self.tuner:
            tuner = (self.tuner, float(v[i])); i += 1
        alloy = None
        if self.alloy:
            alloy = (self.alloy, float(v[i])); i += 1
        vac = 0.0
        if self.vacancy:
            vac = float(v[i]); i += 1
        carriers = {c: float(x) / len(self.carriers) for c in self.carriers}
        return Candidate(self.host, carriers, tuner, alloy, self.is_single_crystal,
                         "b" if self.is_single_crystal else "none", vac)


def enumerate_families(hosts=("SnS", "SnSe"), carriers=(("Na",), ("Ag",), ("Na", "Ag"), ("Bi",), ("Sb",)),
                       is_single_crystal: int = 0, windows: CompositionWindows = DEFAULT_WINDOWS) -> List[Family]:
    fams = []
    for h in hosts:
        alloys = [None] + [el for (hh, el) in windows.y_anion if hh == h]
        for c in carriers:
            for t in (None,) + tuple(ISOVALENT_CATION):
                for a in alloys:
                    if t is None and a is None:
                        continue  # dual/triple only
                    fams.append(Family(h, tuple(c), t, a, is_single_crystal))
    return fams


def objective_factory(fam: Family, predict_fn: Callable, mode: str, target: Optional[float],
                      prop: str, temps, k_spread: float, windows):
    def f(v):
        c = fam.candidate(v)
        if validate_candidate(c, windows):
            return PENALTY
        fr = candidates_frame([c], temps)
        p = predict_fn(fr)
        if bool(np.any(p["wf_violation_any"])):
            return PENALTY
        if mode == "max_zT":
            return -(float(p["zT_mean"].mean()) - k_spread * float(p["zT_std"].mean()))
        val = float(p[prop].mean())
        scale = abs(target) if abs(target) > 1e-9 else 1.0  # target 0: absolute error
        # strictly increasing and bounded below PENALTY: infeasible points never win and
        # the ordering of large mismatches is kept
        r = abs(val - target) / scale
        return 0.999 * PENALTY * r / (1.0 + r)
    return f


def inverse_design(predict_fn: Callable, families: Optional[List[Family]] = None, mode: str = "max_zT",
                   target: Optional[float] = None, prop: str = "zT_mean",
                   temps: Optional[Sequence[float]] = None, k_spread: float = 1.0,
                   maxiter: int = 30, popsize: int = 10, seed: int = 0,
                   windows: CompositionWindows = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Return one optimised composition per family, best first."""
    if mode not in ("max_zT", "match"):
        raise ValueError("mode must be 'max_zT' or 'match'")
    if mode == "match" and target is None:
        raise ValueError("match mode needs a target value")
    temps = list(temps) if temps is not None else list(np.arange(T_MIN, T_MAX + 1e-9, T_STEP))
    families = families or enumerate_families(windows=windows)
    rows = []
    for fam in families:
        f = objective_factory(fam, predict_fn, mode, target, prop, temps, k_spread, windows)
        r = differential_evolution(f, fam.bounds(windows), maxiter=maxiter, popsize=popsize,
                                   seed=seed, polish=False, tol=1e-6)
        c = fam.candidate(r.x)
        p = predict_fn(candidates_frame([c], temps))
        feasible = not validate_candidate(c, windows) and not bool(np.any(p["wf_violation_any"]))
        rows.append({
            "formula": c.formula, "host": c.host, "carriers": "+".join(fam.carriers),
            "tuner": fam.tuner or "", "anion_alloy": fam.alloy or "",
            "x": c.x, "z": c.z, "y": c.y, "is_single_crystal": c.is_single_crystal,
            "objective": float(r.fun), "zT_avg": float(p["zT_mean"].mean()),
            "zT_peak": float(p["zT_mean"].max()), "zT_spread": float(p["zT_std"].mean()),
            "doping_class": c.doping_class,
            "extrapolation": "triple co-doping: no triple-doped training rows" if c.doping_class == "triple" else "",
            "valid": feasible,
        })
    out = pd.DataFrame(rows)
    return out.sort_values("objective").reset_index(drop=True)
