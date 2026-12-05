"""Forward screening: candidate generator, consensus ranking, domain flags (spec 8.1)."""
from __future__ import annotations

import itertools
import json
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import physics
from .composition import Candidate, normalise, validate_candidate
from .constants import (
    DEFAULT_WINDOWS, ISOVALENT_CATION, N_TYPE_CATION, P_TYPE_CATION, T_MAX, T_MIN, T_STEP,
    CompositionWindows,
)


def default_grid(windows: CompositionWindows = DEFAULT_WINDOWS, n: int = 4) -> dict:
    lin = lambda w: list(np.round(np.linspace(w.lo, w.hi, n), 4))
    return {
        "hosts": ["SnS", "SnSe"],
        "x": lin(windows.x_carrier),
        "z": lin(windows.z_tuner),
        "y": {k: lin(w) for k, w in windows.y_anion.items()},
        "carriers": [("Na",), ("Ag",), ("Bi",), ("Sb",), ("Na", "Ag")],
        "tuners": list(ISOVALENT_CATION),
        "vacancies": [0.0],  # Sn-site vacancy fractions; e.g. [0.0, 0.01] doubles the screen
    }


def generate_candidates(grid: Optional[dict] = None, include_n_type: bool = True,
                        classes: Sequence[str] = ("dual", "triple"),
                        crystal_modes: Sequence[tuple] = ((0, "none"), (1, "b")),
                        windows: CompositionWindows = DEFAULT_WINDOWS) -> List[Candidate]:
    """Enumerate valid dual/triple co-doped candidates on a grid.

    Two same-type carriers (e.g. Na+Ag) split x equally. Every returned
    candidate passes validate_candidate().
    """
    g = grid or default_grid(windows)
    out: List[Candidate] = []
    for host in g["hosts"]:
        alloys = [(el, y) for (h, el), ys in g["y"].items() if h == host for y in ys]
        for carriers in g["carriers"]:
            if not include_n_type and any(c in N_TYPE_CATION for c in carriers):
                continue
            for x in g["x"]:
                cdict = {c: x / len(carriers) for c in carriers}
                tuner_opts = [None] + [(t, z) for t in g["tuners"] for z in g["z"]]
                alloy_opts = [None] + alloys
                for tuner, alloy in itertools.product(tuner_opts, alloy_opts):
                    for (sc, ax), v in itertools.product(crystal_modes, g.get("vacancies", [0.0])):
                        c = Candidate(host, dict(cdict), tuner, alloy, sc, ax, float(v))
                        if c.doping_class not in classes:
                            continue
                        if validate_candidate(c, windows):
                            continue
                        out.append(c)
    return out


def candidates_frame(cands: Iterable[Candidate], temps: Optional[Sequence[float]] = None) -> pd.DataFrame:
    temps = list(temps) if temps is not None else list(np.arange(T_MIN, T_MAX + 1e-9, T_STEP))
    rows = []
    for i, c in enumerate(cands):
        comp = json.dumps(normalise(c.sites().as_atomic()), sort_keys=True)
        for T in temps:
            rows.append({
                "cand_id": i, "formula": c.formula, "host": c.host,
                "doping_class": c.doping_class, "carrier_type": c.carrier_type,
                "x": c.x, "z": c.z, "y": c.y, "vacancy": c.vacancy,
                "carriers": "+".join(sorted(c.carriers)),
                "tuner": c.tuner[0] if c.tuner else "", "anion_alloy": c.anion_alloy[0] if c.anion_alloy else "",
                "composition_json": comp, "T_K": float(T),
                "is_single_crystal": c.is_single_crystal, "axis": c.axis,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Consensus and physics filtering
# ---------------------------------------------------------------------------
def to_physical(pred: pd.DataFrame, T) -> pd.DataFrame:
    """pred columns log_sigma, S_uV, log_kappa -> SI + derived quantities."""
    sigma = 10 ** pred["log_sigma"].values
    S = pred["S_uV"].values * 1e-6
    kappa = 10 ** pred["log_kappa"].values
    T = np.asarray(T, dtype=float)
    return pd.DataFrame({
        "sigma_S_cm": sigma / 100, "S_uV_K": S * 1e6, "kappa_W_mK": kappa,
        "PF_uW_cmK2": physics.power_factor(S, sigma) * 1e4,
        "zT": physics.zT(S, sigma, kappa, T),
        "wf_violation": physics.wf_violation(S, sigma, kappa, T),
    }, index=pred.index)


def consensus(per_model: Dict[str, pd.DataFrame], T) -> pd.DataFrame:
    """Average the physical predictions of several models; spread = std over models."""
    phys = {m: to_physical(p, T) for m, p in per_model.items()}
    zts = np.column_stack([p["zT"].values for p in phys.values()])
    out = pd.DataFrame(index=next(iter(per_model.values())).index)
    for col in ("sigma_S_cm", "S_uV_K", "kappa_W_mK", "PF_uW_cmK2"):
        out[col] = np.mean([p[col].values for p in phys.values()], axis=0)
    out["zT_mean"] = zts.mean(axis=1)
    out["zT_std"] = zts.std(axis=1)
    for m, p in phys.items():
        out[f"zT_{m}"] = p["zT"].values
    out["wf_violation_any"] = np.any([p["wf_violation"].values for p in phys.values()], axis=0)
    out["sign_mismatch"] = False
    return out


def rank_candidates(frame: pd.DataFrame, cons: pd.DataFrame, k_spread: float = 1.0,
                    t_lo: float = T_MIN, t_hi: float = T_MAX) -> pd.DataFrame:
    """One row per candidate: zT_avg over [t_lo, t_hi], peak, spread, score, flags."""
    df = pd.concat([frame, cons], axis=1)
    df = df[(df["T_K"] >= t_lo) & (df["T_K"] <= t_hi)]
    expect = df["carrier_type"].map({"p": 1, "n": -1}).fillna(0)
    df["sign_mismatch"] = (expect != 0) & (np.sign(df["S_uV_K"]) != expect)
    agg = df.groupby("cand_id").agg(
        formula=("formula", "first"), host=("host", "first"), doping_class=("doping_class", "first"),
        carrier_type=("carrier_type", "first"), is_single_crystal=("is_single_crystal", "first"),
        crystal_axis=("axis", "first"), x=("x", "first"), z=("z", "first"), y=("y", "first"),
        zT_avg=("zT_mean", "mean"), zT_peak=("zT_mean", "max"), zT_spread=("zT_std", "mean"),
        wf_rejected=("wf_violation_any", "any"), sign_mismatch=("sign_mismatch", "any"),
    )
    idx_peak = df.loc[df.groupby("cand_id")["zT_mean"].idxmax()]
    agg["T_peak_K"] = idx_peak.set_index("cand_id")["T_K"]
    agg = agg.rename(columns={"crystal_axis": "axis"})
    agg["score"] = agg["zT_avg"] - k_spread * agg["zT_spread"]
    agg = agg[~agg["wf_rejected"]]
    return agg.sort_values("score", ascending=False)


# ---------------------------------------------------------------------------
# Domain-of-applicability flag
# ---------------------------------------------------------------------------
class NearestNeighbourDomain:
    """Flags candidates far from the target training rows in standardised
    feature space (distance > q-quantile of training leave-one-out NN distance).
    Statistics are computed from the training rows only."""

    def __init__(self, X_train: pd.DataFrame, quantile: float = 0.95, cols: Optional[List[str]] = None):
        self.cols = cols or [c for c in X_train.columns if c not in ("T_K", "inv_T")]
        A = X_train[self.cols].to_numpy(float)
        self.mu = np.nanmean(A, axis=0)
        sd = np.nanstd(A, axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        self.A = np.unique(np.nan_to_num((A - self.mu) / self.sd), axis=0)
        d = self._dist(self.A, exclude_self=True)
        self.threshold = float(np.quantile(d, quantile)) if len(d) else np.inf

    def _dist(self, B, exclude_self=False, batch=2048):
        out = np.empty(len(B))
        for i in range(0, len(B), batch):  # bounded memory for large screens
            D = np.sqrt(((B[i:i + batch, None, :] - self.A[None, :, :]) ** 2).sum(-1))
            if exclude_self:
                D[D < 1e-12] = np.inf
            out[i:i + batch] = D.min(axis=1)
        return out

    def distance(self, X: pd.DataFrame) -> np.ndarray:
        B = np.nan_to_num((X[self.cols].to_numpy(float) - self.mu) / self.sd)
        return self._dist(B)

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        return self.distance(X) > self.threshold
