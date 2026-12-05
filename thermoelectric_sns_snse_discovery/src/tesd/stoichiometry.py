"""Stoichiometry calculators (spec 6.1, 6.2, 8.2).

- N_Sn from lattice parameters (Vegard interpolation for anion alloys)
- carrier-dopant fraction x from a target carrier concentration
- Klemens mass and radius disorder parameters for any site composition
- y from a requested Gamma_M
- precursor masses for a batch
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .composition import SiteComposition, parse_formula, to_sites
from .constants import (
    ANGSTROM3_TO_CM3, DEFAULT_WINDOWS, IONIC_RADIUS, LATTICE_RT, OXIDATION_STATE,
    SN_PER_CELL, CompositionWindows,
)
from .elements_table import atomic_mass


# ---------------------------------------------------------------------------
# N_Sn
# ---------------------------------------------------------------------------
def cell_volume_A3(host: str, anion_alloy: Optional[Tuple[str, float]] = None) -> float:
    """Pnma cell volume (A^3), Vegard-interpolated between SnS and SnSe.

    Te alloying in SnSe has no Pnma SnTe endpoint; the volume is extrapolated
    from SnS->SnSe per unit anion-radius change and flagged by the caller.
    """
    a, b, c = LATTICE_RT[host]
    v = a * b * c
    if anion_alloy:
        el, y = anion_alloy
        v_s = np.prod(LATTICE_RT["SnS"])
        v_se = np.prod(LATTICE_RT["SnSe"])
        dv_dr = (v_se - v_s) / (IONIC_RADIUS["Se"][0] - IONIC_RADIUS["S"][0])
        host_anion = host[2:]
        dr = IONIC_RADIUS[el][0] - IONIC_RADIUS[host_anion][0]
        v = v + y * dr * dv_dr
    return float(v)


def n_sn_sites(host: str, anion_alloy: Optional[Tuple[str, float]] = None) -> float:
    """Sn-site density [cm^-3] = 4 / V_cell."""
    return SN_PER_CELL / (cell_volume_A3(host, anion_alloy) * ANGSTROM3_TO_CM3)


# ---------------------------------------------------------------------------
# Carrier dopant fraction x
# ---------------------------------------------------------------------------
@dataclass
class XResult:
    dopant: str
    n_target_cm3: float
    eta: float
    delta_v: int
    N_Sn_cm3: float
    x_raw: float
    x: float
    clipped: bool
    n_implied_cm3: float
    note: str

    def as_dict(self) -> dict:
        return asdict(self)


def dopant_fraction_x(n_target_cm3: float, dopant: str, host: str, eta: float = 0.3,
                      anion_alloy: Optional[Tuple[str, float]] = None,
                      windows: CompositionWindows = DEFAULT_WINDOWS) -> XResult:
    """x = n_target / (eta * delta_v * N_Sn), clipped to the solubility window."""
    if not 0 < eta <= 1:
        raise ValueError("eta must be in (0, 1]")
    if n_target_cm3 <= 0:
        raise ValueError("n_target must be > 0")
    dv = abs(OXIDATION_STATE[dopant] - 2)
    if dv == 0:
        raise ValueError(f"{dopant} is isovalent with Sn2+; it does not set carriers")
    N = n_sn_sites(host, anion_alloy)
    x_raw = n_target_cm3 / (eta * dv * N)
    x = windows.x_carrier.clip(x_raw)
    clipped = not np.isclose(x, x_raw)
    n_impl = eta * dv * N * x
    note = ""
    if clipped:
        side = "below" if x_raw < x else "above"
        note = (f"raw x={x_raw:.4g} is {side} the solubility window; clipped to "
                f"{x:.4g}, which implies n={n_impl:.3g} cm^-3 at eta={eta}")
    return XResult(dopant, n_target_cm3, eta, dv, N, x_raw, x, clipped, n_impl, note)


# ---------------------------------------------------------------------------
# Klemens disorder parameters
# ---------------------------------------------------------------------------
def _site_disorder(sites: SiteComposition, prop) -> float:
    subl = [sites.cation, sites.anion]  # one of each per formula unit
    m_site = [sum(f * atomic_mass(el) for el, f in s.items()) for s in subl]
    m_bar = sum(m_site) / len(subl)  # per-atom mean mass of the compound
    gamma = 0.0
    for s, ms in zip(subl, m_site):
        p_bar = sum(f * prop(el) for el, f in s.items())
        inner = sum(f * (1.0 - prop(el) / p_bar) ** 2 for el, f in s.items())
        gamma += (1.0 / len(subl)) * (ms / m_bar) ** 2 * inner
    return gamma


def gamma_mass(sites: SiteComposition) -> float:
    """Klemens mass-fluctuation parameter Gamma_M (spec 6.2)."""
    return _site_disorder(sites, atomic_mass)


def _radius(el: str) -> float:
    if el not in IONIC_RADIUS:
        raise KeyError(f"no ionic radius for {el}")
    return IONIC_RADIUS[el][0]


def gamma_radius(sites: SiteComposition) -> float:
    """epsilon-free radius-mismatch descriptor Gamma_R (spec 6.2)."""
    return _site_disorder(sites, _radius)


def gamma_strain(sites: SiteComposition, epsilon: float) -> float:
    return epsilon * gamma_radius(sites)


def gamma_mass_binary_closed_form(y: float, host: str, alloy: str) -> float:
    """0.5*y(1-y)*((M_X - M_Q)/M_bar)^2 with M_bar = per-atom compound mean."""
    q = host[2:]
    m_bar = (atomic_mass("Sn") + (1 - y) * atomic_mass(q) + y * atomic_mass(alloy)) / 2
    return 0.5 * y * (1 - y) * ((atomic_mass(alloy) - atomic_mass(q)) / m_bar) ** 2


def y_for_gamma_mass(gamma_target: float, host: str, alloy: str,
                     windows: CompositionWindows = DEFAULT_WINDOWS) -> dict:
    """Solve Gamma_M(y) = target inside the y window (Gamma_M rises monotonically
    for y < 0.5, so the solution is unique there)."""
    win = windows.y_anion.get((host, alloy))
    if win is None:
        raise ValueError(f"{alloy} alloying not allowed in {host}")
    f = lambda y: gamma_mass_binary_closed_form(y, host, alloy) - gamma_target
    g_lo, g_hi = f(win.lo) + gamma_target, f(win.hi) + gamma_target
    if not g_lo <= gamma_target <= g_hi:
        return {"y": None, "reachable_range": (g_lo, g_hi),
                "note": f"Gamma_M={gamma_target:.4g} not reachable in y window [{win.lo}, {win.hi}]"}
    y = brentq(f, win.lo, win.hi)
    return {"y": float(y), "reachable_range": (g_lo, g_hi), "note": ""}


# ---------------------------------------------------------------------------
# Precursors
# ---------------------------------------------------------------------------
@dataclass
class PrecursorLine:
    precursor: str
    moles: float
    mass_g: float
    supplies: Dict[str, float]


def molar_mass(formula: str) -> float:
    return sum(v * atomic_mass(el) for el, v in parse_formula(formula).items())


def precursor_masses(target_formula: str, batch_mass_g: float,
                     compound_precursors: Optional[Dict[str, str]] = None,
                     purity: Optional[Dict[str, float]] = None,
                     chalcogen_excess: float = 0.0) -> List[PrecursorLine]:
    """Masses of precursors for `batch_mass_g` of product.

    compound_precursors: element -> compound, e.g. {"Na": "Na2S"}. The anion
    supplied by a compound precursor is subtracted from the elemental anion.
    purity: precursor -> mass fraction (e.g. 0.999), default 1.
    chalcogen_excess: extra fraction of elemental S/Se/Te (volatility), default 0.
    """
    comp = parse_formula(target_formula)
    mol_fu = batch_mass_g / molar_mass(target_formula)
    need = {el: v * mol_fu for el, v in comp.items()}  # mol of each element
    lines: List[PrecursorLine] = []
    compound_precursors = compound_precursors or {}
    purity = purity or {}
    # Each compound is the sole source of its keyed element, but may also carry other elements
    # (e.g. Sn=SnS with Na=Na2SnS3). Solve the keyed-element balance jointly so overlaps are shared.
    keyed = [(el, cmpd) for el, cmpd in compound_precursors.items() if el in need]
    if keyed:
        comps = [parse_formula(c) for _, c in keyed]
        for (el, cmpd), cc in zip(keyed, comps):
            for e in cc:
                if e not in need:
                    raise ValueError(f"{cmpd} supplies {e}, which is not in {target_formula}")
        A = np.array([[cc.get(el, 0.0) for cc in comps] for el, _ in keyed])
        b = np.array([need[el] for el, _ in keyed])
        try:
            n_c = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            raise ValueError("compound precursors are not independent for their keyed elements")
        if np.any(n_c < -1e-12):
            raise ValueError("no non-negative amounts of these compound precursors give the target")
        for (el, cmpd), cc, n_cmpd in zip(keyed, comps, n_c):
            supplies = {e: v * n_cmpd for e, v in cc.items()}
            for e, v in supplies.items():
                need[e] -= v
            lines.append(PrecursorLine(cmpd, float(n_cmpd),
                                       float(n_cmpd) * molar_mass(cmpd) / purity.get(cmpd, 1.0), supplies))
        for e, v in need.items():
            if v < -1e-12 * max(1.0, mol_fu):
                raise ValueError(f"compound precursors over-supply {e}")
    for el, n in need.items():
        if n <= 1e-15:
            continue
        excess = chalcogen_excess if el in ("S", "Se", "Te") else 0.0
        n_eff = n * (1 + excess)
        lines.append(PrecursorLine(el, n_eff, n_eff * atomic_mass(el) / purity.get(el, 1.0), {el: n}))
    return lines
