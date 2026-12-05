"""Formula parsing, site assignment and the section-5 composition rules."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .constants import (
    ANION_SITE_ELEMENTS, CHALCOGENS, DEFAULT_WINDOWS, HALOGENS, ISOVALENT_CATION,
    N_TYPE_CATION, P_TYPE_CATION, CompositionWindows,
)

_MIXED_MARKERS = re.compile(r"\+|wt\s*%|mol\s*%|vol\s*%|at\s*%", re.I)
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*(?:[eE][-+]?\d+)?)")


class FormulaError(ValueError):
    pass


def is_mixed_formula(formula: str) -> bool:
    return bool(_MIXED_MARKERS.search(str(formula)))


def _parse_flat(s: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    pos = 0
    s = s.replace(" ", "")
    for m in _TOKEN.finditer(s):
        if m.start() != pos:
            raise FormulaError(f"unparseable text {s[pos:m.start()]!r} in {s!r}")
        el, amt = m.group(1), m.group(2)
        val = float(amt) if amt not in ("", ".") else 1.0
        out[el] = out.get(el, 0.0) + val
        pos = m.end()
    if pos != len(s):
        raise FormulaError(f"unparseable tail {s[pos:]!r}")
    return out


def parse_formula(formula: str) -> Dict[str, float]:
    """Parse 'Sn0.985Na0.015Se', 'Sn.985Na.015Se', 'Sn0.985 Na0.015 Se1' and
    one level of parenthesised groups '(Cu3SnS4)0.9(Ga2Te3)0.1'.

    Returns element -> amount (not normalised). Raises FormulaError for mixed
    formulas ('+ 1 wt% X'); those are not site formulas.
    """
    s = str(formula).strip()
    if not s:
        raise FormulaError("empty formula")
    if is_mixed_formula(s):
        raise FormulaError(f"mixed formula is not a site formula: {s!r}")
    s = s.replace(" ", "")
    total: Dict[str, float] = {}
    # expand groups (A)n
    while True:
        m = re.search(r"\(([^()]*)\)(\d*\.?\d*)", s)
        if not m:
            break
        inner = _parse_flat(m.group(1))
        mult = float(m.group(2)) if m.group(2) not in ("", ".") else 1.0
        for el, v in inner.items():
            total[el] = total.get(el, 0.0) + v * mult
        s = s[:m.start()] + s[m.end():]
    if s:
        for el, v in _parse_flat(s).items():
            total[el] = total.get(el, 0.0) + v
    if not total:
        raise FormulaError(f"no elements in {formula!r}")
    unknown = sorted(el for el in total if not _is_element(el))
    if unknown:  # e.g. Starrydata typos 'AI' for Al, 'TI' for Tl: excluded, never guessed
        raise FormulaError(f"unknown element symbol(s) {unknown} in {formula!r}")
    return {k: v for k, v in total.items() if v > 0}


def _is_element(symbol: str) -> bool:
    from ._vendor import elements as _E
    try:
        _E.ELEMENTS[symbol]
        return True
    except KeyError:
        return False


def normalise(comp: Dict[str, float]) -> Dict[str, float]:
    tot = sum(comp.values())
    return {k: v / tot for k, v in comp.items()}


def composition_key(comp: Dict[str, float], ndigits: int = 4) -> str:
    """Canonical grouping key: atomic fractions rounded, alphabetical."""
    n = normalise(comp)
    return "".join(f"{el}{round(v, ndigits):g}" for el, v in sorted(n.items()))


# ---------------------------------------------------------------------------
# Site view of a Sn monochalcogenide
# ---------------------------------------------------------------------------
@dataclass
class SiteComposition:
    """Per-formula-unit site occupancies. cation and anion each sum to 1 (relative occupancy
    of the occupied sites); vacancy is the fraction of empty cation sites (Sn1-v Q)."""
    cation: Dict[str, float]
    anion: Dict[str, float]
    vacancy: float = 0.0

    @property
    def host(self) -> str:
        main = max((a for a in self.anion if a in CHALCOGENS),
                   key=lambda a: self.anion[a], default=None)
        return f"Sn{main}" if main else "other"

    @property
    def host_anion(self) -> Optional[str]:
        h = self.host
        return h[2:] if h != "other" else None

    def formula(self, ndigits: int = 4) -> str:
        def part(d, order):
            out = ""
            for el in order:
                v = d.get(el, 0.0)
                if v <= 0:
                    continue
                out += el if abs(v - 1) < 1e-12 else f"{el}{round(v, ndigits):g}"
            return out
        cat_order = ["Sn"] + sorted(k for k in self.cation if k != "Sn")
        ha = self.host_anion
        an_order = ([ha] if ha else []) + sorted(k for k in self.anion if k != ha)
        occ = 1.0 - self.vacancy
        return part({k: v * occ for k, v in self.cation.items()}, cat_order) + part(self.anion, an_order)

    def as_atomic(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        occ = 1.0 - self.vacancy
        for d, f in ((self.cation, occ), (self.anion, 1.0)):
            for k, v in d.items():
                out[k] = out.get(k, 0.0) + v * f
        return out


def to_sites(comp: Dict[str, float], ratio_tol: float = 0.12) -> Optional[SiteComposition]:
    """Assign elements to the cation / anion sublattice of SnQ.

    Returns None if the composition is not a 1:1 Sn monochalcogenide within
    ratio_tol (e.g. Cu2SnSe3, Ag8SnSe6 are rejected).
    """
    anion = {k: v for k, v in comp.items() if k in ANION_SITE_ELEMENTS}
    cation = {k: v for k, v in comp.items() if k not in ANION_SITE_ELEMENTS}
    na, nc = sum(anion.values()), sum(cation.values())
    if na <= 0 or nc <= 0 or "Sn" not in cation:
        return None
    if abs(nc / na - 1.0) > ratio_tol:
        return None
    # Cation deficit is read as Sn-site vacancy. A cation excess (e.g. nominal "Na0.01SnSe")
    # is usually an added dopant, not an anion vacancy, so it is not turned into a feature.
    vac = max(0.0, 1.0 - nc / na)
    return SiteComposition({k: v / nc for k, v in cation.items()},
                           {k: v / na for k, v in anion.items()}, round(vac, 6))


def is_target_family(comp: Dict[str, float], w: CompositionWindows = DEFAULT_WINDOWS) -> bool:
    sc = to_sites(comp)
    if sc is None:
        return False
    if sc.cation.get("Sn", 0.0) < w.min_sn_site - 1e-9:
        return False
    if sc.host_anion not in ("S", "Se"):
        return False  # SnTe-based alloys are a different (rock-salt) family
    host_frac = sc.anion.get(sc.host_anion, 0.0) if sc.host_anion else 0.0
    return host_frac >= w.min_host_anion - 1e-9


def carrier_type(cation: Dict[str, float], anion: Optional[Dict[str, float]] = None) -> str:
    p = any(cation.get(e, 0) > 0 for e in P_TYPE_CATION)
    n = any(cation.get(e, 0) > 0 for e in N_TYPE_CATION) or (
        anion is not None and any(anion.get(e, 0) > 0 for e in HALOGENS))
    if p and n:
        return "compensated"
    return "p" if p else ("n" if n else "intrinsic")


# ---------------------------------------------------------------------------
# Candidate formula (spec section 5)
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    host: str                                  # "SnS" or "SnSe"
    carriers: Dict[str, float] = field(default_factory=dict)  # M1 -> x_i
    tuner: Optional[Tuple[str, float]] = None  # (Pb|Mg, z)
    anion_alloy: Optional[Tuple[str, float]] = None  # (X, y)
    is_single_crystal: int = 0
    axis: str = "none"                         # 'a'|'b'|'c'|'none'
    vacancy: float = 0.0                       # Sn-site vacancy fraction v in Sn1-v

    @property
    def x(self) -> float:
        return sum(self.carriers.values())

    @property
    def z(self) -> float:
        return self.tuner[1] if self.tuner else 0.0

    @property
    def y(self) -> float:
        return self.anion_alloy[1] if self.anion_alloy else 0.0

    def sites(self) -> SiteComposition:
        cat = {"Sn": 1.0 - self.x - self.z}
        cat.update(self.carriers)
        if self.tuner:
            cat[self.tuner[0]] = cat.get(self.tuner[0], 0.0) + self.tuner[1]
        q = self.host[2:]
        an = {q: 1.0 - self.y}
        if self.anion_alloy:
            an[self.anion_alloy[0]] = self.anion_alloy[1]
        return SiteComposition(cat, an, self.vacancy)

    @property
    def formula(self) -> str:
        return self.sites().formula()

    @property
    def doping_class(self) -> str:
        n_mod = int(self.x > 0) + int(self.z > 0) + int(self.y > 0)
        return {0: "pure", 1: "single", 2: "dual", 3: "triple"}[n_mod]

    @property
    def carrier_type(self) -> str:
        return carrier_type(self.carriers)


def validate_candidate(c: Candidate, w: CompositionWindows = DEFAULT_WINDOWS,
                       allow_n_type: bool = True) -> List[str]:
    """Return a list of violated rules (empty list = valid)."""
    errs: List[str] = []
    if c.host not in ("SnS", "SnSe"):
        errs.append(f"host {c.host!r} not in SnS/SnSe")
        return errs
    for el, v in c.carriers.items():
        if el not in P_TYPE_CATION + N_TYPE_CATION:
            errs.append(f"{el} is not an allowed carrier dopant")
        if v <= 0:
            errs.append(f"{el} fraction must be > 0")
    if c.carriers and not w.x_carrier.contains(c.x):
        errs.append(f"x={c.x:.4g} outside [{w.x_carrier.lo}, {w.x_carrier.hi}]")
    if c.carrier_type == "compensated":
        errs.append("anti-compensation: p-type (Na/Ag) mixed with n-type (Bi/Sb)")
    if c.carrier_type == "n" and not allow_n_type:
        errs.append("n-type disabled")
    if c.tuner:
        el, z = c.tuner
        if el not in ISOVALENT_CATION:
            errs.append(f"{el} is not an allowed cation tuner")
        if not w.z_tuner.contains(z):
            errs.append(f"z={z:.4g} outside [{w.z_tuner.lo}, {w.z_tuner.hi}]")
    if c.anion_alloy:
        el, y = c.anion_alloy
        win = w.y_anion.get((c.host, el))
        if win is None:
            errs.append(f"anion alloy {el} not allowed in {c.host}")
        elif not win.contains(y):
            errs.append(f"y={y:.4g} outside [{win.lo}, {win.hi}] for {el} in {c.host}")
    if 1.0 - c.x - c.z < w.min_sn_site - 1e-9:
        errs.append(f"Sn site {1 - c.x - c.z:.3f} < {w.min_sn_site}")
    if 1.0 - c.y < w.min_host_anion - 1e-9:
        errs.append(f"host anion {1 - c.y:.3f} < {w.min_host_anion}")
    if not w.v_sn.contains(c.vacancy):
        errs.append(f"Sn vacancy {c.vacancy:.4g} outside [{w.v_sn.lo}, {w.v_sn.hi}]")
    if c.axis not in ("a", "b", "c", "none"):
        errs.append(f"axis {c.axis!r} invalid")
    if c.is_single_crystal == 0 and c.axis != "none":
        errs.append("polycrystal cannot carry an axis")
    return errs


def candidate_from_formula(formula: str, is_single_crystal: int = 0,
                           axis: Optional[str] = None) -> Candidate:
    """Build a Candidate from a site formula such as 'Sn0.97Na0.01Pb0.02S0.91Se0.09'."""
    sc = to_sites(parse_formula(formula), ratio_tol=0.05)
    if sc is None or sc.host == "other":
        raise FormulaError(f"{formula!r} is not a SnS/SnSe site formula")
    carriers = {k: v for k, v in sc.cation.items() if k in P_TYPE_CATION + N_TYPE_CATION}
    tuners = [(k, v) for k, v in sc.cation.items() if k in ISOVALENT_CATION]
    others = [k for k in sc.cation if k not in ("Sn",) + P_TYPE_CATION + N_TYPE_CATION + ISOVALENT_CATION]
    if others:
        raise FormulaError(f"unsupported cation-site elements {others}")
    if len(tuners) > 1:
        raise FormulaError("at most one cation tuner (Pb or Mg)")
    ha = sc.host_anion
    alloys = [(k, v) for k, v in sc.anion.items() if k != ha]
    if len(alloys) > 1:
        raise FormulaError("at most one anion alloying element")
    if axis is None:
        axis = "b" if is_single_crystal else "none"
    return Candidate(host=sc.host, carriers=carriers,
                     tuner=tuners[0] if tuners else None,
                     anion_alloy=alloys[0] if alloys else None,
                     is_single_crystal=int(is_single_crystal), axis=axis, vacancy=sc.vacancy)
