"""Element property lookups built on the vendored Gohlke `elements.py` (BSD-3)."""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

from ._vendor import elements as _E

PROPERTY_NAMES = (
    "Z", "mass", "period", "group", "eleneg", "covrad", "n_s", "n_p", "n_d",
    "ion1", "tmelt",
)


@lru_cache(maxsize=None)
def element_props(symbol: str) -> Dict[str, float]:
    try:
        e = _E.ELEMENTS[symbol]
    except KeyError as exc:  # pragma: no cover - message path
        raise KeyError(f"unknown element {symbol!r}") from exc
    cfg = e.eleconfig_dict  # {(n, 'l'): count}
    max_n = max(n for (n, _l) in cfg) if cfg else 0
    n_s = sum(c for (n, l), c in cfg.items() if l == "s" and n == max_n)
    n_p = sum(c for (n, l), c in cfg.items() if l == "p" and n == max_n)
    # d electrons of the (n-1) shell, Magpie-like convention
    n_d = sum(c for (n, l), c in cfg.items() if l == "d" and n == max_n - 1)
    return {
        "Z": float(e.number), "mass": float(e.mass), "period": float(e.period),
        "group": float(e.group or 0), "eleneg": float(e.eleneg or 0.0),
        "covrad": float(e.covrad or 0.0), "n_s": float(n_s), "n_p": float(n_p),
        "n_d": float(n_d),
        "ion1": float(e.ionenergy[0]) if e.ionenergy else 0.0,
        "tmelt": float(e.tmelt or 0.0),
    }


def atomic_mass(symbol: str) -> float:
    return element_props(symbol)["mass"]


def vec_sp(symbol: str) -> float:
    """Outer-shell s+p valence count (Sn 4, S 6, Na 1, Ag 1, Bi 5, Mg 2)."""
    p = element_props(symbol)
    return p["n_s"] + p["n_p"]
