"""Phase-stability context from the Materials Project (optional).

Materials Project (MP) has no entry for a dilutely doped composition such as
Sn0.98Na0.02Se, so it cannot give that composition an energy above hull. (The old root
`mp_client.py` stripped the numbers from a formula and reported the nearest compound, e.g.
SnS0.91Se0.09 -> SnSeS, which is a different material.) What MP can say, and what this module
reports for a candidate:

* host_e_above_hull: energy above hull of the host compound (SnSe or SnS);
* competing_phases: the thermodynamically stable compounds (e_above_hull = 0) of the candidate's
  chemical system that contain a dopant element, i.e. the secondary phases a dopant may
  precipitate into (e.g. Na2Se, NaSnSe2, PbSe);
* ternary_with_host: whether one of them also contains Sn and the host anion (a stable
  Sn-dopant-chalcogen compound, a warning sign for limited solubility).

Read it as context for synthesis, not as a solubility prediction.

Needs an MP API key (environment MP_API_KEY, or a `.mp_api_key` file in the repository root,
which is gitignored). Queries go to the MP REST API with `requests` and are cached in
config/mp_cache_systems.json, so repeated screens are offline. Without a key or network every
field is empty and `mp_status` says why.
"""
from __future__ import annotations

import json
import os
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional

CACHE = Path(__file__).resolve().parents[2] / "config" / "mp_cache_systems.json"
KEY_FILE = Path(__file__).resolve().parents[3] / ".mp_api_key"
URL = "https://api.materialsproject.org/materials/summary/"
FIELDS = "material_id,formula_pretty,energy_above_hull,is_stable,elements"


def api_key() -> Optional[str]:
    k = os.environ.get("MP_API_KEY")
    if k:
        return k.strip()
    if KEY_FILE.exists():
        return KEY_FILE.read_text().strip() or None
    return None


def _load_cache() -> Dict[str, list]:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _save_cache(c: Dict[str, list]):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, indent=1, sort_keys=True))


def chemsys_entries(elements: Iterable[str], key: Optional[str] = None, session=None,
                    cache: Optional[Dict[str, list]] = None) -> List[dict]:
    """All MP entries in the chemical system and every sub-system (MP's chemsys query is exact)."""
    els = sorted(set(elements))
    cache = _load_cache() if cache is None else cache
    out, missing = [], []
    for n in range(1, len(els) + 1):
        for sub in combinations(els, n):
            cs = "-".join(sub)
            if cs in cache:
                out += cache[cs]
            else:
                missing.append(cs)
    if missing:
        key = key or api_key()
        if not key:
            raise LookupError("no Materials Project API key (set MP_API_KEY)")
        import requests
        s = session or requests.Session()
        for cs in missing:
            r = s.get(URL, params={"chemsys": cs, "_fields": FIELDS, "_limit": 1000},
                      headers={"X-API-KEY": key}, timeout=30)
            r.raise_for_status()
            docs = [{"material_id": d["material_id"], "formula": d["formula_pretty"],
                     "e_above_hull": d.get("energy_above_hull"), "elements": d.get("elements", [])}
                    for d in r.json().get("data", [])]
            cache[cs] = docs
            out += docs
        _save_cache(cache)
    return out


def candidate_context(atomic: Dict[str, float], host: str, **kw) -> Dict[str, object]:
    anion = host[2:]
    dopants = sorted(e for e in atomic if e not in ("Sn", anion))
    res = {"mp_status": "ok", "host_e_above_hull": None, "competing_phases": "", "ternary_with_host": None}
    try:
        entries = chemsys_entries(atomic.keys(), **kw)
    except Exception as e:  # no key, no network, HTTP error: report, never guess
        res["mp_status"] = f"unavailable: {str(e)[:80]}"
        return res
    host_e = [d["e_above_hull"] for d in entries if d["formula"] == host and d["e_above_hull"] is not None]
    res["host_e_above_hull"] = min(host_e) if host_e else None
    stable = {d["formula"]: set(d["elements"]) for d in entries
              if d["e_above_hull"] is not None and d["e_above_hull"] <= 1e-6}
    comp = sorted(f for f, els in stable.items() if els & set(dopants) and len(els) > 1)
    res["competing_phases"] = " ".join(comp)
    res["ternary_with_host"] = any({"Sn", anion} <= els and els & set(dopants) for els in stable.values())
    return res
