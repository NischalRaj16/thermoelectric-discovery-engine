"""DFT band-structure descriptors from the upstream KRICT SnSe dopant table.

The repository root holds KRICT-DATA's `1_predicting_new_compositions/Results_Summary_Final.xlsx`:
one DFT supercell per dopant (one substituent in 32 SnSe formula units, 3.125 %), with band
gap, the energies and effective masses of the three highest valence-band and lowest
conduction-band valleys, and a deep-level flag. Config 1 = dopant on the Sn site, 2 = on Se.

The engine reads that file in place (it is not copied: the upstream table carries no explicit
licence grant, see THIRD_PARTY_NOTICES.md) and turns it into a few composition descriptors by
linear superposition of each substituent's shift from pristine SnSe, scaled by its site
fraction relative to the 3.125 % supercell and capped at 1x (larger fractions are alloys, not
dilute dopants, and are already described by y_S, y_Te, z_Pb ...). Sn vacancies use the
upstream code's Sn-vacancy supercell values (feature2.py). The table is for SnSe only; for SnS
the same shifts are applied, which is an approximation the models can weigh via host_SnS.
Anion alloying with S/Se is skipped (a solid solution, described by y_S / y_Se).

If the file is missing every descriptor is NaN, and models trained with the "dft" feature
group then refuse to load (tesd.predictor.Predictor).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .composition import SiteComposition

TABLE = Path(__file__).resolve().parents[3] / "1_predicting_new_compositions" / "Results_Summary_Final.xlsx"
SUPERCELL_FRACTION = 1.0 / 32.0
COLUMNS = ["Band gap", "VBM1_E", "VBM1_M", "VBM2_E", "VBM2_M", "CBM1_E", "CBM1_M", "CBM2_E", "Deep Level"]
# Sn-vacancy supercell (upstream feature2.py `sn_vac`): gap, VBM1_E, VBM1_M, CBM1_E, CBM1_M,
# VBM2_E, VBM3_E, CBM2_E, CBM3_E, VBM2_M, VBM3_M, CBM2_M, CBM3_M
_SN_VAC = [0.6739, 5.3698, -0.1614, 6.0540, 0.1222, 5.3801, 5.3197, 6.1058, 6.2353, -0.1659, -0.3528, 1.8322, 0.5700]

DFT_FEATURES = ["dft_d_gap", "dft_d_vbm1", "dft_d_vbm_offset", "dft_d_vbm1_mass", "dft_d_vbm2_mass",
                "dft_d_cbm1", "dft_d_cbm_offset", "dft_d_cbm1_mass", "dft_deep_level"]


@lru_cache(maxsize=1)
def load_table(path: Optional[str] = None) -> Optional[pd.DataFrame]:
    p = Path(path) if path else TABLE
    if not p.exists():
        return None
    t = pd.read_excel(p, index_col=0)
    t = t[(t["Config."] > 0) | (t["Dopants"] == "Pristine")].set_index("Dopants")
    return t


def _row_vector(r) -> np.ndarray:
    return np.array([r["Band gap"], r["VBM1_E"], r["VBM1_E"] - r["VBM2_E"], r["VBM1_M"], r["VBM2_M"],
                     r["CBM1_E"], r["CBM2_E"] - r["CBM1_E"], r["CBM1_M"]], float)


def _pristine(t) -> np.ndarray:
    return _row_vector(t.loc["Pristine"])


def _sn_vacancy_shift(t) -> np.ndarray:
    g, v1e, v1m, c1e, c1m, v2e, _, c2e, _, v2m, *_ = _SN_VAC
    vac = np.array([g, v1e, v1e - v2e, v1m, v2m, c1e, c2e - c1e, c1m], float)
    return vac - _pristine(t)


def dft_features(sc: Optional[SiteComposition], host_anion: Optional[str] = None,
                 table: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    t = load_table() if table is None else table
    out = {k: np.nan for k in DFT_FEATURES}
    if t is None or sc is None:
        return out
    ha = host_anion or sc.host_anion
    pristine = _pristine(t)
    shift = np.zeros_like(pristine)
    deep = 0.0
    subs = [(el, f, 1) for el, f in sc.cation.items() if el != "Sn"]
    subs += [(el, f, 2) for el, f in sc.anion.items() if el != ha]
    for el, frac, site in subs:
        if el not in t.index or (site == 2 and el in ("S", "Se")):
            continue  # anion alloying (Se in SnS, S in SnSe) is a solid solution, not a dopant
        r = t.loc[el]
        if int(r["Config."]) != site:
            continue  # DFT placed it on the other sublattice
        scale = min(frac * (1.0 - sc.vacancy if site == 1 else 1.0) / SUPERCELL_FRACTION, 1.0)
        d = _row_vector(r) - pristine
        shift += d * scale
        deep = max(deep, float(r["Deep Level"] > 0) * scale)
    if sc.vacancy > 0:
        shift += _sn_vacancy_shift(t) * min(sc.vacancy / SUPERCELL_FRACTION, 1.0)
    out.update(dict(zip(DFT_FEATURES[:-1], shift.tolist())))
    out["dft_deep_level"] = deep
    return out
