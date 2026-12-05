"""Feature construction (spec 7.1)."""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from .composition import SiteComposition, to_sites, is_target_family
from .dft_descriptors import DFT_FEATURES, dft_features
from .constants import HALOGENS, ISOVALENT_CATION, N_TYPE_CATION, P_TYPE_CATION
from .elements_table import PROPERTY_NAMES, atomic_mass, element_props, vec_sp
from .stoichiometry import gamma_mass, gamma_radius

_ANION_LIKE = {"S", "Se", "Te", "O", "N", "P", "As", "F", "Cl", "Br", "I"}
STATS = ("mean", "min", "max", "range", "avgdev")


def magpie_style(comp: Dict[str, float]) -> Dict[str, float]:
    els = list(comp)
    f = np.array([comp[e] for e in els])
    f = f / f.sum()
    out = {}
    for p in PROPERTY_NAMES:
        v = np.array([element_props(e)[p] for e in els])
        mean = float((f * v).sum())
        out[f"mp_{p}_mean"] = mean
        out[f"mp_{p}_min"] = float(v.min())
        out[f"mp_{p}_max"] = float(v.max())
        out[f"mp_{p}_range"] = float(v.max() - v.min())
        out[f"mp_{p}_avgdev"] = float((f * np.abs(v - mean)).sum())
    out["n_elements"] = float(len(els))
    out["vec_sp_mean"] = float(sum(f_i * vec_sp(e) for f_i, e in zip(f, els)))
    return out


def gamma_mass_generic(comp: Dict[str, float]) -> float:
    """Mass disorder on an anion-like / cation-like two-sublattice split,
    weighted by actual sublattice multiplicities. Equals tesd.stoichiometry.
    gamma_mass for 1:1 Sn monochalcogenides."""
    subl = [{k: v for k, v in comp.items() if k in _ANION_LIKE},
            {k: v for k, v in comp.items() if k not in _ANION_LIKE}]
    subl = [s for s in subl if s]
    c = np.array([sum(s.values()) for s in subl])
    w = c / c.sum()
    m_site = [sum(v * atomic_mass(e) for e, v in s.items()) / sum(s.values()) for s in subl]
    m_bar = float(np.dot(w, m_site))
    g = 0.0
    for wi, s, ms in zip(w, subl, m_site):
        tot = sum(s.values())
        g += wi * (ms / m_bar) ** 2 * sum((v / tot) * (1 - atomic_mass(e) / ms) ** 2 for e, v in s.items())
    return float(g)


def site_features(comp: Dict[str, float]) -> Dict[str, float]:
    keys = ["is_target", "host_SnS", "host_SnSe", "x_p", "x_n", "z_Pb", "z_Mg", "z_other",
            "y_S", "y_Se", "y_Te", "y_hal", "dVEC_cation", "dVEC_anion", "gamma_R", "carrier_sign", "v_Sn"]
    out = {k: 0.0 for k in keys}
    if not is_target_family(comp):
        return out
    sc: SiteComposition = to_sites(comp)
    out["is_target"] = 1.0
    out[f"host_{sc.host}"] = 1.0
    cat, an = sc.cation, sc.anion
    out["x_p"] = sum(cat.get(e, 0) for e in P_TYPE_CATION)
    out["x_n"] = sum(cat.get(e, 0) for e in N_TYPE_CATION)
    out["z_Pb"] = cat.get("Pb", 0.0)
    out["z_Mg"] = cat.get("Mg", 0.0)
    out["z_other"] = sum(v for e, v in cat.items()
                         if e not in ("Sn",) + P_TYPE_CATION + N_TYPE_CATION + ISOVALENT_CATION)
    ha = sc.host_anion
    for e in ("S", "Se", "Te"):
        if e != ha:
            out[f"y_{e}"] = an.get(e, 0.0)
    out["y_hal"] = sum(an.get(e, 0) for e in HALOGENS)
    out["dVEC_cation"] = sum(v * (vec_sp(e) - vec_sp("Sn")) for e, v in cat.items())
    out["dVEC_anion"] = sum(v * (vec_sp(e) - vec_sp(ha)) for e, v in an.items())
    try:
        out["gamma_R"] = gamma_radius(sc)
    except KeyError:
        out["gamma_R"] = np.nan
    out["carrier_sign"] = float(np.sign(out["x_p"] - out["x_n"] - out["y_hal"]))
    out["v_Sn"] = float(sc.vacancy)
    return out


def featurise_composition(comp: Dict[str, float]) -> Dict[str, float]:
    d = magpie_style(comp)
    d["gamma_M"] = gamma_mass_generic(comp)
    d.update(site_features(comp))
    if is_target_family(comp):
        d.update(dft_features(to_sites(comp)))
    else:
        d.update({k: np.nan for k in DFT_FEATURES})
    return d


def featurise_frame(df: pd.DataFrame) -> pd.DataFrame:
    """df needs composition_json, T_K, is_single_crystal, axis."""
    cache: Dict[str, Dict[str, float]] = {}
    rows: List[Dict[str, float]] = []
    for cj in df["composition_json"]:
        if cj not in cache:
            cache[cj] = featurise_composition(json.loads(cj))
        rows.append(cache[cj])
    X = pd.DataFrame(rows, index=df.index)
    X["T_K"] = df["T_K"].astype(float).values
    X["inv_T"] = 1000.0 / X["T_K"]
    X["is_single_crystal"] = df["is_single_crystal"].astype(float).values
    for a in ("a", "b", "c"):
        X[f"axis_{a}"] = (df["axis"] == a).astype(float).values
    return X


def feature_columns(X: pd.DataFrame) -> List[str]:
    return list(X.columns)
