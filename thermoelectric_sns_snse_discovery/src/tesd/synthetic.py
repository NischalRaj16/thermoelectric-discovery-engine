"""SYNTHETIC TEST FIXTURE - NOT DATA.

Generates rows in the canonical schema from a made-up smooth function so the
code paths can be exercised without the real datasets. Every row carries
is_synthetic=True and source='SYNTHETIC'. Nothing produced from this module
is a prediction of anything physical.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .composition import composition_key, normalise, parse_formula
from .data_pipeline import CANONICAL_COLUMNS, audit_physics

_SOURCE_FORMULAS = ["Bi2Te3", "PbTe", "Bi0.5Sb1.5Te3", "Mg2Si", "CoSb3", "Cu2Se",
                    "GeTe", "AgSbTe2", "SnTe", "PbSe", "Mg3Sb2", "ZrNiSn"]
_TARGET_FORMULAS = ["SnSe", "SnS", "Sn0.99Na0.01Se", "Sn0.98Na0.02Se", "Sn0.99Ag0.01Se",
                    "SnS0.91Se0.09", "Sn0.98Na0.02S", "Sn0.97Pb0.03Se", "Sn0.98Ag0.02S0.9Se0.1",
                    "Sn0.96Na0.01Pb0.03Se", "Sn0.99Bi0.01Se", "SnSe0.9S0.1"]


def make_fixture(seed: int = 0, temps=(300, 400, 500, 600, 700)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fam, formulas in (("src", _SOURCE_FORMULAS), ("tgt", _TARGET_FORMULAS)):
        for k, f in enumerate(formulas):
            comp = parse_formula(f)
            n = normalise(comp)
            dop = 1.0 - sum(sorted(n.values())[-2:])  # fraction outside the two main elements
            for T in temps:
                log_sig = 4.0 + 8 * dop - 0.001 * T + rng.normal(0, 0.05) + (0.3 if fam == "src" else 0)
                S = 150 + 0.25 * (T - 300) - 2000 * dop + rng.normal(0, 5)
                if "Bi" in comp and fam == "tgt":
                    S = -abs(S)
                kappa = 0.4 + 300 / T + rng.normal(0, 0.02) + (0.8 if fam == "src" else 0)
                rows.append({
                    "source": "SYNTHETIC", "initial_dataset": "SYNTHETIC", "doi": f"synthetic/{fam}{k}",
                    "formula_raw": f, "formula_type": "stoichiometric",
                    "composition_json": json.dumps(n, sort_keys=True), "comp_key": composition_key(comp),
                    "T_K": float(T), "sigma_S_m": 10 ** log_sig, "S_V_K": S * 1e-6, "kappa_W_mK": kappa,
                    "zT_reported": np.nan, "is_single_crystal": 0, "axis": "none",
                    "crystallinity_source": "synthetic", "is_synthetic": True, "parse_error": "",
                })
    df = pd.DataFrame(rows)
    from .composition import is_target_family, to_sites
    fam = [is_target_family(parse_formula(f)) for f in df["formula_raw"]]
    df["is_target_family"] = fam
    df["host"] = [to_sites(parse_formula(f)).host if t else "other" for f, t in zip(df["formula_raw"], fam)]
    df = audit_physics(df)
    df["zT_reported"] = df["zT_calc"]
    df = audit_physics(df)
    return df[CANONICAL_COLUMNS]
