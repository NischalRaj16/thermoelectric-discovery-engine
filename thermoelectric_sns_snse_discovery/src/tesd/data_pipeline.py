"""Load, harmonise, de-duplicate and tag ESTM + sysTEm (spec section 4).

Output columns are in SI units (see BUILD_SPEC.md section 2).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import physics
from .composition import (
    FormulaError, composition_key, is_mixed_formula, is_target_family, normalise,
    parse_formula, to_sites,
)
from .constants import S_PER_CM_TO_S_PER_M, UV_PER_K_TO_V_PER_K

CANONICAL_COLUMNS = [
    "source", "initial_dataset", "doi", "formula_raw", "formula_type",
    "composition_json", "comp_key", "host", "is_target_family",
    "T_K", "sigma_S_m", "S_V_K", "kappa_W_mK", "zT_reported", "zT_calc",
    "zt_rel_err", "zt_inconsistent", "wf_violation",
    "is_single_crystal", "axis", "crystallinity_source", "is_synthetic", "parse_error",
]

SYSTEM_COLS = {
    "doi": "Source Paper", "formula": "Pretty Formula", "pmg": "Pymatgen Composition",
    "type": "Type of Formula", "init": "Initial Dataset", "T": "Temperature (K)",
    "sigma": "Electrical Conductivity (S/cm)", "S": "Seebeck Coefficient (µV/K)",
    "kappa": "Total Thermal Conductivity (W/mK)", "zt": "zT",
}
ESTM_COLS = {"formula": "formula", "T": "T", "S": "seebeck_uV_K", "sigma": "sigma_S_m",
             "kappa": "kappa", "zt": "zt", "doi": "doi"}


def normalise_doi(doi):
    """Lower-case DOI without resolver prefix; NaN when blank, so missing DOIs never match each other."""
    if doi is None or (isinstance(doi, float) and np.isnan(doi)):
        return np.nan
    s = str(doi).strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    return np.nan if s in ("", "nan", "none", "null") else s


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _require(df: pd.DataFrame, cols, name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name}: missing columns {missing}; found {list(df.columns)}")


def load_system(path) -> pd.DataFrame:
    """sysTEm_dataset.xlsx -> canonical frame. sigma S/cm -> S/m, S uV/K -> V/K."""
    raw = pd.read_excel(path)
    c = SYSTEM_COLS
    _require(raw, [c[k] for k in ("doi", "formula", "type", "T", "sigma", "S", "kappa", "zt")], "sysTEm")
    out = pd.DataFrame({
        "source": "sysTEm",
        "initial_dataset": raw.get(c["init"], pd.Series(["?"] * len(raw))).astype(str),
        "doi": raw[c["doi"]].map(normalise_doi),
        "formula_raw": raw[c["formula"]].astype(str),
        "formula_type": np.where(raw[c["type"]].astype(str).str.lower().str.startswith("mixed")
                                 | raw[c["formula"]].astype(str).map(is_mixed_formula),
                                 "mixed", "stoichiometric"),
        "_pmg": raw[c["pmg"]].astype(str) if c["pmg"] in raw else raw[c["formula"]].astype(str),
        "T_K": _to_num(raw[c["T"]]),
        "sigma_S_m": _to_num(raw[c["sigma"]]) * S_PER_CM_TO_S_PER_M,
        "S_V_K": _to_num(raw[c["S"]]) * UV_PER_K_TO_V_PER_K,
        "kappa_W_mK": _to_num(raw[c["kappa"]]),
        "zT_reported": _to_num(raw[c["zt"]]),
    })
    return out


def load_estm(path) -> pd.DataFrame:
    """estm_clean_4830.csv -> canonical frame. sigma already S/m, S uV/K -> V/K."""
    raw = pd.read_csv(path)
    c = ESTM_COLS
    _require(raw, list(c.values()), "ESTM")
    f = raw[c["formula"]].astype(str)
    out = pd.DataFrame({
        "source": "ESTM",
        "initial_dataset": "ESTM",
        "doi": raw[c["doi"]].map(normalise_doi),
        "formula_raw": f,
        "formula_type": np.where(f.map(is_mixed_formula), "mixed", "stoichiometric"),
        "_pmg": f,
        "T_K": _to_num(raw[c["T"]]),
        "sigma_S_m": _to_num(raw[c["sigma"]]),
        "S_V_K": _to_num(raw[c["S"]]) * UV_PER_K_TO_V_PER_K,
        "kappa_W_mK": _to_num(raw[c["kappa"]]),
        "zT_reported": _to_num(raw[c["zt"]]),
    })
    return out


def _parse_rows(df: pd.DataFrame) -> pd.DataFrame:
    comps, keys, errs, hosts, fam = [], [], [], [], []
    for ftype, pmg, fr in zip(df["formula_type"], df["_pmg"], df["formula_raw"]):
        if ftype == "mixed":
            comps.append(None); keys.append(None); errs.append("mixed formula")
            hosts.append("other"); fam.append(False)
            continue
        try:
            comp = parse_formula(pmg)
        except FormulaError:
            try:
                comp = parse_formula(fr)
            except FormulaError as e:
                comps.append(None); keys.append(None); errs.append(str(e))
                hosts.append("other"); fam.append(False)
                continue
        if not comp:
            comps.append(None); keys.append(None); errs.append("empty composition")
            hosts.append("other"); fam.append(False)
            continue
        n = normalise(comp)
        comps.append(json.dumps(n, sort_keys=True))
        keys.append(composition_key(comp))
        errs.append("")
        sc = to_sites(comp)
        tf = is_target_family(comp)
        fam.append(tf)
        hosts.append(sc.host if (sc is not None and tf) else "other")
    df = df.copy()
    df["composition_json"] = comps
    df["comp_key"] = keys
    df["parse_error"] = errs
    df["host"] = hosts
    df["is_target_family"] = fam
    return df


def merge_sources(system: Optional[pd.DataFrame], estm: Optional[pd.DataFrame],
                  extras: Sequence[pd.DataFrame] = ()) -> tuple[pd.DataFrame, dict]:
    """Concatenate and de-duplicate (spec 4.2). Priority: sysTEm > ESTM > extras in order.

    - ESTM is a subset of sysTEm, which re-verified it. ESTM rows from a paper sysTEm
      already holds are dropped (paper level), then the row-level key below applies.
    - Each extra source (curve-derived, resampled on its own T grid) is added at
      (paper, composition) level: a material from a paper already present from a
      higher-priority source is dropped whole, so a digitised copy never sits next to
      the verified one.
    """
    if system is not None and estm is not None:
        n0 = len(estm)
        estm = estm[~estm["doi"].isin(set(system["doi"].dropna()))]
        estm_paper_drop = n0 - len(estm)
    else:
        estm_paper_drop = 0
    frames = [f for f in (system, estm) if f is not None and len(f)]
    extras = [e for e in extras if e is not None and len(e)]
    if not frames and not extras:
        raise ValueError("no data source loaded")
    if not frames:  # extras only: start from the first one, then add the rest below
        first, extras = extras[0], list(extras[1:])
        frames = [first]
    df = pd.concat(frames, ignore_index=True)
    df = _parse_rows(df)
    sig3 = df["sigma_S_m"].map(lambda v: float(f"{v:.3g}") if pd.notna(v) and v != 0 else v)
    key_comp = df["comp_key"].fillna(df["formula_raw"])
    df["_dedup_key"] = (df["doi"].fillna("") + "|" + key_comp + "|" + df["T_K"].round(0).astype(str)
                        + "|" + sig3.astype(str))
    df["_prio"] = (df["source"] != "sysTEm").astype(int)
    before = df["source"].value_counts().to_dict()
    df = df.sort_values("_prio", kind="stable")
    dup = df.duplicated("_dedup_key", keep="first")
    dropped = df[dup]["source"].value_counts().to_dict()
    df = df[~dup].drop(columns=["_prio"]).reset_index(drop=True)
    report = {"rows_before": before, "dropped_as_duplicate": dropped,
              "estm_rows_dropped_paper_in_sysTEm": int(estm_paper_drop)}
    for ex in extras:
        if ex is None or not len(ex):
            continue
        ex = _parse_rows(ex)
        name = ex["source"].iloc[0]
        # paper-level match needs a real DOI on both sides; a row without one is always kept
        have = set(zip(df["doi"], df["comp_key"].fillna(df["formula_raw"]))
                   ) if len(df) else set()
        k = list(zip(ex["doi"], ex["comp_key"].fillna(ex["formula_raw"])))
        keep = np.array([pd.isna(d) or (d, c) not in have for d, c in k])
        report["rows_before"][name] = int(len(ex))
        report["dropped_as_duplicate"][name] = int((~keep).sum())
        df = pd.concat([df, ex[keep]], ignore_index=True)
    report["rows_after"] = df["source"].value_counts().to_dict()
    return df, report


def apply_crystallinity(df: pd.DataFrame, overrides_path=None) -> pd.DataFrame:
    """Default polycrystal; keep tags a source already set; then apply DOI overrides."""
    df = df.copy()
    for col, default in (("is_single_crystal", 0), ("axis", "none"), ("crystallinity_source", "default_assumed")):
        if col not in df:
            df[col] = default
        df[col] = df[col].where(df[col].notna(), default)
    df["is_single_crystal"] = df["is_single_crystal"].astype(int)
    if overrides_path is None or not Path(overrides_path).exists():
        return df
    ov = pd.read_csv(overrides_path)
    for _, r in ov.iterrows():
        m = df["doi"] == normalise_doi(r["doi"])
        if not m.any():
            continue
        sc = int(r["is_single_crystal"])
        df.loc[m, "is_single_crystal"] = sc
        axis = str(r["axis"]).strip().lower()
        if sc == 0:
            df.loc[m, ["axis", "crystallinity_source"]] = ["none", "override"]
        elif axis in ("a", "b", "c"):
            df.loc[m, ["axis", "crystallinity_source"]] = [axis, "override"]
        elif axis == "infer":
            sub = df[m]
            for _, g in sub.groupby([sub["comp_key"].fillna(sub["formula_raw"]), sub["T_K"].round(0)]):
                order = g["sigma_S_m"].sort_values(ascending=False).index
                labels = ["b", "c", "a"][: len(order)]
                if len(order) > 3:
                    labels = ["b"] * len(order)  # cannot disambiguate
                for idx, lab in zip(order, labels):
                    df.loc[idx, "axis"] = lab
                    df.loc[idx, "crystallinity_source"] = "inferred_sigma_rank"
        else:
            df.loc[m, ["axis", "crystallinity_source"]] = ["b", "override_default_b"]
    return df


def audit_physics(df: pd.DataFrame, zt_tol: float = 0.20, lorenz_mode: str = "kim2015") -> pd.DataFrame:
    df = df.copy()
    df["zT_calc"] = physics.zT(df["S_V_K"], df["sigma_S_m"], df["kappa_W_mK"], df["T_K"])
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (df["zT_calc"] - df["zT_reported"]).abs() / df["zT_reported"].abs()
    df["zt_rel_err"] = rel
    df["zt_inconsistent"] = (rel > zt_tol) & df["zT_reported"].notna() & (df["zT_reported"] > 1e-3)
    df["wf_violation"] = physics.wf_violation(df["S_V_K"], df["sigma_S_m"], df["kappa_W_mK"],
                                              df["T_K"], mode=lorenz_mode)
    return df


def build_dataset(system_path=None, estm_path=None, overrides_path=None,
                  zt_tol: float = 0.20, extras: Sequence[pd.DataFrame] = ()) -> tuple[pd.DataFrame, dict]:
    system = load_system(system_path) if system_path and Path(system_path).exists() else None
    estm = load_estm(estm_path) if estm_path and Path(estm_path).exists() else None
    df, report = merge_sources(system, estm, extras)
    df = apply_crystallinity(df, overrides_path)
    df = audit_physics(df, zt_tol=zt_tol)
    df["is_synthetic"] = False
    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    report.update(summarise(df))
    return df[CANONICAL_COLUMNS], report


def trainable_mask(df: pd.DataFrame) -> pd.Series:
    """Rows usable for training: stoichiometric, parsed, complete, physical."""
    ok = (df["formula_type"] == "stoichiometric") & df["composition_json"].notna()
    for c in ("T_K", "sigma_S_m", "S_V_K", "kappa_W_mK"):
        ok &= df[c].notna() & np.isfinite(df[c])
    ok &= (df["sigma_S_m"] > 0) & (df["kappa_W_mK"] > 0) & (df["T_K"] > 0)
    ok &= ~df["zt_inconsistent"].astype(bool) & ~df["wf_violation"].astype(bool)
    return ok


def summarise(df: pd.DataFrame) -> dict:
    tm = trainable_mask(df)
    tgt = df["is_target_family"].astype(bool)
    return {
        "n_rows": int(len(df)),
        "n_mixed_formula": int((df["formula_type"] == "mixed").sum()),
        "n_parse_error": int((df["parse_error"].astype(str) != "").sum()),
        "n_zt_inconsistent": int(df["zt_inconsistent"].sum()),
        "n_wf_violation": int(df["wf_violation"].sum()),
        "n_trainable": int(tm.sum()),
        "target_family": {
            "rows_trainable": int((tm & tgt).sum()),
            "compositions": int(df.loc[tm & tgt, "comp_key"].nunique()),
            "papers": int(df.loc[tm & tgt, "doi"].nunique()),
            "single_crystal_rows": int((tm & tgt & (df["is_single_crystal"] == 1)).sum()),
            "by_host": df.loc[tm & tgt, "host"].value_counts().to_dict(),
        },
    }


def data_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:12]
