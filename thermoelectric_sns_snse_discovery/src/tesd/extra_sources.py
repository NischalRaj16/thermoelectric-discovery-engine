"""Loaders for the additional experimental sources (spec 4.1, extended 2026-12-05).

Every loader returns rows in the pre-merge schema used by data_pipeline.load_system:
source, initial_dataset, doi, formula_raw, formula_type, _pmg, T_K, sigma_S_m (S/m),
S_V_K (V/K, signed), kappa_W_mK, zT_reported, plus optional pre-set crystallinity columns
(is_single_crystal, axis, crystallinity_source) and _sample (sample id within a source).

Sources
- Starrydata2 SnS/SnSe-family curves, snapshot 2026-11-16 (raw digitised curves): each
  sample's S, sigma (or 1/rho) and kappa curves are linearly interpolated onto a 50 K grid
  inside the range all three cover (no extrapolation). The digitised ZT curve, when present,
  becomes zT_reported so the standard zT self-consistency audit applies.
- Starrydata2 cleaned 50 K table (May 2025 snapshot, teMatDb self-consistent-ZT filter;
  built by the user, see data/raw/starrydata2/EXTRA_DATASETS_README.md): already in the
  ESTM column format.
- Fakhri et al., Nat. Commun. 17, 10803 (2026), doi:10.1038/s41467-026-77691-x, source data:
  Sn(0.99-x)Na(0.01)Ag(x)S Bridgman single crystals, x = 0-0.04, Figure 2 (S, sigma, kappa).
  Measured along b: the x = 0.03 values at 300 K equal the b-axis column of Supplementary
  Fig. 29 (S 243.8 uV/K, kappa 2.862 W/mK).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .composition import is_mixed_formula
from .constants import UV_PER_K_TO_V_PER_K

T_GRID_STEP = 50.0


def _norm_doi(doi):
    """Lower-case DOI without resolver prefix; NaN when blank, so missing DOIs never match each other."""
    if doi is None or (isinstance(doi, float) and np.isnan(doi)):
        return np.nan
    s = str(doi).strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    return np.nan if s in ("", "nan", "none", "null") else s


def _frame(source, init, doi, formula, T, sigma, S, kappa, zt, **extra) -> pd.DataFrame:
    n = max(len(np.atleast_1d(np.asarray(v, dtype=object))) for v in (formula, T, sigma, S, kappa))

    def col(v, dtype=float):
        return np.full(n, v, dtype=object if dtype is object else dtype) if np.ndim(v) == 0 else np.asarray(v, dtype)

    f = pd.Series(col(formula, object), dtype=str)

    doi_s = pd.Series(col(doi, object)).map(_norm_doi).values
    out = pd.DataFrame({
        "source": col(source, object), "initial_dataset": col(init, object), "doi": doi_s,
        "formula_raw": f.values,
        "formula_type": np.where(f.map(is_mixed_formula), "mixed", "stoichiometric"),
        "_pmg": f.values, "T_K": col(T), "sigma_S_m": col(sigma),
        "S_V_K": col(S), "kappa_W_mK": col(kappa),
        "zT_reported": col(zt),
    })
    for k, v in extra.items():
        out[k] = v if np.ndim(v) == 0 else np.asarray(v)
    return out


# --------------------------------------------------------------------------- Starrydata curves
_PROP = {
    "Seebeck coefficient": ("S", 1.0), "S": ("S", 1.0), "thermopower": ("S", 1.0),
    "Electrical conductivity": ("sigma", 1.0), "Electrical resistivity": ("rho", 1.0),
    "Thermal conductivity": ("kappa", 1.0), "total thermal conductivity": ("kappa", 1.0),
    "ZT": ("zt", 1.0),
}
_UNITS_OK = {"S": {"V*K^(-1)", "V/K"}, "sigma": {"ohm^(-1)*m^(-1)"}, "rho": {"ohm*m"},
             "kappa": {"W*m^(-1)*K^(-1)"}, "zt": {"-"}}


def _parse_list(s):
    return np.asarray(json.loads(s), float)


def _form(info) -> tuple:
    """(keep, is_single_crystal, reason) from Starrydata sample_info."""
    try:
        j = json.loads(info) if isinstance(info, str) else {}
    except ValueError:
        j = {}
    cat = lambda k: (j.get(k) or {}).get("category", "") if isinstance(j.get(k), dict) else ""
    if cat("DataType") not in ("", "Experiment"):
        return False, 0, f"DataType={cat('DataType')}"
    form = cat("Form")
    if form == "Film":
        return False, 0, "film"
    return True, int(form == "SingleCrystal"), form or "unspecified"


def load_starrydata_curves(samples_path, curves_path, snapshot: str = "20261116",
                           keep_composition=None) -> tuple[pd.DataFrame, dict]:
    """Interpolate each sample's S, sigma, kappa (and ZT) onto a shared 50 K grid."""
    smp = pd.read_csv(samples_path)
    cur = pd.read_csv(curves_path)
    cur = cur[cur["prop_x"].eq("Temperature") & cur["unit_x"].eq("K")]
    if keep_composition is not None:
        smp = smp[smp["composition"].map(keep_composition)]
    rep = {"samples_in": int(len(smp)), "dropped": {}}

    def drop(reason):
        rep["dropped"][reason] = rep["dropped"].get(reason, 0) + 1

    rows = []
    for _, s in smp.iterrows():
        keep, sc, why = _form(s.get("sample_info"))
        if not keep:
            drop(why); continue
        c = cur[cur["sample_id"] == s["sample_id"]]
        props = {}
        ambiguous = False
        for _, r in c.iterrows():
            p = _PROP.get(r["prop_y"])
            if p is None:
                continue
            key = p[0]
            if r["unit_y"] not in _UNITS_OK[key]:
                continue
            if key in props:
                ambiguous = True  # two curves for one property (axes, cycles): skip, do not guess
            props[key] = (_parse_list(r["x"]), _parse_list(r["y"]))
        if ambiguous:
            drop("several curves for one property"); continue
        if "sigma" not in props and "rho" in props:
            x, y = props.pop("rho")
            props["sigma"] = (x, 1.0 / y)
        if not all(k in props for k in ("S", "sigma", "kappa")):
            drop("missing S, sigma or kappa"); continue
        lo = max(props[k][0].min() for k in ("S", "sigma", "kappa"))
        hi = min(props[k][0].max() for k in ("S", "sigma", "kappa"))
        grid = np.arange(np.ceil(lo / T_GRID_STEP) * T_GRID_STEP, hi + 1e-9, T_GRID_STEP)
        if len(grid) == 0:
            drop("no common temperature range"); continue

        def at(k):
            x, y = props[k]
            o = np.argsort(x)
            return np.interp(grid, x[o], y[o])

        zt = np.full(len(grid), np.nan)
        if "zt" in props:
            x, y = props["zt"]
            o = np.argsort(x)
            inside = (grid >= x.min()) & (grid <= x.max())
            zt[inside] = np.interp(grid[inside], x[o], y[o])
        rows.append(_frame(f"Starrydata2:{snapshot}", "Starrydata2", s["DOI"], s["composition"], grid,
                           at("sigma"), at("S"), at("kappa"), zt,
                           is_single_crystal=sc, axis="unknown" if sc else "none",
                           crystallinity_source=f"starrydata_form:{why}",
                           _sample=f"sd{snapshot}:{s['sample_id']}"))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    rep["samples_kept"] = len(rows)
    rep["rows"] = int(len(out))
    return out, rep


# --------------------------------------------------------------------------- teMatDb/ESTM format
def load_estm_format(path, source: str) -> pd.DataFrame:
    """Tables in the estm_clean_4830.csv format (S in uV/K, sigma S/m)."""
    raw = pd.read_csv(path)
    sample = raw["sample_id"].astype(str) if "sample_id" in raw else raw["doi"].astype(str) + raw["formula"].astype(str)
    return _frame(source, source.split(":")[0], raw["doi"], raw["formula"], raw["T"], raw["sigma_S_m"],
                  raw["seebeck_uV_K"].astype(float) * UV_PER_K_TO_V_PER_K, raw["kappa"], raw["zt"],
                  _sample=(source + ":" + sample).values)


# --------------------------------------------------------------------------- Fakhri 2026
FAKHRI_DOI = "10.1038/s41467-026-77691-x"


def _num(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"\s*([-+0-9.eE]+)", str(v))
    return float(m.group(1)) if m else np.nan


def _sheet_series(ws):
    """Rows: header, 'x = ...' labels, then T, v1..vn. Returns {x: {T: v}}.

    Only the FIRST block is read: later blocks on the same sheet hold other quantities
    (mobility, lattice kappa, a DFT kappa simulation) and must never be mixed in."""
    rows = list(ws.iter_rows(values_only=True))
    labels = rows[1]
    out = {}
    for r in rows[2:]:
        if r[0] is None or isinstance(r[0], str):
            break
        T = _num(r[0])
        for j, lab in enumerate(labels):
            if lab and str(lab).startswith("x ="):
                out.setdefault(float(str(lab).split("=")[1]), {})[T] = _num(r[j])
    return out


def load_fakhri2026(folder) -> pd.DataFrame:
    import openpyxl
    wb = openpyxl.load_workbook(Path(folder) / "Figure 2.xlsx", data_only=True, read_only=True)
    names = {ws.title.strip(): ws for ws in wb.worksheets}
    S = _sheet_series(names["Figures 2a"])
    sig = _sheet_series(names["Figures 2b"])
    kap = _sheet_series(names["Figure 2d"])
    rows = []
    for x in sorted(S):
        Ts = sorted(set(S[x]) & set(sig.get(x, {})) & set(kap.get(x, {})))
        for T in Ts:
            vals = (S[x][T], sig[x][T], kap[x][T])
            if any(np.isnan(v) for v in vals):
                continue
            f = f"Sn{0.99 - x:.2f}Na0.01Ag{x:.2f}S" if x > 0 else "Sn0.99Na0.01S"
            rows.append((f, T, vals[1] * 100.0, vals[0] * UV_PER_K_TO_V_PER_K, vals[2]))
    df = pd.DataFrame(rows, columns=["formula", "T", "sigma", "S", "kappa"])
    return _frame("Fakhri2026:source_data", "source_data", FAKHRI_DOI, df["formula"], df["T"], df["sigma"],
                  df["S"], df["kappa"], np.nan, is_single_crystal=1, axis="b",
                  crystallinity_source="paper_source_data_b_axis",
                  _sample=("fakhri2026:" + df["formula"]).values)
