"""Step 06: inverse design. For each dopant family, differential evolution searches the
allowed composition window for (a) maximum zT_avg - k * spread over 300-600 K or (b) a target
property value, then reports x / y / z, the implied carrier density, and precursor masses.

    python src/06_inverse_design.py [--mode max_zT|match] [--prop kappa_W_mK --target 0.6]
                                   [--host SnSe] [--crystal poly|single] [--batch-g 10]
                                   [--maxiter 15] [--allow-synthetic]

Writes outputs/inverse_design.csv and outputs/inverse_precursors.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.constants import N_TYPE_CATION, P_TYPE_CATION  # noqa: E402
from tesd.inverse import enumerate_families, inverse_design  # noqa: E402
from tesd.predictor import Predictor  # noqa: E402
from tesd.stoichiometry import n_sn_sites, precursor_masses  # noqa: E402


def implied_n(row, eta=0.3):
    """n = eta * dv * N_Sn * x (inverse of the x calculator), carriers per cm^3."""
    carriers = row["carriers"].split("+")
    dv = 1.0 if all(c in P_TYPE_CATION + N_TYPE_CATION for c in carriers) else np.nan
    alloy = (row["anion_alloy"], row["y"]) if row.get("anion_alloy") else None
    return eta * dv * n_sn_sites(row["host"], alloy) * row["x"]


def run(models_dir, out_dir, mode="max_zT", prop="zT_mean", target=None, hosts=("SnS", "SnSe"),
        crystal="poly", batch_g=10.0, maxiter=15, top=5, allow_synthetic=False, use_nn=None, log=print,
        vacancy=False):
    pred = Predictor(models_dir, allow_synthetic=allow_synthetic, use_nn=use_nn)
    fams = enumerate_families(hosts=hosts, is_single_crystal=1 if crystal == "single" else 0)
    for f in fams:
        f.vacancy = vacancy
    log(f"optimising {len(fams)} dopant families ({mode})")
    res = inverse_design(pred.predict, fams, mode=mode, target=target, prop=prop, maxiter=maxiter)
    out_dir.mkdir(parents=True, exist_ok=True)
    res["provenance"] = "SYNTHETIC-FIXTURE (not a prediction)" if pred.synthetic else "trained on experimental data"
    res.to_csv(out_dir / "inverse_design_raw.csv", index=False)  # kept even if post-processing fails
    res["n_implied_cm3_eta0.3"] = res.apply(implied_n, axis=1)
    res.to_csv(out_dir / "inverse_design.csv", index=False)
    prec = {}
    for _, r in res[res["valid"]].head(top).iterrows():
        prec[r["formula"]] = [{"precursor": l.precursor, "mass_g": round(l.mass_g, 5)}
                              for l in precursor_masses(r["formula"], batch_g)]
    (out_dir / "inverse_precursors.json").write_text(json.dumps({"batch_g": batch_g, "elemental_precursors": prec}, indent=1))
    return res, prec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["max_zT", "match"], default="max_zT")
    ap.add_argument("--prop", default="zT_mean")
    ap.add_argument("--target", type=float)
    ap.add_argument("--host", choices=["SnS", "SnSe"])
    ap.add_argument("--crystal", choices=["poly", "single"], default="poly")
    ap.add_argument("--batch-g", type=float, default=10.0)
    ap.add_argument("--vacancy", action="store_true", help="also optimise the Sn-site vacancy (0-3 %)")
    ap.add_argument("--maxiter", type=int, default=15)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args(argv)
    hosts = (a.host,) if a.host else ("SnS", "SnSe")
    res, prec = run(Path(a.models), Path(a.out), a.mode, a.prop, a.target, hosts, a.crystal, a.batch_g,
                    a.maxiter, a.top, a.allow_synthetic, (False if a.no_nn else None),
                    vacancy=a.vacancy)
    cols = ["formula", "doping_class", "carriers", "tuner", "anion_alloy", "x", "z", "y", "zT_avg", "zT_peak", "zT_spread",
            "n_implied_cm3_eta0.3", "valid"]
    print(res.head(a.top * 2)[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for f, lines in prec.items():
        print(f"\n{f}  ({a.batch_g:g} g batch, elemental precursors)")
        for l in lines:
            print(f"  {l['precursor']:4s} {l['mass_g']:.5f} g")


if __name__ == "__main__":
    main()
