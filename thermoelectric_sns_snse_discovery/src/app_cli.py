"""Interactive and scriptable CLI for forward prediction and reverse engineering.

Examples
    python src/app_cli.py predict Sn0.96Na0.02Pb0.02S0.91Se0.09 --crystal single
    python src/app_cli.py calc-x --n 2e19 --dopant Na --host SnS --eta 0.3
    python src/app_cli.py calc-y --gamma 0.01 --host SnS --alloy Se
    python src/app_cli.py precursors Sn0.98Na0.02Se --mass 10 --compound Na=Na2Se
    python src/app_cli.py inverse --mode max_zT --host SnS
    python src/app_cli.py inverse --mode match --prop kappa_W_mK --target 0.6 --host SnSe
    python src/app_cli.py            # interactive menu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.composition import candidate_from_formula, validate_candidate  # noqa: E402
from tesd.constants import T_MAX, T_MIN, T_STEP  # noqa: E402
from tesd.screening import candidates_frame  # noqa: E402
from tesd.stoichiometry import (  # noqa: E402
    dopant_fraction_x, gamma_mass, gamma_radius, precursor_masses, y_for_gamma_mass,
)

MODELS = ROOT / "models"


def _temps(a):
    return list(np.arange(a.tmin, a.tmax + 1e-9, a.tstep))


def _predictor(a):
    from tesd.predictor import Predictor
    return Predictor(MODELS, allow_synthetic=a.allow_synthetic, use_nn=False if a.no_nn else None)


def cmd_predict(a):
    sc = 1 if a.crystal == "single" else 0
    axis = a.axis if sc else "none"
    c = candidate_from_formula(a.formula, is_single_crystal=sc, axis=axis)
    errs = validate_candidate(c)
    sites = c.sites()
    print(f"\n{c.formula}  host={c.host}  class={c.doping_class}  carrier={c.carrier_type}"
          f"  crystal={'single/' + axis if sc else 'poly'}")
    print(f"  Gamma_M={gamma_mass(sites):.4g}  Gamma_R={gamma_radius(sites):.4g}")
    for e in errs:
        print(f"  [rule] {e}")
    fr = candidates_frame([c], _temps(a))
    pred = _predictor(a)
    p = pred.predict(fr)
    cols = ["sigma_S_cm", "S_uV_K", "kappa_W_mK", "PF_uW_cmK2", "zT_mean", "zT_std", "wf_violation_any"]
    if "ood_flag" in p:
        cols.append("ood_flag")
    out = pd.concat([fr[["T_K"]], p[cols + ["provenance"]]], axis=1)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(out.drop(columns=["provenance"]).round(4).to_string(index=False))
    print(f"\n  provenance: {out['provenance'].iloc[0]}; models: {p['models'].iloc[0]}")
    if errs:
        print("  NOTE: composition breaks spec rules above; prediction shown for reference only.")
    if c.doping_class == "triple":
        print("  NOTE: no triple-co-doped compositions exist in the training data: extrapolation.")
    if a.out:
        out.to_csv(a.out, index=False)
    if a.plot:
        from tesd.plots import transport_figure
        path = transport_figure(fr["T_K"].values, p, pred.per_model(fr), c.formula, a.plot)
        print(f"  plot: {path}")
    if a.mp:
        from tesd.stability import candidate_context
        ctx = candidate_context(sites.as_atomic(), c.host)
        print(f"  Materials Project: {ctx['mp_status']}; host e_above_hull={ctx['host_e_above_hull']}; "
              f"stable dopant phases: {ctx['competing_phases'] or '-'}; "
              f"stable Sn-dopant-{c.host[2:]} compound: {ctx['ternary_with_host']}")


def cmd_calc_x(a):
    r = dopant_fraction_x(a.n, a.dopant, a.host, a.eta)
    for k, v in r.as_dict().items():
        print(f"  {k:14s} {v:.4g}" if isinstance(v, float) else f"  {k:14s} {v}")


def cmd_calc_y(a):
    print(y_for_gamma_mass(a.gamma, a.host, a.alloy))


def cmd_precursors(a):
    comp = dict(kv.split("=") for kv in (a.compound or []))
    lines = precursor_masses(a.formula, a.mass, comp, chalcogen_excess=a.excess)
    print(f"\n{a.mass} g of {a.formula}:")
    for l in lines:
        print(f"  {l.precursor:8s} {l.mass_g:10.5f} g   ({l.moles * 1e3:.4f} mmol)")
    print(f"  total    {sum(l.mass_g for l in lines):10.5f} g")


def cmd_screen(a):
    import importlib
    mod = importlib.import_module("05_forward_screening")
    mod.main((["--allow-synthetic"] if a.allow_synthetic else []) + (["--no-nn"] if a.no_nn else []))


def cmd_inverse(a):
    from tesd.inverse import enumerate_families, inverse_design
    pred = _predictor(a)
    fams = enumerate_families(hosts=(a.host,) if a.host else ("SnS", "SnSe"),
                              is_single_crystal=1 if a.crystal == "single" else 0)
    if a.max_families:
        fams = fams[: a.max_families]
    res = inverse_design(pred.predict, fams, mode=a.mode, target=a.target, prop=a.prop,
                         temps=_temps(a), maxiter=a.maxiter)
    with pd.option_context("display.width", 160):
        print(res.head(a.top).round(4).to_string(index=False))
    res["provenance"] = ("SYNTHETIC-FIXTURE (not a prediction)" if pred.synthetic
                         else "trained on experimental data")
    if pred.synthetic:
        print("SYNTHETIC-FIXTURE models: these rows are not predictions.")
    if a.out:
        res.to_csv(a.out, index=False)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--no-nn", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    def temps(p):
        p.add_argument("--tmin", type=float, default=T_MIN)
        p.add_argument("--tmax", type=float, default=T_MAX)
        p.add_argument("--tstep", type=float, default=T_STEP)

    p = sub.add_parser("predict"); p.add_argument("formula")
    p.add_argument("--crystal", choices=["poly", "single"], default="poly")
    p.add_argument("--axis", choices=["a", "b", "c"], default="b")
    p.add_argument("--out"); temps(p); p.set_defaults(fn=cmd_predict)
    p.add_argument("--plot", help="save a 4-panel sigma/S/kappa/zT figure (PNG path)")
    p.add_argument("--mp", action="store_true", help="Materials Project phase context (needs MP_API_KEY)")

    p = sub.add_parser("calc-x"); p.add_argument("--n", type=float, required=True)
    p.add_argument("--dopant", required=True); p.add_argument("--host", required=True)
    p.add_argument("--eta", type=float, default=0.3); p.set_defaults(fn=cmd_calc_x)

    p = sub.add_parser("calc-y"); p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--host", required=True); p.add_argument("--alloy", required=True)
    p.set_defaults(fn=cmd_calc_y)

    p = sub.add_parser("precursors"); p.add_argument("formula")
    p.add_argument("--mass", type=float, default=10.0)
    p.add_argument("--compound", nargs="*", help="e.g. Na=Na2Se")
    p.add_argument("--excess", type=float, default=0.0, help="chalcogen excess fraction")
    p.set_defaults(fn=cmd_precursors)

    p = sub.add_parser("screen"); p.set_defaults(fn=cmd_screen)

    p = sub.add_parser("inverse"); p.add_argument("--mode", choices=["max_zT", "match"], default="max_zT")
    p.add_argument("--prop", default="zT_mean"); p.add_argument("--target", type=float)
    p.add_argument("--host", choices=["SnS", "SnSe"]); p.add_argument("--crystal", choices=["poly", "single"], default="poly")
    p.add_argument("--maxiter", type=int, default=20); p.add_argument("--max-families", type=int)
    p.add_argument("--top", type=int, default=15); p.add_argument("--out"); temps(p)
    p.set_defaults(fn=cmd_inverse)
    return ap


def interactive(ap, globals_argv=()):
    globals_argv = list(globals_argv)
    menu = {"1": "predict", "2": "calc-x", "3": "calc-y", "4": "precursors", "5": "inverse", "6": "screen"}
    print("SnS/SnSe discovery engine\n" + "\n".join(f"  {k}. {v}" for k, v in menu.items()) + "\n  q. quit")
    while True:
        ch = input("> ").strip()
        if ch in ("q", "quit", ""):
            return
        if ch not in menu:
            continue
        extra = input(f"arguments for {menu[ch]} (e.g. as on the command line): ").split()
        try:
            a = ap.parse_args(globals_argv + [menu[ch]] + extra)
            a.fn(a)
        except SystemExit:
            pass
        except Exception as e:  # keep the session alive
            print(f"error: {e}")


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if not a.cmd:
        interactive(ap, (["--allow-synthetic"] if a.allow_synthetic else []) + (["--no-nn"] if a.no_nn else []))
        return
    a.fn(a)


if __name__ == "__main__":
    main()
