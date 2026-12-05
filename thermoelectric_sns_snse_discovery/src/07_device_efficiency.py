"""Step 07: device efficiency of the top screening candidates.

For each of the top-ranked candidates (step 05) whose Seebeck sign agrees with the dopant
type, every deployed model predicts sigma(T), S(T), kappa(T) at 300-600 K; a 1D single-leg
solver (tesd.device: Joule + Thomson heat, no contact losses) finds the maximum conversion
efficiency and maximum power for a leg between Tc and Th. The spread over models is reported
next to the consensus value.

    python src/07_device_efficiency.py [--top 30] [--Th 600] [--Tc 300] [--leg 3.5 3.5 7]

Writes outputs/device_efficiency.csv and outputs/device_report.json.

Read the numbers as an idealised upper bound for one leg of that material: real modules lose
part of this to contacts and heat leaks. The solver agrees with TEGNet's finite-element
emulators within about 5 % (ml_pipeline/run_device_check.py); the model error on zT is the
much larger uncertainty (v3 test MAE 0.25 zT, and up to 3-5x under-prediction for an unusually
good new material).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.device import from_prediction, ideal_efficiency, optimise_leg  # noqa: E402
from tesd.predictor import Predictor  # noqa: E402
from tesd.screening import candidates_frame, default_grid, generate_candidates, to_physical  # noqa: E402


def leg_numbers(T, phys: pd.DataFrame, area, length, Th, Tc):
    props = from_prediction(T, phys["sigma_S_cm"], phys["S_uV_K"], phys["kappa_W_mK"])
    e = optimise_leg(props, area, length, Th, Tc, "efficiency")
    p = optimise_leg(props, area, length, Th, Tc, "power")
    return e.efficiency, p.P, e.converged and p.converged


def run(models_dir: Path, out_dir: Path, top=30, Th=600.0, Tc=300.0, leg=(3.5, 3.5, 7.0),
        allow_synthetic=False, use_nn=None, log=print):
    ranked = pd.read_csv(out_dir / "screening_ranked.csv", index_col=0)
    keep = ranked[~ranked["sign_mismatch"]].head(top)
    grid = default_grid()
    rep05 = out_dir / "screening_report.json"
    if rep05.exists():
        grid["vacancies"] = json.loads(rep05.read_text()).get("vacancies", [0.0])
    cands = generate_candidates(grid)
    sel = [cands[i] for i in keep.index]
    for c, f in zip(sel, keep["formula"]):
        if c.formula != f:
            raise RuntimeError(f"candidate list changed since step 05 ({c.formula} != {f}); rerun step 05")
    temps = np.arange(Tc, Th + 1e-9, 25.0)
    frame = candidates_frame(sel, temps)
    pred = Predictor(models_dir, allow_synthetic=allow_synthetic, use_nn=use_nn)
    per = pred.per_model(frame)
    cons = pred.predict(frame)
    area, length = leg[0] * leg[1] * 1e-6, leg[2] * 1e-3

    rows = []
    for j, (cid, r) in enumerate(keep.iterrows()):
        m = (frame["cand_id"] == j).values
        T = frame.loc[m, "T_K"].values
        eff_m, P_m = {}, {}
        ok = True
        for name, p in per.items():
            ph = to_physical(p[m], T)
            eff_m[name], P_m[name], c_ok = leg_numbers(T, ph, area, length, Th, Tc)
            ok &= c_ok
        eff_c, P_c, c_ok = leg_numbers(T, cons[m], area, length, Th, Tc)
        zt_mean = float(np.trapezoid(cons.loc[m, "zT_mean"].values, T) / (Th - Tc))
        rows.append({"cand_id": cid, "formula": r["formula"], "host": r["host"],
                     "doping_class": r["doping_class"], "carrier_type": r["carrier_type"],
                     "is_single_crystal": r["is_single_crystal"], "zT_avg": r["zT_avg"],
                     "eff_max_pct": 100 * eff_c, "eff_spread_pct": 100 * np.std(list(eff_m.values())),
                     **{f"eff_{k}_pct": 100 * v for k, v in eff_m.items()},
                     "P_max_mW": 1e3 * P_c,
                     "eff_constant_zT_pct": 100 * ideal_efficiency(zt_mean, Th, Tc),
                     "ood_frac": r["ood_frac"], "solver_converged": bool(ok and c_ok),
                     "extrapolation": r.get("extrapolation", ""), "provenance": r["provenance"]})
    out = pd.DataFrame(rows).sort_values("eff_max_pct", ascending=False)
    out.to_csv(out_dir / "device_efficiency.csv", index=False)
    report = {"Th_K": Th, "Tc_K": Tc, "leg_mm": list(leg), "n_candidates": len(out),
              "models": "+".join(per), "provenance": cons["provenance"].iloc[0],
              "top": out.head(10)[["formula", "eff_max_pct", "eff_spread_pct", "P_max_mW", "zT_avg",
                                   "ood_frac"]].round(3).to_dict("records"),
              "caveat": "Idealised single leg (no contact or heat-leak losses). The solver matches "
                        "TEGNet's finite-element emulators within ~5 %; the zT prediction error "
                        "(v3 test MAE 0.25, worse for unusually good materials) dominates."}
    (out_dir / "device_report.json").write_text(json.dumps(report, indent=1))
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--Th", type=float, default=600.0)
    ap.add_argument("--Tc", type=float, default=300.0)
    ap.add_argument("--leg", type=float, nargs=3, default=(3.5, 3.5, 7.0), metavar=("A_MM", "B_MM", "L_MM"))
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args(argv)
    if not (300.0 <= a.Tc < a.Th <= 600.0):
        ap.error("the models are validated for 300-600 K: keep 300 <= Tc < Th <= 600")
    out, rep = run(Path(a.models), Path(a.out), a.top, a.Th, a.Tc, tuple(a.leg), a.allow_synthetic,
                   (False if a.no_nn else None))
    print(out[["formula", "eff_max_pct", "eff_spread_pct", "P_max_mW", "zT_avg", "ood_frac"]].round(3)
          .head(15).to_string(index=False))


if __name__ == "__main__":
    main()
