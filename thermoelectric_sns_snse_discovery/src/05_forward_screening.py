"""Step 05: enumerate valid dual/triple co-doped SnS/SnSe candidates, predict 300-600 K
transport with the trained consensus, and rank by zT_avg - k * model spread.

    python src/05_forward_screening.py [--k-spread 1.0] [--top 25] [--no-nn] [--allow-synthetic]

Writes outputs/screening_ranked.csv and outputs/screening_report.json.
Every row carries the flags a reader needs: out-of-domain fraction, extrapolation reason,
Seebeck sign mismatch. Wiedemann-Franz-violating candidates are dropped and counted.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.predictor import Predictor  # noqa: E402
from tesd.screening import candidates_frame, default_grid, generate_candidates, rank_candidates  # noqa: E402


def extrapolation_note(row) -> str:
    notes = []
    if row["doping_class"] == "triple":
        notes.append("triple co-doping: no triple-doped rows in training data")
    if row["host"] == "SnS":
        notes.append("SnS host: only 23 SnS training rows")
    if row["is_single_crystal"]:
        notes.append("single-crystal b-axis: 31 single-crystal rows in training")
    if row["ood_frac"] > 0:
        notes.append(f"{row['ood_frac']:.0%} of T points outside the training feature domain")
    return "; ".join(notes)


def run(models_dir: Path, out_dir: Path, k_spread=1.0, top=25, allow_synthetic=False, use_nn=None, log=print,
        vacancies=(0.0,), mp=False):
    pred = Predictor(models_dir, allow_synthetic=allow_synthetic, use_nn=use_nn)
    grid = default_grid()
    grid["vacancies"] = [float(v) for v in vacancies]
    cands = generate_candidates(grid)
    frame = candidates_frame(cands)
    log(f"{len(cands)} valid candidates x {frame.T_K.nunique()} temperatures = {len(frame)} predictions")
    cons = pred.predict(frame)
    ranked = rank_candidates(frame, cons, k_spread=k_spread)
    n_wf = len(cands) - len(ranked)
    if "ood_flag" in cons:
        ood = cons["ood_flag"].groupby(frame["cand_id"]).mean()
        ranked["ood_frac"] = ood.reindex(ranked.index).values
    else:
        ranked["ood_frac"] = float("nan")
    ranked["extrapolation"] = ranked.apply(extrapolation_note, axis=1)
    ranked["provenance"] = cons["provenance"].iloc[0]
    if mp:
        from tesd.stability import candidate_context
        ctx = {}
        for cid in ranked.head(top).index:
            c = cands[cid]
            ctx[cid] = candidate_context(c.sites().as_atomic(), c.host)
        for k in ("mp_status", "host_e_above_hull", "competing_phases", "ternary_with_host"):
            ranked[k] = [ctx[i][k] if i in ctx else None for i in ranked.index]
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_dir / "screening_ranked.csv")
    report = {"n_candidates": len(cands), "n_wf_rejected": int(n_wf), "k_spread": k_spread,
              "vacancies": grid["vacancies"],
              "models": cons["models"].iloc[0], "data_hash": cons["data_hash"].iloc[0],
              "provenance": cons["provenance"].iloc[0],
              "n_sign_mismatch": int(ranked["sign_mismatch"].sum()),
              "top": ranked.head(top).reset_index()[["cand_id", "formula", "doping_class", "is_single_crystal",
                                                     "zT_avg", "zT_peak", "T_peak_K", "zT_spread", "score",
                                                     "sign_mismatch", "ood_frac"]].round(4).to_dict("records"),
              "caveat": "Held-out test MAE of the consensus: see ml_pipeline/final_test.json (v3: 0.25 zT in "
                        "300-600 K on 8 unseen papers). Differences between candidates smaller than that are "
                        "not resolved by the model."}
    (out_dir / "screening_report.json").write_text(json.dumps(report, indent=1))
    return ranked, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-spread", type=float, default=1.0)
    ap.add_argument("--vacancies", type=float, nargs="+", default=[0.0],
                    help="Sn-site vacancy fractions to screen, e.g. 0 0.01")
    ap.add_argument("--mp", action="store_true", help="Materials Project phase context for the top rows (MP_API_KEY)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args(argv)
    ranked, rep = run(Path(a.models), Path(a.out), a.k_spread, a.top, a.allow_synthetic, (False if a.no_nn else None),
                      vacancies=a.vacancies, mp=a.mp)
    cols = ["formula", "doping_class", "is_single_crystal", "zT_avg", "zT_peak", "T_peak_K", "zT_spread",
            "score", "sign_mismatch", "ood_frac"]
    print(ranked.head(a.top)[cols].round(3).to_string())
    print(f"\nWF-rejected: {rep['n_wf_rejected']}; sign mismatches: {rep['n_sign_mismatch']}; {rep['provenance']}")


if __name__ == "__main__":
    main()
