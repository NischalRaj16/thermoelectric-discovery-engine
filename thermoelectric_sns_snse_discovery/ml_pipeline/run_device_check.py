"""Check the 1D leg solver (tesd.device) against TEGNet's finite-element emulators.

TEGNet (Li et al., Nature 2026, doi 10.1038/s41586-026-10223-1; code Apache-2.0 at
github.com/airannims/TEGNet) ships one emulator per material, each fitted to finite-element
runs of a single leg with one fixed property curve. Here both tools get the same SnSe and SnS
property curves (TEGNet's property/*.csv) and the same geometries and temperatures, sampled
inside TEGNet's training ranges, and their maximum efficiency and maximum power are compared.

TEGNet is not vendored. Usage:
    git clone --depth 1 https://github.com/airannims/TEGNet /path/to/TEGNet
    python ml_pipeline/run_device_check.py --tegnet /path/to/TEGNet
Writes ml_pipeline/device_check.json and ml_pipeline/figures/17_device_check_vs_tegnet.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from tesd.device import LegProperties, optimise_leg, solve_leg  # noqa: E402


class _TEGNet(nn.Module):  # same layout as TEGNet's model training scripts
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.net(x)


def _stats(df):
    """Rebuild TEGNet's normalisation exactly as its load_dataset_from_csv does."""
    X = df[["a", "b", "c", "Tc", "Th", "Ih"]].to_numpy(float).copy()
    Y = df[["V", "Q"]].to_numpy(float).copy()
    X[:, 5] = np.log1p(X[:, 5])
    off = np.zeros(2)
    for i in range(2):
        if Y[:, i].min() <= 0:
            off[i] = -Y[:, i].min() + 1e-3
            Y[:, i] += off[i]
        Y[:, i] = np.log1p(Y[:, i])
    return X.mean(0), X.std(0), Y.mean(0), Y.std(0), off


class TEGNetEmulator:
    def __init__(self, root: Path, material: str):
        self.model = _TEGNet()
        self.model.load_state_dict(torch.load(root / "model" / f"{material}.pth", weights_only=True))
        self.model.eval()
        self.data = pd.read_csv(root / "data" / f"{material}.csv")
        self.xm, self.xs, self.ym, self.ys, self.off = _stats(self.data)

    @torch.no_grad()
    def vq(self, a, b, c, Tc, Th, I):
        I = np.atleast_1d(np.asarray(I, float))
        X = np.column_stack([np.full_like(I, a), np.full_like(I, b), np.full_like(I, c),
                             np.full_like(I, Tc), np.full_like(I, Th), np.log1p(I)])
        out = self.model(torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)).numpy()
        Y = np.expm1(out * self.ys + self.ym) - self.off
        return Y[:, 0], Y[:, 1]

    def best(self, a, b, c, Tc, Th, I_max, n=400):
        """Dense current sweep (TEGNet's own scripts use 20 points and a spline)."""
        I = np.linspace(I_max / n, I_max, n)
        V, Q = self.vq(a, b, c, Tc, Th, I)
        ok = V > 0
        P = V * I
        eff = np.where(ok, P / (P + Q), np.nan)  # Q is the cold-side heat, as in TEGNet
        return float(np.nanmax(eff)), float(np.nanmax(np.where(ok, P, np.nan)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tegnet", required=True, type=Path)
    ap.add_argument("--n", type=int, default=40, help="random operating points per material")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(0)
    rows = []
    for mat in ("SnSe", "SnS"):
        em = TEGNetEmulator(args.tegnet, mat)
        pr = pd.read_csv(args.tegnet / "property" / f"{mat}_property.csv")
        props = LegProperties(pr["T"], pr["sigma"], pr["Seebeck"], pr["kappa"])
        d = em.data
        # sample geometries and temperatures from the emulator's own training cases
        cases = d.drop_duplicates(["a", "b", "c", "Tc", "Th"])
        cases = cases[(cases.Tc >= props.T.min()) & (cases.Th <= props.T.max())]
        for _, cse in cases.sample(min(args.n, len(cases)), random_state=0).iterrows():
            a, b, c, Tc, Th = (float(cse[k]) for k in ("a", "b", "c", "Tc", "Th"))
            A, L = a * b * 1e-6, c * 1e-3
            ours_e = optimise_leg(props, A, L, Th, Tc, "efficiency")
            ours_p = optimise_leg(props, A, L, Th, Tc, "power")
            I_max = float(d[(d.a == cse.a) & (d.c == cse.c) & (d.Th == cse.Th) & (d.Tc == cse.Tc)].Ih.max())
            t_eff, t_P = em.best(a, b, c, Tc, Th, I_max)
            rows.append({"material": mat, "a_mm": a, "c_mm": c, "Tc": Tc, "Th": Th,
                         "eff_ours": ours_e.efficiency, "eff_tegnet": t_eff,
                         "Pmax_ours_W": ours_p.P, "Pmax_tegnet_W": t_P})
            # one direct check against the finite-element data itself at a recorded current
        fem = d[d.Ih > 0].sample(min(args.n, int((d.Ih > 0).sum())), random_state=1)
        for _, r in fem.iterrows():
            if not (props.T.min() <= r.Tc and r.Th <= props.T.max()):
                continue
            res = solve_leg(props, r.a * r.b * 1e-6, r.c * 1e-3, r.Th, r.Tc, r.Ih)
            rows.append({"material": mat, "kind": "fem_point", "V_ours": res.V, "V_fem": r.V,
                         "Qc_ours": res.Qc, "Q_fem": r.Q})
    df = pd.DataFrame(rows)
    op = df[df.get("kind").isna()] if "kind" in df else df
    fp = df[df.get("kind") == "fem_point"]
    summary = {}
    for mat, g in op.groupby("material"):
        f = fp[fp.material == mat]
        summary[mat] = {
            "n_operating_points": int(len(g)),
            "eff_ours_mean_pct": round(100 * g.eff_ours.mean(), 2),
            "eff_tegnet_mean_pct": round(100 * g.eff_tegnet.mean(), 2),
            "eff_abs_diff_mean_pct_points": round(100 * (g.eff_ours - g.eff_tegnet).abs().mean(), 2),
            "eff_rel_diff_median_pct": round(100 * ((g.eff_ours - g.eff_tegnet) / g.eff_tegnet).abs().median(), 1),
            "Pmax_rel_diff_median_pct": round(100 * ((g.Pmax_ours_W - g.Pmax_tegnet_W) / g.Pmax_tegnet_W).abs().median(), 1),
            "fem_points": int(len(f)),
            "V_rel_diff_median_pct_vs_fem": round(100 * ((f.V_ours - f.V_fem) / f.V_fem).abs().median(), 1),
            "Qc_rel_diff_median_pct_vs_fem": round(100 * ((f.Qc_ours - f.Q_fem) / f.Q_fem).abs().median(), 1),
        }
    (HERE / "device_check.json").write_text(json.dumps(
        {"what": "1D leg solver vs TEGNet emulator and its finite-element training data, same property curves",
         "summary": summary}, indent=1))
    df.to_csv(HERE / "device_check_points.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for mat, mk in (("SnSe", "o"), ("SnS", "s")):
        g = op[op.material == mat]
        ax[0].scatter(100 * g.eff_tegnet, 100 * g.eff_ours, marker=mk, label=mat, alpha=.7)
        f = fp[fp.material == mat]
        ax[1].scatter(f.Q_fem, f.Qc_ours, marker=mk, label=mat, alpha=.7)
    for a_, lab in ((ax[0], "max efficiency (%)"), (ax[1], "cold-side heat Q (W)")):
        lim = [0, max(a_.get_xlim()[1], a_.get_ylim()[1])]
        a_.plot(lim, lim, "k--", lw=1)
        a_.set_xlabel(f"TEGNet / finite element: {lab}")
        a_.set_ylabel(f"1D solver: {lab}")
        a_.legend()
    ax[0].set_title("vs TEGNet emulator")
    ax[1].set_title("vs TEGNet finite-element data")
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "17_device_check_vs_tegnet.png", dpi=150)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
