"""Steps 9-12: compare baselines, transfer models and the NN on grouped out-of-fold predictions.

Reads the OOF files written by src/03_ml_transfer.py and src/04_dl_pinn_transfer.py. Touches no
test rows. "consensus_3" is the consensus fixed before the v1 evaluation (xgb_transfer +
cat_weighted + nn). In v2 the NN fell to near the baseline, so models/deploy.json drops it on this
cross-validation evidence (validation only); "consensus" is whatever deploy.json deploys.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import guard  # noqa: E402
from tesd.ml_transfer import TARGETS, derived_zT, make_targets, metrics_block  # noqa: E402

tgt = pd.read_csv(ROOT / "data/processed/target_train.csv")
Y = make_targets(tgt)
T = tgt["T_K"].values
M = ROOT / "models"
oof = {s: pd.read_csv(M / f"ml_transfer/oof_{s}.csv")[list(TARGETS)]
       for s in ("dummy_mean", "ridge_target", "source_only", "target_only", "xgb_warmstart",
                 "xgb_transfer", "cat_weighted")}
oof["nn_finetuned"] = pd.read_csv(M / "dl_transfer_pinn/oof_nn.csv")[list(TARGETS)]
zt = {s: derived_zT(p, T) for s, p in oof.items()}
_dep = M / "deploy.json"
USE_NN = json.loads(_dep.read_text()).get("use_nn", True) if _dep.exists() else True
DEPLOY = ("xgb_transfer", "cat_weighted") + (("nn_finetuned",) if USE_NN else ())
zt["consensus_3"] = np.mean([zt[s] for s in ("xgb_transfer", "cat_weighted", "nn_finetuned")], axis=0)
zt["consensus"] = np.mean([zt[s] for s in DEPLOY], axis=0)
zt_true = Y["zT"].values
win = (T >= 300) & (T <= 600)


def mae(a, b, m=None):
    m = np.ones_like(a, bool) if m is None else m
    return float(np.mean(np.abs(a[m] - b[m])))


rows = []
for s, z in zt.items():
    r = {"strategy": s, "zT_MAE_all": mae(zt_true, z), "zT_MAE_300_600K": mae(zt_true, z, win)}
    if s in oof:
        mb = metrics_block(Y, oof[s], T)
        r.update({"logsigma_R2": mb["log_sigma"]["R2"], "S_MAE_uV": mb["S_uV"]["MAE"],
                  "logkappa_R2": mb["log_kappa"]["R2"]})
    # per-composition MAE spread (how stable across held-out groups)
    per_g = pd.Series(np.abs(zt_true - z)).groupby(tgt["comp_key"].values).mean()
    r["zT_MAE_per_comp_median"] = float(per_g.median())
    rows.append(r)
table = pd.DataFrame(rows).set_index("strategy")
table.to_csv(HERE / "cv_comparison.csv")
print(table.round(3).to_string())

plt = guard._plt()
f, ax = plt.subplots(figsize=(9, 4.5))
order = table.drop(index="xgb_warmstart").sort_values("zT_MAE_300_600K")
ax.barh(order.index[::-1], order["zT_MAE_300_600K"][::-1], color="#4C72B0")
ax.axvline(table.loc["dummy_mean", "zT_MAE_300_600K"], color="k", ls="--", label="mean baseline")
ax.set_xlabel("zT MAE, 300-600 K, held-out compositions (GroupKFold, 5 folds)")
ax.legend(); f.tight_layout()
best = order.index[0]
guard.fig(12, "cv_model_comparison", f,
    f"Out-of-fold zT error on compositions each model never saw, 300-600 K. Best: {best} "
    f"(MAE {order.iloc[0]['zT_MAE_300_600K']:.3f}) vs mean baseline {table.loc['dummy_mean','zT_MAE_300_600K']:.3f}. "
    f"XGBoost warm start (left off the chart for scale in v1, when it failed at 12.2): {table.loc['xgb_warmstart','zT_MAE_300_600K']:.3f}. "
    "Source-only and ridge do worse than the mean baseline, so transfer only helps once target rows are used.",
    state_dir=HERE)

f, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, s in zip(axes, ("dummy_mean", "target_only", "cat_weighted", "consensus")):
    z = zt[s]
    ax.scatter(zt_true[~win], z[~win], s=10, alpha=.4, c="grey", label="outside 300-600 K")
    ax.scatter(zt_true[win], z[win], s=12, alpha=.8, label="300-600 K")
    lim = [0, max(2.8, np.nanmax(zt_true))]
    ax.plot(lim, lim, "k--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"{s}  MAE {mae(zt_true, z, win):.3f} (window)"); ax.set_xlabel("measured zT")
axes[0].set_ylabel("predicted zT (out-of-fold)"); axes[0].legend(fontsize=7); f.tight_layout()
guard.fig(12, "oof_parity", f,
    f"Predicted vs measured zT for held-out compositions (deployed consensus = {' + '.join(DEPLOY)}). The mean baseline is a flat line; "
    f"the transfer models follow the diagonal but under-predict the highest zT values, which come from few compositions. "
    f"Window MAE: target-only {mae(zt_true, zt['target_only'], win):.3f}, cat_weighted {mae(zt_true, zt['cat_weighted'], win):.3f}, "
    f"consensus {mae(zt_true, zt['consensus'], win):.3f}.", state_dir=HERE)

f, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, t, lab in zip(axes, TARGETS, ("log10 sigma [S/m]", "S [uV/K]", "log10 kappa [W/mK]")):
    for s, c in (("target_only", "#55A868"), ("cat_weighted", "#C44E52"), ("nn_finetuned", "#8172B2")):
        ax.scatter(Y[t], oof[s][t], s=8, alpha=.6, c=c, label=s)
    lo, hi = np.nanmin(Y[t]), np.nanmax(Y[t]); ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(lab); ax.set_xlabel("measured")
axes[0].set_ylabel("out-of-fold prediction"); axes[0].legend(fontsize=7); f.tight_layout()
guard.fig(12, "oof_transport_targets", f,
    f"Per-target parity, out-of-fold. Best R2: log sigma {table['logsigma_R2'].max():.2f}, log kappa "
    f"{table['logkappa_R2'].max():.2f}; best Seebeck MAE {table['S_MAE_uV'].min():.0f} uV/K. "
    "Sign errors in S are hidden by zT = S^2 sigma T / kappa, so screening still flags candidates whose "
    "predicted S sign disagrees with the dopant type.", state_dir=HERE)

tbl = table.round(4).astype(object).where(table.notna(), None).to_dict()  # NaN -> null (strict JSON)
(HERE / "eval_summary.json").write_text(json.dumps({"deploy": list(DEPLOY), "table": tbl}, indent=1))
