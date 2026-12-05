"""Steps 13-14: error analysis on out-of-fold predictions, then the one-time final test.

Step 13 uses only the training compositions' OOF predictions. Step 14 calls guard.final_test once
on the frozen test file with the deployed Predictor (xgb_transfer + cat_weighted + NN consensus),
which was trained on all 22 training compositions plus the source rows and never on test rows.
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
from tesd.ml_transfer import TARGETS, derived_zT, make_targets  # noqa: E402
from tesd.predictor import Predictor  # noqa: E402

plt = guard._plt()


def n_extra(cj):
    return len([e for e in json.loads(cj) if e not in ("Sn", "S", "Se")])


# ---------------------------------------------------------------- step 13 (OOF only)
tgt = pd.read_csv(ROOT / "data/processed/target_train.csv")
Y = make_targets(tgt)
T = tgt["T_K"].values
M = ROOT / "models"
_dep = M / "deploy.json"
_use_nn = json.loads(_dep.read_text()).get("use_nn", True) if _dep.exists() else True
parts = [pd.read_csv(M / "ml_transfer/oof_xgb_transfer.csv"), pd.read_csv(M / "ml_transfer/oof_cat_weighted.csv")]
if _use_nn:
    parts.append(pd.read_csv(M / "dl_transfer_pinn/oof_nn.csv"))
zp = np.mean([derived_zT(p[list(TARGETS)], T) for p in parts], axis=0)
zs = np.std([derived_zT(p[list(TARGETS)], T) for p in parts], axis=0)
err = pd.DataFrame({"comp_key": tgt["comp_key"], "host": tgt["host"], "T_K": T,
                    "single_crystal": tgt["is_single_crystal"].astype(int),
                    "n_extra_elements": tgt["composition_json"].map(n_extra),
                    "zT_true": Y["zT"].values, "zT_pred": zp, "zT_spread": zs})
err["abs_err"] = (err.zT_pred - err.zT_true).abs()
err["T_bin"] = pd.cut(err.T_K, [0, 300, 450, 600, 700, 1000], right=False,  # [lo, hi): 300 K is in-window
                     labels=["<300", "300-449", "450-599", "600-699", ">=700"])
slices = {c: err.groupby(c, observed=True)["abs_err"].agg(["mean", "size"]) for c in
          ("host", "single_crystal", "n_extra_elements", "T_bin")}
worst = err.groupby("comp_key").agg(MAE=("abs_err", "mean"), rows=("abs_err", "size"),
                                    zT_max=("zT_true", "max")).sort_values("MAE", ascending=False)
worst.to_csv(HERE / "error_by_composition.csv")
rho = float(np.corrcoef(err.zT_spread, err.abs_err)[0, 1])

f, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (c, d) in zip(axes[:3], [(k, slices[k]) for k in ("T_bin", "n_extra_elements", "host")]):
    ax.bar(d.index.astype(str), d["mean"]); ax.set_title(f"OOF zT MAE by {c}")
    for i, (m, n) in enumerate(zip(d["mean"], d["size"])):
        ax.text(i, m, f"n={n}", ha="center", va="bottom", fontsize=8)
axes[3].scatter(err.zT_spread, err.abs_err, s=10, alpha=.6)
axes[3].set_xlabel("model spread (std of 3 zT predictions)"); axes[3].set_ylabel("|error|")
axes[3].set_title(f"spread vs error, r={rho:.2f}"); f.tight_layout()
w = worst.iloc[0]
guard.fig(13, "error_slices", f,
    f"Consensus out-of-fold error by temperature, number of extra elements, host, and against the model spread. "
    f"Error grows with T (MAE {slices['T_bin']['mean'].iloc[0]:.2f} below 300 K to {slices['T_bin']['mean'].iloc[-1]:.2f} at 700 K and above) "
    f"because zT grows with T. SnS has only {int(slices['host'].loc['SnS','size']) if 'SnS' in slices['host'].index else 0} training rows. "
    f"Worst composition: {worst.index[0]} (MAE {w.MAE:.2f}, measured zT up to {w.zT_max:.2f}). "
    f"Model spread correlates with error at r={rho:.2f}, so it is a usable (rough) warning, not a calibrated interval.",
    state_dir=HERE)

# ---------------------------------------------------------------- step 14 (touch test once)
if "--step13-only" in sys.argv:  # regenerate the error analysis without touching the test set
    sys.exit(0)
# Rebuild the frozen frame exactly as guard.split saw it (a CSV round trip changes dtypes and
# therefore the fingerprint); target_test_FROZEN.csv holds the same rows for reading.
from run_prep import test_frame  # noqa: E402
_split = json.loads((HERE / "split.json").read_text())
test = test_frame(pd.read_csv(ROOT / "data/processed/merged_dataset.csv"), _split["target_test_dois"])
# the loaded models must have been trained on THIS split's training rows (never on the test papers)
from tesd.data_pipeline import data_hash  # noqa: E402
_meta = json.loads((M / "run_meta.json").read_text())
_expect = data_hash(tgt) + "/" + data_hash(pd.read_csv(ROOT / "data/processed/source_train.csv"))
if _meta.get("data_hash") != _expect:
    sys.exit("models/run_meta.json does not match the current split: retrain (03, 04) before the final test")
if (M / "dl_transfer_pinn/model.pt").stat().st_mtime < (HERE / "split.json").stat().st_mtime:
    sys.exit("the NN is older than the current split: retrain (04) before the final test")
pred = Predictor(M)
captured = {}


def predict_fn(features):
    cons = pred.predict(features.reset_index(drop=True))
    captured["cons"] = cons
    return cons["zT_mean"].values


def zT_MAE(y, p):
    return float(np.mean(np.abs(y - p)))


score = guard.final_test(predict_fn, test, target="zT_calc", metric_fn=zT_MAE,
                         state_dir=HERE, pipeline_md=HERE / "PIPELINE.md", group_col="doi")
cons = captured["cons"]
yt = test["zT_calc"].values
win = (test.T_K >= 300).values & (test.T_K <= 600).values
test = test.reset_index(drop=True)
per_comp = (pd.DataFrame({"comp_key": test.comp_key, "abs_err": np.abs(yt - cons.zT_mean.values)})
            .groupby("comp_key")["abs_err"].mean())
S_true = test["S_V_K"].values * 1e6
res = {"zT_MAE_all": score, "zT_MAE_300_600K": float(np.mean(np.abs(yt[win] - cons.zT_mean.values[win]))),
       "n_rows": int(len(test)), "n_rows_window": int(win.sum()),
       "zT_MAE_per_composition": per_comp.round(4).to_dict(),
       "S_MAE_uV": float(np.mean(np.abs(S_true - cons.S_uV_K.values))),
       "S_sign_agreement": float(np.mean(np.sign(S_true) == np.sign(cons.S_uV_K.values))),
       "ood_flag_rate": float(cons["ood_flag"].mean()) if "ood_flag" in cons else None,
       "test_papers": _split["target_test_dois"],
       "unseen_composition_rows": int(test.comp_key.isin(_split["test_compositions_unseen_in_training"]).sum()),
       "zT_MAE_300_600K_unseen_compositions": None,
       "n_type_rows": int((test["S_V_K"] < 0).sum()),
       "S_sign_agreement_n_type": None}
_unseen = test.comp_key.isin(_split["test_compositions_unseen_in_training"]).values
if (_unseen & win).any():
    res["zT_MAE_300_600K_unseen_compositions"] = float(np.mean(np.abs(yt[_unseen & win] - cons.zT_mean.values[_unseen & win])))
_n = S_true < 0
if _n.any():
    res["S_sign_agreement_n_type"] = float(np.mean(np.sign(cons.S_uV_K.values[_n]) < 0))
res["zT_MAE_300_600K_mean_baseline"] = float(np.mean(np.abs(yt[win] - tgt.loc[(tgt.T_K >= 300) & (tgt.T_K <= 600), "zT_calc"].mean())))
(HERE / "final_test.json").write_text(json.dumps(res, indent=1))
pd.concat([test[["comp_key", "T_K", "zT_calc"]], cons[["zT_mean", "zT_std", "S_uV_K"]]], axis=1).to_csv(
    HERE / "final_test_predictions.csv", index=False)
print(json.dumps(res, indent=1))
