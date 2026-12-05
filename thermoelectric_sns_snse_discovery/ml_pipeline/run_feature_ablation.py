"""Cross-validated test of the optional feature groups (Sn vacancy, KRICT DFT descriptors).

Same frozen training split and GroupKFold-by-composition as step 03; the v3 test set is not
touched. Runs the two deployed tree models (xgb_transfer, cat_weighted) for each feature set
and writes ml_pipeline/feature_ablation.json. The neural network is retrained afterwards only
with the chosen set.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

SETS = {"base": "", "vacancy": "vacancy", "dft": "dft", "vacancy+dft": "vacancy,dft"}


def main():
    from tesd.ml_transfer import MLConfig, derived_zT, grouped_oof
    from tesd.training_data import load_split
    out = {}
    for name, groups in SETS.items():
        os.environ["TESD_FEATURE_GROUPS"] = groups
        sp = load_split(ROOT)
        res = grouped_oof(sp.Xs, sp.Ys, sp.Xt, sp.Yt, sp.groups, MLConfig(),
                          strategies=["xgb_transfer", "cat_weighted"], log=lambda *_: None)
        m = res["metrics"]
        T = sp.Xt["T_K"].values
        w = (T >= 300) & (T <= 600)
        zt = sp.Yt["zT"].values
        cons = np.mean([derived_zT(res["oof"][s], T) for s in res["oof"]], axis=0)
        out[name] = {"n_features": int(sp.Xt.shape[1]),
                     "consensus_2_zT_MAE_300_600K": float(np.mean(np.abs(cons[w] - zt[w]))),
                     **{s: {"zT_MAE_300_600K": m[s]["zT_derived_300_600K"]["MAE"],
                            "S_MAE_uV": m[s]["S_uV"]["MAE"]} for s in m}}
        print(name, json.dumps(out[name]), flush=True)
    (HERE / "feature_ablation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
