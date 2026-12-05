"""Step 11 (v3): retune the physics-constrained NN on grouped cross-validation only.

Same GroupKFold by composition as steps 03/04, training rows only; the test set is not read.
Pretraining is shared across fine-tune settings. Writes ml_pipeline/nn_tuning.json; the best
setting (300-600 K zT MAE) is what src/04_dl_pinn_transfer.py --config uses.
"""
import copy, itertools, json, sys, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from tesd.ml_transfer import metrics_block  # noqa: E402
from tesd.pinn import NNConfig, PhysicsNN  # noqa: E402
from tesd.training_data import load_split  # noqa: E402

PRETRAIN = {"physics": dict(lambda_wf=1.0, lambda_zt=0.3), "plain": dict(lambda_wf=0.0, lambda_zt=0.0)}
FINETUNE = [dict(lr_finetune=lr, freeze_first_block=fr, epochs_finetune=ep, lambda_zt=lz)
            for lr, fr, ep, lz in itertools.product((3e-4, 1e-3), (True, False), (150, 400), (0.3,))]


def cv(split, base, ft, k=5):
    g = split.groups.values
    oof = pd.DataFrame(index=split.Xt.index, columns=["log_sigma", "S_uV", "log_kappa"], dtype=float)
    for tr, te in GroupKFold(n_splits=k).split(split.Xt, groups=g):
        m = base.clone()
        m.cfg = replace(m.cfg, **ft)
        tr_i, te_i = split.Xt.index[tr], split.Xt.index[te]
        m.finetune(split.Xt.loc[tr_i], split.Yt.loc[tr_i], split.Yt.loc[tr_i, "zT"])
        oof.loc[te_i] = m.predict(split.Xt.loc[te_i]).values
    return metrics_block(split.Yt, oof, split.Xt["T_K"].values)


if __name__ == "__main__":
    split = load_split(ROOT)
    rows = []
    for pname, pk in PRETRAIN.items():
        t = time.time()
        base = PhysicsNN(list(split.Xs.columns), NNConfig(**pk)).pretrain(split.Xs, split.Ys, split.Ys["zT"])
        print(f"pretrain {pname}: {time.time() - t:.0f}s", flush=True)
        for ft in FINETUNE:
            m = cv(split, base, ft)
            rows.append({"pretrain": pname, **pk, **ft,
                         "zT_MAE_300_600K": m["zT_derived_300_600K"]["MAE"], "zT_MAE": m["zT_derived"]["MAE"],
                         "S_MAE_uV": m["S_uV"]["MAE"], "log_sigma_R2": m["log_sigma"]["R2"],
                         "log_kappa_R2": m["log_kappa"]["R2"]})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    rows.sort(key=lambda r: r["zT_MAE_300_600K"])
    best = rows[0]
    pre = asdict(NNConfig(**PRETRAIN[best["pretrain"]]))
    cfg = asdict(replace(NNConfig(**pre), **{k: best[k] for k in FINETUNE[0]}))
    (HERE / "nn_tuning.json").write_text(json.dumps({"selected_on": "GroupKFold(5) by composition, training rows only",
                                                     "pretrain_config": pre, "best_config": cfg, "results": rows}, indent=2))
    print("best", best)
