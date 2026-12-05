"""Step 04: physics-constrained NN, stage 1 on source rows, stage 2 fine-tune on target,
evaluated with the same GroupKFold as step 03.

    python src/04_dl_pinn_transfer.py [--fast]

Writes models/dl_transfer_pinn/{model.pt, cv_metrics.json, oof_nn.csv}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.ml_transfer import metrics_block  # noqa: E402
from tesd.pinn import NNConfig, PhysicsNN  # noqa: E402
from tesd.training_data import load_split  # noqa: E402


def run(split, out_dir: Path, cfg: NNConfig, n_splits: int = 5, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = list(split.Xs.columns)
    log("stage 1: pretraining on source rows (shared by all folds; source holds no target rows)")
    base = PhysicsNN(feats, cfg).pretrain(split.Xs, split.Ys, split.Ys["zT"])
    g = split.groups.values
    k = min(n_splits, len(np.unique(g)))
    oof = pd.DataFrame(index=split.Xt.index, columns=["log_sigma", "S_uV", "log_kappa"], dtype=float)
    oof_pre = oof.copy()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(split.Xt, groups=g)):
        tr_i, te_i = split.Xt.index[tr], split.Xt.index[te]
        m = base.clone().finetune(split.Xt.loc[tr_i], split.Yt.loc[tr_i], split.Yt.loc[tr_i, "zT"])
        oof.loc[te_i] = m.predict(split.Xt.loc[te_i]).values
        oof_pre.loc[te_i] = base.predict(split.Xt.loc[te_i]).values
        log(f"  fold {fold + 1}/{k} done")
    T = split.Xt["T_K"].values
    res = {"k_folds": k, "metrics": {"nn_pretrain_only": metrics_block(split.Yt, oof_pre, T),
                                     "nn_finetuned": metrics_block(split.Yt, oof, T)},
           "history_pretrain_last": base.history["pretrain"][-1]}
    (out_dir / "cv_metrics.json").write_text(json.dumps(res, indent=2))
    oof.assign(T_K=T, comp_key=split.groups).to_csv(out_dir / "oof_nn.csv", index=False)
    final = base.clone().finetune(split.Xt, split.Yt, split.Yt["zT"])
    final.trained_on_synthetic = bool(split.synthetic)
    final.save(out_dir / "model.pt")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    cfg = NNConfig().fast() if a.fast else NNConfig()
    res = run(load_split(ROOT), ROOT / "models/dl_transfer_pinn", cfg)
    for s, m in res["metrics"].items():
        print(f"{s:18s} zT MAE {m['zT_derived']['MAE']:.3f}  R2 {m['zT_derived']['R2']:.3f} | "
              f"logσ R2 {m['log_sigma']['R2']:.3f}  S MAE {m['S_uV']['MAE']:.1f}  logκ R2 {m['log_kappa']['R2']:.3f}")


if __name__ == "__main__":
    main()
