"""Step 03: grouped out-of-fold evaluation of XGBoost / CatBoost transfer vs baselines,
then the final deployable ensemble.

    python ml_pipeline/run_prep.py      # once: frozen grouped split
    python src/03_ml_transfer.py [--fast]

Writes models/ml_transfer/{ensemble.joblib, domain.joblib, cv_metrics.json, oof_*.csv}
and models/run_meta.json.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.data_pipeline import data_hash  # noqa: E402
from tesd.ml_transfer import MLConfig, fit_final, grouped_oof, write_metrics  # noqa: E402
from tesd.screening import NearestNeighbourDomain  # noqa: E402
from tesd.training_data import load_split  # noqa: E402


def run(split, out_dir: Path, cfg: MLConfig, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"source rows {len(split.Xs)}, target rows {len(split.Xt)} in {split.groups.nunique()} compositions")
    res = grouped_oof(split.Xs, split.Ys, split.Xt, split.Yt, split.groups, cfg, log=log)
    write_metrics(res, out_dir / "cv_metrics.json")
    for s, df in res["oof"].items():
        df.assign(T_K=split.Xt["T_K"], comp_key=split.groups).to_csv(out_dir / f"oof_{s}.csv", index=False)
    # write the provenance first, so a failure below never leaves new models under old metadata
    meta = {"trained_on_synthetic": split.synthetic,
            "data_hash": data_hash(split.target_train) + "/" + data_hash(split.source),
            "n_source": len(split.Xs), "n_target": len(split.Xt),
            "features": list(split.Xs.columns)}
    (out_dir.parent / "run_meta.json").write_text(json.dumps(meta, indent=2))
    ens = fit_final(split.Xs, split.Ys, split.Xt, split.Yt, cfg,
                    meta={"trained_on_synthetic": split.synthetic})
    ens.save(out_dir / "ensemble.joblib")
    joblib.dump(NearestNeighbourDomain(split.Xt), out_dir / "domain.joblib")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="tiny models, for smoke tests")
    a = ap.parse_args(argv)
    res = run(load_split(ROOT), ROOT / "models/ml_transfer", MLConfig(fast=a.fast))
    print(f"\n{'strategy':14s} {'zT MAE':>8s} {'zT R2':>7s} {'zT MAE 300-600K':>16s} "
          f"{'logσ R2':>8s} {'S MAE':>7s} {'S R2':>6s} {'logκ R2':>8s}")
    for s, m in res["metrics"].items():
        w = m.get("zT_derived_300_600K", {}).get("MAE", float("nan"))
        print(f"{s:14s} {m['zT_derived']['MAE']:8.3f} {m['zT_derived']['R2']:7.3f} {w:16.3f} "
              f"{m['log_sigma']['R2']:8.3f} {m['S_uV']['MAE']:7.1f} {m['S_uV']['R2']:6.3f} {m['log_kappa']['R2']:8.3f}")


if __name__ == "__main__":
    main()
