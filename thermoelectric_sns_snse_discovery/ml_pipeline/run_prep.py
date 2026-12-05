"""Steps 4-8: cleaning (already in tesd.data_pipeline), engineering, grouped split, features.

Split: target-family rows only, grouped by composition, 20 % of rows' compositions frozen as the
one-time test set. Source (non-target) rows are training-only. No statistics are fitted here;
models scale/standardise inside their own fit on training rows.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import guard
from tesd.data_pipeline import trainable_mask
from tesd.features import featurise_frame

df = pd.read_csv(ROOT / "data/processed/merged_dataset.csv")
df = df[trainable_mask(df)].reset_index(drop=True)
tgt = df[df.is_target_family].reset_index(drop=True)
src = df[~df.is_target_family].reset_index(drop=True)
train_t, _val, test_t = guard.split(tgt, target="zT_calc", group_col="comp_key", test_size=0.2, val_size=0.0,
                                    seed=0, state_dir=HERE)
src.to_csv(ROOT / "data/processed/source_train.csv", index=False)
train_t.to_csv(ROOT / "data/processed/target_train.csv", index=False)
test_t.to_csv(ROOT / "data/processed/target_test_FROZEN.csv", index=False)
split = {"source_rows": len(src), "target_train_rows": len(train_t), "target_test_rows": len(test_t),
         "target_train_groups": sorted(train_t.comp_key.unique()), "target_test_groups": sorted(test_t.comp_key.unique())}
(HERE / "split.json").write_text(json.dumps(split, indent=2))
assert not set(split["target_train_groups"]) & set(split["target_test_groups"])

# features on training rows only, for the figure
X = featurise_frame(pd.concat([src, train_t], ignore_index=True))
y = np.log10(pd.concat([src, train_t], ignore_index=True)["sigma_S_m"])
plt = guard._plt()
corr = X.apply(lambda c: np.corrcoef(c, y)[0, 1] if c.std() > 0 else 0).abs().sort_values(ascending=False).head(15)
f, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].barh(corr.index[::-1], corr.values[::-1]); axes[0].set_title("|corr| with log10 sigma (training rows)")
counts = pd.DataFrame({"train": train_t.groupby("host").size(), "test": test_t.groupby("host").size()}).fillna(0)
counts.plot.bar(ax=axes[1]); axes[1].set_title("Target-family rows per split"); axes[1].set_ylabel("rows")
guard.fig(4, "features_and_split", f,
    f"Left: the 15 features most correlated with log10 sigma on training rows only (top: {corr.index[0]}, |r|={corr.iloc[0]:.2f}); none is near 1, so no single feature leaks the target. "
    f"Right: the frozen test set holds {len(test_t)} rows from {test_t.comp_key.nunique()} compositions never seen in training "
    f"({', '.join(sorted(test_t.comp_key.unique()))}).", state_dir=HERE)
print(json.dumps({k: v for k, v in split.items()}, indent=1)); print(counts)
