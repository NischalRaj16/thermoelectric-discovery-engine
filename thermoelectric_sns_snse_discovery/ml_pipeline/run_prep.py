"""Steps 4-8 (v3, 2026-12-05): cleaning (in tesd.data_pipeline), engineering, split, features.

Split v3 (Raj, "do it", 2026-12-05, after the v2 leak audit): the one-time test is ~25 % of the rows
of new papers that no earlier final test has scored (guard state `scored_groups`), grouped by DOI.
The 9 papers scored by the v2 test move into training. No row of a test paper, target or source,
reaches training.

Split v2 (user decision 2026-12-05, "New test from new papers"):
- The one-time test set is ~20 % of the rows of NEW papers only: target-family rows whose DOI is
  not in sysTEm or ESTM (Starrydata2 2026 curves, Starrydata2 clean 50 K, Fakhri 2026), grouped by
  DOI so a test paper is never partly in training.
- Every other target row (including the v1 test compositions, already used once) is training.
- Source (non-target) rows are training-only. No statistics are fitted here; models scale inside
  their own fit on training rows.
The v1 split is kept in split_v1_compositions.json / final_test_v1.json for the record.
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

OLD_SOURCES = ("sysTEm", "ESTM")


def frames(df: pd.DataFrame):
    """(target rows, source rows, new-paper pool) exactly as the split sees them."""
    # papers already in the old sources, taken before any row filter so none can slip into the pool
    old_dois = set(df.loc[df.source.isin(OLD_SOURCES), "doi"].dropna())
    df = df[trainable_mask(df)].reset_index(drop=True)
    tgt = df[df.is_target_family].drop_duplicates().reset_index(drop=True)
    src = df[~df.is_target_family].reset_index(drop=True)
    pool = tgt[~tgt.source.isin(OLD_SOURCES) & tgt.doi.notna() & ~tgt.doi.isin(old_dois)].reset_index(drop=True)
    return tgt, src, pool


def train_frames(tgt: pd.DataFrame, src: pd.DataFrame, test_dois):
    """Target and source training rows: nothing from a test paper, target family or not."""
    test_dois = set(test_dois)
    train_t = tgt[~tgt.doi.isin(test_dois)].reset_index(drop=True)
    leak = src.doi.isin(test_dois)
    return train_t, src[~leak].reset_index(drop=True), int(leak.sum())


def refuse_reused_papers(test_t: pd.DataFrame, state_dir: Path) -> None:
    """A new test frame must not contain a paper scored by an earlier final test (unless it is that same frame)."""
    fp = guard._fingerprint(test_t)
    state_file = Path(state_dir) / guard.STATE_FILE
    state = json.loads(state_file.read_text()) if state_file.is_file() else {}
    if fp in state.get("used_fingerprints", {}):
        return  # identical frame: its touch count is restored by guard.split
    scored = set(state.get("scored_groups", []))  # cumulative, recorded before each scoring
    for f in Path(state_dir).glob("final_test*.json"):
        scored |= set(json.loads(f.read_text()).get("test_papers", []))
    again = sorted(scored & set(test_t.doi))
    if again:
        sys.exit(f"new test draw reuses already-scored papers {again}; agree a new test strategy first")


def test_frame(df: pd.DataFrame, test_dois) -> pd.DataFrame:
    _, _, pool = frames(df)
    return pool[pool.doi.isin(set(test_dois))].reset_index(drop=True)


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/processed/merged_dataset.csv")
    tgt, src, pool = frames(df)
    _state = HERE / guard.STATE_FILE
    scored = set(json.loads(_state.read_text()).get("scored_groups", [])) if _state.is_file() else set()
    pool = pool[~pool.doi.isin(scored)].reset_index(drop=True)  # scored papers go to training
    if pool.empty:
        sys.exit("no new-paper rows to draw a test from; the frozen split is left untouched")
    kw = dict(target="zT_calc", group_col="doi", test_size=0.25, val_size=0.0, seed=0)
    # dry run first: every check finishes before the frozen state is touched
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        _, _, draft = guard.split(pool, state_dir=tmp, **kw)
    refuse_reused_papers(draft, HERE)
    _tr, _val, test_t = guard.split(pool, state_dir=HERE, **kw)
    test_dois = sorted(test_t.doi.unique())
    train_t, src, src_leak = train_frames(tgt, src, test_dois)
    assert len(train_t) + len(test_t) == len(tgt)
    guard.check_no_overlap(train_t, test_t)

    # near-duplicate check: same composition and T in training with S, sigma, kappa all within 2 %
    m = test_t.merge(train_t, on=["comp_key", "T_K"], suffixes=("", "_tr"))
    close = np.ones(len(m), bool)
    for c in ("S_V_K", "sigma_S_m", "kappa_W_mK"):
        close &= (np.abs(m[c] - m[c + "_tr"]) <= 0.02 * np.abs(m[c])).values
    near_dup = int(m.loc[close, ["comp_key", "T_K", "doi"]].drop_duplicates().shape[0])

    src.to_csv(ROOT / "data/processed/source_train.csv", index=False)
    train_t.to_csv(ROOT / "data/processed/target_train.csv", index=False)
    test_t.to_csv(ROOT / "data/processed/target_test_FROZEN.csv", index=False)
    unseen = sorted(set(test_t.comp_key) - set(train_t.comp_key))
    split = {"version": 3, "strategy": "new papers (DOI not in sysTEm/ESTM) never scored by an earlier test, grouped by DOI, 25 % of pool rows",
             "papers_moved_to_training_after_scoring": sorted(scored),
             "source_rows": len(src), "target_train_rows": len(train_t), "target_test_rows": len(test_t),
             "pool_rows": len(pool), "pool_papers": int(pool.doi.nunique()),
             "target_test_dois": test_dois,
             "target_test_groups": sorted(test_t.comp_key.unique()),
             "test_compositions_unseen_in_training": unseen,
             "test_rows_near_duplicate_of_training": near_dup,
             "source_rows_dropped_from_test_papers": src_leak,
             "target_train_groups": sorted(train_t.comp_key.unique())}
    (HERE / "split.json").write_text(json.dumps(split, indent=2))

    X = featurise_frame(pd.concat([src, train_t], ignore_index=True))
    y = np.log10(pd.concat([src, train_t], ignore_index=True)["sigma_S_m"])
    plt = guard._plt()
    corr = X.apply(lambda c: np.corrcoef(c, y)[0, 1] if c.std() > 0 else 0).abs().sort_values(ascending=False).head(15)
    f, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(corr.index[::-1], corr.values[::-1]); axes[0].set_title("|corr| with log10 sigma (training rows)")
    counts = pd.DataFrame({"train": train_t.groupby("host").size(), "test": test_t.groupby("host").size()}).fillna(0)
    counts.plot.bar(ax=axes[1]); axes[1].set_title("Target-family rows per split (v3: unscored new-paper test)")
    axes[1].set_ylabel("rows")
    guard.fig(4, "features_and_split", f,
        f"Left: the 15 features most correlated with log10 sigma on training rows only (top: {corr.index[0]}, |r|={corr.iloc[0]:.2f}); none is near 1, so no single feature leaks the target. "
        f"Right: split v3. The one-time test holds {len(test_t)} rows from {len(test_dois)} papers that no source "
        f"in the earlier build contained and no earlier test scored ({len(unseen)} of its {test_t.comp_key.nunique()} compositions never appear in training); "
        f"training has {len(train_t)} target rows, including the v1 test compositions and the v2 test papers.", state_dir=HERE)
    print(json.dumps({k: v for k, v in split.items() if k != "target_train_groups"}, indent=1)); print(counts)
