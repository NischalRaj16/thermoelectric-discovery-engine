"""Load the frozen split written by ml_pipeline/run_prep.py into model-ready arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json
import os

import pandas as pd

from .dft_descriptors import DFT_FEATURES
from .features import featurise_frame
from .ml_transfer import make_targets

# Optional feature groups. featurise_frame always computes them; training keeps only the enabled
# ones, and every saved model records its own feature list, so prediction follows the model.
# Set in config/feature_groups.json, or TESD_FEATURE_GROUPS="vacancy,dft" ("" = none) to override.
GROUP_COLUMNS = {"vacancy": ["v_Sn"], "dft": list(DFT_FEATURES)}
CONFIG = Path(__file__).resolve().parents[2] / "config" / "feature_groups.json"


def enabled_groups() -> list:
    env = os.environ.get("TESD_FEATURE_GROUPS")
    if env is not None:
        return [g for g in env.split(",") if g]
    if CONFIG.exists():
        return [g for g, on in json.loads(CONFIG.read_text()).items() if on and g in GROUP_COLUMNS]
    return []


def select_features(X: pd.DataFrame) -> pd.DataFrame:
    on = set(enabled_groups())
    drop = [c for g, cols in GROUP_COLUMNS.items() if g not in on for c in cols if c in X]
    return X.drop(columns=drop)


@dataclass
class Split:
    Xs: pd.DataFrame
    Ys: pd.DataFrame
    Xt: pd.DataFrame
    Yt: pd.DataFrame
    groups: pd.Series
    target_train: pd.DataFrame
    source: pd.DataFrame
    synthetic: bool


def load_split(root) -> Split:
    p = Path(root) / "data/processed"
    src = pd.read_csv(p / "source_train.csv")
    tgt = pd.read_csv(p / "target_train.csv")
    return frames_to_split(src, tgt)


def frames_to_split(src: pd.DataFrame, tgt: pd.DataFrame) -> Split:
    src = src.reset_index(drop=True)
    tgt = tgt.reset_index(drop=True)
    Xs, Xt = select_features(featurise_frame(src)), select_features(featurise_frame(tgt))
    Xt = Xt[Xs.columns]
    synthetic = bool(src.get("is_synthetic", pd.Series([False])).any() or
                     tgt.get("is_synthetic", pd.Series([False])).any())
    return Split(Xs, make_targets(src), Xt, make_targets(tgt), tgt["comp_key"], tgt, src, synthetic)
