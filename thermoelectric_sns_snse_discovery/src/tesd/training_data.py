"""Load the frozen split written by ml_pipeline/run_prep.py into model-ready arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .features import featurise_frame
from .ml_transfer import make_targets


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
    Xs, Xt = featurise_frame(src), featurise_frame(tgt)
    Xt = Xt[Xs.columns]
    synthetic = bool(src.get("is_synthetic", pd.Series([False])).any() or
                     tgt.get("is_synthetic", pd.Series([False])).any())
    return Split(Xs, make_targets(src), Xt, make_targets(tgt), tgt["comp_key"], tgt, src, synthetic)
