"""Step 02: build the feature matrix from data/processed/merged_dataset.csv.

    python src/02_physics_features.py

Writes data/processed/features.parquet-equivalent CSV (features.csv) for the
trainable rows, plus targets.csv. Feature definitions: BUILD_SPEC.md 7.1.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.data_pipeline import trainable_mask  # noqa: E402
from tesd.features import featurise_frame  # noqa: E402


def main():
    df = pd.read_csv(ROOT / "data/processed/merged_dataset.csv")
    df = df[trainable_mask(df)].reset_index(drop=True)
    X = featurise_frame(df)
    meta = df[["comp_key", "doi", "host", "is_target_family", "is_single_crystal", "axis",
               "crystallinity_source", "T_K", "sigma_S_m", "S_V_K", "kappa_W_mK", "zT_calc"]]
    X.to_csv(ROOT / "data/processed/features.csv", index=False)
    meta.to_csv(ROOT / "data/processed/meta.csv", index=False)
    print(f"features: {X.shape[0]} rows x {X.shape[1]} columns "
          f"({int(meta.is_target_family.sum())} target-family rows)")


if __name__ == "__main__":
    main()
