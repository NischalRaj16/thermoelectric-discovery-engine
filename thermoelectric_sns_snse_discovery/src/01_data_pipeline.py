"""Step 01: merge ESTM + sysTEm, harmonise units, de-duplicate, tag.

    python src/01_data_pipeline.py

Reads data/raw/..., writes data/processed/merged_dataset.csv and
outputs/data_report.json. Either source may be missing; at least one is needed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tesd.data_pipeline import build_dataset, data_hash  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", default=ROOT / "data/raw/sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx")
    ap.add_argument("--estm", default=ROOT / "data/raw/ESTM_Dataset/estm_clean_4830.csv")
    ap.add_argument("--overrides", default=ROOT / "config/crystallinity_overrides.csv")
    ap.add_argument("--zt-tol", type=float, default=0.20)
    ap.add_argument("--out", default=ROOT / "data/processed/merged_dataset.csv")
    a = ap.parse_args(argv)
    for name, p in (("sysTEm", a.system), ("ESTM", a.estm)):
        print(f"{name:7s}: {'found' if Path(p).exists() else 'MISSING'}  {p}")
    df, rep = build_dataset(a.system, a.estm, a.overrides, a.zt_tol)
    rep["data_hash"] = data_hash(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/data_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
