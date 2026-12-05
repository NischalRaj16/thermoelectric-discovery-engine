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
from tesd import extra_sources as xs  # noqa: E402
from tesd.composition import is_target_family, parse_formula  # noqa: E402


def _is_target(f):
    try:
        return is_target_family(parse_formula(str(f)))
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", default=ROOT / "data/raw/sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx")
    ap.add_argument("--estm", default=ROOT / "data/raw/ESTM_Dataset/estm_clean_4830.csv")
    ap.add_argument("--overrides", default=ROOT / "config/crystallinity_overrides.csv")
    ap.add_argument("--starry-dir", default=ROOT / "data/raw/starrydata2")
    ap.add_argument("--fakhri-dir", default=ROOT / "data/raw/source_data/fakhri2026_sns_naag")
    ap.add_argument("--no-extras", action="store_true", help="sysTEm + ESTM only (the first build)")
    ap.add_argument("--zt-tol", type=float, default=0.20)
    ap.add_argument("--out", default=ROOT / "data/processed/merged_dataset.csv")
    a = ap.parse_args(argv)
    for name, p in (("sysTEm", a.system), ("ESTM", a.estm)):
        print(f"{name:7s}: {'found' if Path(p).exists() else 'MISSING'}  {p}")
    extras, extra_rep = [], {}
    if not a.no_extras:
        sd = Path(a.starry_dir)
        if (Path(a.fakhri_dir) / "Figure 2.xlsx").exists():
            extras.append(xs.load_fakhri2026(a.fakhri_dir)); print("Fakhri 2026 source data: found")
        smp_f, cur_f = sd / "snsse_samples_20261116.csv.gz", sd / "snsse_curves_20261116.csv.gz"
        if smp_f.exists() != cur_f.exists():
            print(f"Starrydata2 SnS/SnSe curves: SKIPPED, need both {smp_f.name} and {cur_f.name}")
        elif smp_f.exists():
            cur, extra_rep["starrydata_snsse_20261116"] = xs.load_starrydata_curves(
                smp_f, cur_f, keep_composition=_is_target)
            extras.append(cur); print("Starrydata2 SnS/SnSe curves 2026-11-16: found")
        if (sd / "starrydata2_clean_50K.csv").exists():
            extras.append(xs.load_estm_format(sd / "starrydata2_clean_50K.csv", "Starrydata2:20250501_clean50K"))
            print("Starrydata2 clean 50 K table (2025-05-01): found")
    df, rep = build_dataset(a.system, a.estm, a.overrides, a.zt_tol, extras=extras)
    rep["extra_loaders"] = extra_rep
    rep["data_hash"] = data_hash(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/data_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
