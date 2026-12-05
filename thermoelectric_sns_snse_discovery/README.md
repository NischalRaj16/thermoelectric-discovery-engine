# SnS / SnSe co-doping discovery engine

Predicts electrical conductivity σ, Seebeck coefficient S and thermal conductivity κ for
dual- and triple-co-doped Pnma SnS and SnSe between 300 and 600 K, derives PF = S²σ and
zT = S²σT/κ, ranks candidate compositions, and runs inverse design down to precursor masses.

The physics, units and composition rules are in [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md),
which is a cleaned version of the original request with every correction listed in its section 9.
The modelling log, gate decisions and all figures are in [ml_pipeline/PIPELINE.md](ml_pipeline/PIPELINE.md).

## How well it works (read this first)

Measured on compositions the models never saw, grouped by composition:

| | zT MAE, 300-600 K |
|---|---|
| mean-value baseline (cross-validation) | 0.272 |
| consensus, cross-validation on 22 training compositions | 0.127 |
| consensus, one-time test on 5 held-out compositions | **0.243** |

The test number is the honest one. Treat a predicted zT as ±0.25. Thermal conductivity is
learned well, conductivity moderately, and the Seebeck coefficient worst. Every n-type (Bi, Sb)
candidate is predicted p-type, so the screen marks those `sign_mismatch=True`. They stay in the ranked output: filter them out before using the list. There are no
triple-co-doped rows and only 23 SnS rows in the training data: those predictions are
extrapolations and are labelled as such.

## Layout

```
data/raw/ESTM_Dataset/estm_clean_4830.csv            (not in git; loader tested on a fixture only)
data/raw/sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx   (not in git; validated on the real file)
data/processed/        merged dataset, features, frozen split (not in git)
config/crystallinity_overrides.csv   DOI -> single crystal / axis tags
src/01_data_pipeline.py      merge, de-duplicate (ESTM is a subset of sysTEm), SI units, audits
src/02_physics_features.py   80 features: element statistics, Γ_M, Γ_R, site fractions, T, crystal/axis
src/03_ml_transfer.py        GroupKFold: baselines, XGBoost transfer, CatBoost weighted transfer
src/04_dl_pinn_transfer.py   physics-constrained NN (Wiedemann-Franz + zT-identity losses), 2-stage
src/05_forward_screening.py  enumerate valid candidates, consensus prediction, rank, flag
src/06_inverse_design.py     differential evolution per dopant family, x/y/z, n, precursor masses
src/app_cli.py               predict | calc-x | calc-y | precursors | screen | inverse | (menu)
src/tesd/                    the library the scripts call
ml_pipeline/                 split, evaluation, error analysis, final test, figures
models/ml_transfer, models/dl_transfer_pinn, outputs/   (generated, not in git)
```

## Run

```bash
cd thermoelectric_sns_snse_discovery
pip install -r requirements.txt
# put sysTEm_dataset.xlsx (and estm_clean_4830.csv if you have it) under data/raw/ as above
python src/01_data_pipeline.py
python src/02_physics_features.py
python ml_pipeline/run_prep.py          # freezes the grouped test split, once
python src/03_ml_transfer.py
python src/04_dl_pinn_transfer.py
python ml_pipeline/run_eval.py          # cross-validation comparison and figures
python src/05_forward_screening.py
python src/06_inverse_design.py --host SnSe --maxiter 10
python -m pytest -q tests
```

`ml_pipeline/run_final.py` scores the frozen test set and refuses to run a second time; that is
deliberate. Retraining on new data starts again from step 1 with a new test split.

CLI examples:

```bash
python src/app_cli.py predict "Sn0.97Na0.03Se0.9S0.1" --crystal single --axis b
python src/app_cli.py calc-x --n 2e19 --dopant Na --host SnS --eta 0.3
python src/app_cli.py calc-y --gamma 0.02 --host SnS --alloy Se
python src/app_cli.py precursors "Sn0.97Na0.03Se" --mass 10
```

## Synthetic fixture

`tesd.synthetic.make_fixture()` makes a small made-up dataset so tests run without the real
files. Every row is marked `is_synthetic=True`, models trained on it are marked in
`models/run_meta.json`, and `Predictor` refuses to load them unless `--allow-synthetic` is given,
in which case every output row says `SYNTHETIC-FIXTURE (not a prediction)`.

## Data credits

sysTEm: Integr. Mater. Manuf. Innov. 15, 181 (2026), doi:10.1007/s40192-026-00446-5.
ESTM: npj Comput. Mater. (2022), doi:10.1038/s41524-022-00897-2.
Element properties: vendored `elements.py` by Christoph Gohlke (BSD-3), see THIRD_PARTY_NOTICES.md.
