# SnS / SnSe co-doping discovery engine

Predicts electrical conductivity σ, Seebeck coefficient S and thermal conductivity κ for
dual- and triple-co-doped Pnma SnS and SnSe between 300 and 600 K, derives PF = S²σ and
zT = S²σT/κ, ranks candidate compositions, and runs inverse design down to precursor masses.

The physics, units and composition rules are in [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md),
which is a cleaned version of the original request with every correction listed in its section 9.
The modelling log, gate decisions and all figures are in [ml_pipeline/PIPELINE.md](ml_pipeline/PIPELINE.md).

## How well it works (read this first)

Data v2: sysTEm + ESTM + Starrydata2 + Fakhri 2026 (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)),
2,132 SnS/SnSe rows from 55 papers. zT MAE in 300-600 K:

| | v1 (sysTEm only) | v2 (all sources) |
|---|---|---|
| mean-value baseline | 0.272 | 0.316 (CV) / 0.322 (test) |
| deployed consensus, cross-validation by composition | 0.127 | 0.159 |
| deployed consensus, one-time test, all 9 test papers | 0.243 (5 compositions) | 0.163 (369 rows; one paper partly leaked, see below) |
| same test, the 26 compositions never seen in training | | 0.215 |
| **same test, the 8 papers never seen in training (headline)** | | **0.183** (baseline 0.339) |

**Leak found after the test.** Nine non-SnS/SnSe rows (`Na0.01(Sn0.8Pb0.2)0.99Se`, Starrydata2
clean 50 K) from one test paper, 10.1021/jacs.7b05881, were left in the source training set. The
split now removes every row of a test paper from training. Scored on the 8 untouched papers the
test MAE is 0.183 (that one paper alone scored 0.098), so 0.183 is the honest headline number.
The models were not retrained and the test was not re-run: a second evaluation needs a new agreed
test strategy.

The v2 test is one-time and DOI-grouped: papers absent from the training target rows (one paper, jacs.7b05881, had 9 non-target rows in training; the split now excludes those). Treat a
predicted zT as about ±0.2. The Seebeck sign is right on 90 % of test rows and 81 % of n-type rows
(v1: every n-type candidate came out p-type); 889 of 1,984 n-type screening candidates are still
predicted p-type and keep `sign_mismatch=True`, so filter them before using the list. Br-doped
n-type SnSe is the worst test case (zT MAE about 0.7). Triple-co-doped rows are essentially
absent from the data, so triple candidates are extrapolations and are labelled as such. The
physics-constrained NN is trained and reported but left out of the deployed consensus
(`models/deploy.json`), because on the larger data it lost to the tree models in cross-validation.

## Layout

```
data/raw/ESTM_Dataset/estm_clean_4830.csv            (not in git)
data/raw/starrydata2/, data/raw/source_data/        (not in git; optional extra sources, docs/DATA_SOURCES.md)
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
Starrydata2 (NIMS), CC BY 4.0; clean 50 K table via teMatDb (Ryu et al., arXiv:2505.19150).
Fakhri et al., Nat. Commun. 17, 10803 (2026), doi:10.1038/s41467-026-77691-x (source data).
Element properties: vendored `elements.py` by Christoph Gohlke (BSD-3), see THIRD_PARTY_NOTICES.md.
