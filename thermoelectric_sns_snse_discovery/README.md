# SnS / SnSe co-doping discovery engine

Predicts electrical conductivity σ, Seebeck coefficient S and thermal conductivity κ for
dual- and triple-co-doped Pnma SnS and SnSe between 300 and 600 K, derives PF = S²σ and
zT = S²σT/κ, ranks candidate compositions, and runs inverse design down to precursor masses.

The physics, units and composition rules are in [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md),
which is a cleaned version of the original request with every correction listed in its section 9.
The modelling log, gate decisions and all figures are in [ml_pipeline/PIPELINE.md](ml_pipeline/PIPELINE.md).

## How well it works (read this first)

Data: sysTEm + ESTM + Starrydata2 + Fakhri 2026 (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)),
2,132 SnS/SnSe rows from 55 papers. zT MAE in 300-600 K. Each test was scored once on papers
that no earlier model had trained on; v1 and v2 records are kept as `*_v1.*` / `*_v2.*`.

| | v1 (sysTEm only) | v2 (all sources) | **v3 (current)** |
|---|---|---|---|
| mean-value baseline (test) | 0.272 | 0.322 | 0.340 |
| deployed consensus, cross-validation by composition | 0.127 | 0.159 | 0.138 |
| deployed consensus, one-time test | 0.243 (5 compositions) | 0.183 (8 clean papers) | **0.251** (8 papers, 235 rows) |
| same test, compositions never seen in training | | 0.215 | 0.316 |
| same test, without the one outlier paper | | | 0.135 (7 papers) |

**v3 is the current model and test.** After a leak was found in the v2 test (nine source rows of
one test paper had stayed in training), everything was retrained on a fresh split: 25 % of the rows
of new papers that no earlier test had scored, grouped by DOI, with no row of a test paper in
training. The neural network was retuned on cross-validation before the test and now is part of
the deployed consensus (`models/deploy.json`).

Most of the v3 test error comes from one paper, 10.1021/jacs.8b12450 (Na + Te co-doped SnSe):
its measured zT is 0.76 at 300 K rising to 1.37 at 600 K, while the model predicts 0.09-0.43
(MAE 0.834). The samples are listed as bulk with density and grain size, so probably
polycrystalline, and their room-temperature zT is far above comparable training data. A second
paper, 10.1038/ncomms13713, scores 0.372. The other six papers score 0.03-0.12. Nothing was
changed after the test. In short: the model is about ±0.15 on systems like its training data and
can miss badly (by a factor of 3-5 in zT) on an unusually good new material, which is exactly
the case a discovery engine cares about. Treat high-ranked candidates as hypotheses to test, not
predictions.

The Seebeck sign is right on 99.5 % of v3 test rows and 96 % of n-type rows (v1: every n-type
candidate came out p-type). Candidates whose predicted S sign disagrees with the dopant type keep
`sign_mismatch=True`; filter them before using the list. In the v3 screen that is 1,174 of 1,984
n-type candidates (v2: 889), so the good sign agreement on measured test rows does not carry over
to most untested n-type compositions. Triple-co-doped rows are essentially
absent from the data, so triple candidates are extrapolations and are labelled as such.

## Device efficiency (step 07)

`src/07_device_efficiency.py` turns the predicted σ(T), S(T), κ(T) of the top 30 screening
candidates (sign mismatches excluded) into the maximum conversion efficiency and power of one
leg (default 3.5 × 3.5 × 7 mm, 300 → 600 K). `tesd/device.py` solves the 1D heat equation with
Joule and Thomson heat; it ignores contact resistance and heat leaks, so read it as an upper
bound for that material. Every deployed model is run separately, so each candidate carries an
efficiency spread.

It was checked against TEGNet (Li et al., *Nature* 2026, [doi 10.1038/s41586-026-10223-1](https://doi.org/10.1038/s41586-026-10223-1),
Apache-2.0), whose emulators are fitted to finite-element runs. TEGNet cannot score new
materials (each emulator is tied to one property curve), so it is used only as a reference:
on its own SnSe and SnS curves the two agree within a median 5 % (SnSe) and 1.5 % (SnS) on
maximum efficiency, and within 0.3 % on heat flow against the finite-element data
(`ml_pipeline/run_device_check.py`, `device_check.json`, figure 17).

Current result: the top candidates (Na-doped SnSe-SnS alloys, all out of domain) reach
12-15 % predicted leg efficiency, with a spread of about ±3.5 points across models. For
scale, TEGNet's own SnSe curve, a record single-crystal-like material, gives 16.3 % with the
same leg. The zT prediction error, not the device model, is the main uncertainty.

## Optional inputs and outputs

- **Sn vacancy.** A formula with fewer cations than anions (e.g. `Sn0.97Na0.01Se`) is read as a
  Sn-site vacancy of 2 %, within 0-3 %. A cation excess is not treated as a vacancy. Screen
  vacancies with `python src/05_forward_screening.py --vacancies 0 0.01`; step 06 takes
  `--vacancy` to add it as a design variable, and step 07 follows whatever step 05 screened.
- **Plots.** `python src/app_cli.py predict "Sn0.97Na0.03Se" --plot out.png` draws σ, S, κ and zT
  against T, with each model and the zT spread band.
- **Materials Project context.** `--mp` on `predict` and on step 05 adds the host's energy above
  hull and the stable dopant-containing phases of the candidate's chemical system (possible
  secondary phases). MP has no entry for a dilute doped composition, so this is synthesis context,
  not a stability verdict for the candidate. It needs your own key in `MP_API_KEY` or in a
  `.mp_api_key` file at the repository root (gitignored); answers are cached in
  `config/mp_cache_systems.json`. Without a key every field is empty and `mp_status` says why.
- **Feature groups.** `config/feature_groups.json` switches the optional `vacancy` (v_Sn) and
  `dft` (KRICT band descriptors, read in place from `1_predicting_new_compositions/`) feature
  groups for training. Both are off: in cross-validation (`ml_pipeline/run_feature_ablation.py`)
  v_Sn changed zT MAE from 0.156 to 0.154 and DFT made it worse (0.164), and both made the
  Seebeck error worse. Models trained with a group record it and refuse to load without it.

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
src/07_device_efficiency.py  1D single-leg generator efficiency for the top candidates (tesd/device.py)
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
python src/07_device_efficiency.py --top 30 --Th 600 --Tc 300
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
