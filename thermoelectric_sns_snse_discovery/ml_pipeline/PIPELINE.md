# ML pipeline log: SnS/SnSe transport prediction

Spec: docs/BUILD_SPEC.md. Data: sysTEm v1 (public, MIT) downloaded for validation; ESTM
(`estm_clean_4830.csv`) not available in this session, loader written and unit-tested.

## Steps

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | 8,650 sysTEm rows; 73 exact within-source duplicates dropped; 249 mixed formulas (`+ wt%`) excluded; 140 rows violate Wiedemann-Franz (kappa <= L(S) sigma T) and are excluded; 7,567 trainable. `data_profile.json`, `data_report.json` |
| 2 | EDA | done | target family (SnS/SnSe, Sn site >= 0.80) = 257 trainable rows, 27 compositions, 11 papers, SnS only 28 rows; 0 triple-co-doped rows; 31 single-crystal rows (DOI-tagged). Figures below |
| 3 | Prediction contract | approved-gate | see Contract |
| 4 | Data cleaning | done | unit harmonisation to SI, mixed-formula exclusion (249), WF-violating rows excluded (140), zT self-consistency audit (0 flagged at 20 %), within-sysTEm duplicates dropped (73) | rules already implemented in `tesd.data_pipeline` (unit harmonisation, mixed-formula exclusion, zT and WF audits, de-dup) |
| 5 | Data engineering | done | one row per (composition, crystallinity, axis, T); DOI-based crystallinity tags; sigma-rank axis inference for Zhao 2016 |
| 6 | Split | done | guard.split grouped by composition on target-family rows: train 206 rows / 22 compositions, frozen test 51 rows / 5 compositions; 7,310 source rows training-only. `split.json` |
| 7 | Feature engineering | done | 80 features: Magpie-style stats (11 element properties x 5), gamma_M, gamma_R, site fractions, dVEC, crystallinity/axis, T, 1/T. No fitted statistics |
| 8 | Preprocessing | done | trees use raw features; the NN standardises inside its fit on training rows only |
| 9 | Baseline | done | mean predictor zT MAE 0.458 (0.272 in 300-600 K); ridge 0.701 (worse than mean) |
| 10 | Training | done | source_only, target_only, xgb_warmstart, xgb_transfer (stacked), cat_weighted, physics-constrained NN; GroupKFold(5) on 22 train compositions. `cv_comparison.csv` |
| 11 | Tuning | done (none) | hyperparameters fixed in code before evaluation; one structural change after the first CV run: XGBoost warm start failed (zT MAE 7.6) and a stacked transfer was added; the warm start stays reported |
| 12 | Evaluation | done | OOF zT MAE 300-600 K: NN 0.122, consensus 0.127, cat_weighted 0.143, xgb_transfer 0.156, target_only 0.167, mean 0.272. Seebeck is weak for all models (best MAE 61 uV/K) |
| 13 | Error analysis | done | OOF consensus error rises with T (0.09 below 300 K to 0.47 at 700 K and above); worst composition undoped Se-rich SnSe (MAE 0.77); model spread vs error r=0.46. `error_by_composition.csv` |
| 14 | Final test | done | touched once: consensus zT MAE 0.323 (all T, 51 rows), 0.243 in 300-600 K (30 rows); per composition 0.03 to 0.49; Seebeck sign right on all test rows. Worse than OOF (0.127): see Gate D |
| 15 | Deployment | done (local) | `tesd.predictor.Predictor` loads ensemble + NN + domain model; refuses synthetic-trained models; CLI `src/app_cli.py`. Reload reproduces NN predictions (tests/test_ml.py) |
| 16 | Monitoring | done (plan) | see Wrap-up |

## Contract (step 3)

- **Targets:** log10 sigma [S/m], Seebeck S [uV/K] (signed), log10 kappa [W/(m K)], each measured
  on a bulk sample at temperature T. zT is derived as S^2 sigma T / kappa (not modelled as a fourth
  free target; a direct zT model is a cross-check only).
- **Prediction unit:** one (composition, crystallinity, axis, T) point.
- **Population:** Pnma SnS / SnSe with Sn-site fraction >= 0.80 and host anion >= 0.75
  (target domain). All other stoichiometric experimental rows are the transfer source.
- **Information available at prediction time:** nominal composition, crystallinity and axis
  tags, T. Nothing measured.
- **Objective:** rank candidate co-doped compositions by predicted zT over 300-600 K, with an
  honest error bar.
- **Metric:** primary = MAE of derived zT on held-out compositions (target domain, 300-600 K and
  all T reported separately); secondary = MAE and R^2 per transport target.
- **Split:** grouped by composition (`comp_key`). Test = about 20 % of target compositions,
  frozen, touched once. Model selection = GroupKFold on the remaining target compositions.
  Source rows are training-only.
- **Constraints:** never pool computed (constant-tau) data; triple-co-doped and SnS-heavy
  predictions flagged as extrapolation; no metric reported in-sample.
- **Known limits:** 27 target compositions is small; R^2 per fold will be noisy; reported with spread.

## Gate log

- Gate A: approved 2026-12-05
- Override: Gate B - user approved skipping to training 2026-12-05 - reason: Raj chose "Approve, run to the end" on the decision card; gate reports go into the PR for review afterwards instead of pausing before each phase
- Override: Gate C - user approved running the one-time final test without a pause 2026-12-05 - reason: same decision card ("Approve, run to the end"); evaluation and test results are reported in the PR

- Gate D: wrap-up 2026-12-05 (report below; reviewed by the user in the PR)

## Wrap-up (Gate D)

- **Held-out result.** The one-time test on 5 unseen compositions gave zT MAE 0.243 in 300-600 K,
  about twice the out-of-fold estimate (0.127) and only a little better than the out-of-fold mean
  baseline (0.272). Two compositions drive it: Na0.015 SnSe (measured zT up to 3.08, the highest in
  the target data, MAE 0.49) and the only SnS-host test composition S0.455Se0.045Sn0.5 (MAE 0.40).
  The three Cd/Pb/Zn-doped SnSe compositions are predicted well (MAE 0.03 to 0.34).
- **What this means for screening.** Rankings separate broad classes (single crystal vs
  polycrystal, Na-doped vs undoped) but differences under about 0.25 zT are not resolved.
  Every n-type (Bi/Sb) candidate is predicted p-type: the data has too few n-type SnSe rows,
  so the screen marks them `sign_mismatch=True`; they remain in the ranked file and must be filtered out.
- **Known pipeline caveat (from review, not yet applied).** The de-duplication key
  (DOI, composition, T, σ to 3 significant figures) can merge two genuinely different
  measurements. On the real sysTEm file a finer key (adding S and κ) changes 2 source rows and
  no target rows. It is left for the next retrain so the reported models match the data they
  were trained on.
- **Monitoring and retraining.** Retrain when (a) the ESTM file or a new sysTEm release is added,
  (b) new SnS/SnSe papers add more than about 5 compositions, or (c) a synthesised candidate's
  measured zT differs from the prediction by more than 0.3. Watch: share of candidates flagged
  out-of-domain, model spread, and sign mismatches. Retraining reruns steps 1-14 with a new frozen
  test set (the current one is used up).

Model rationale:
- traits: regression (3 transport targets, zT derived), 7,567 trainable rows overall but only 257 target-family rows in 27 composition groups, repeated entities (composition), no datetime
- baseline: per-target mean predictor (dummy) and ridge regression on the same features, trained on target-family training rows
- candidates: XGBoost with source-then-target warm start; CatBoost with target sample weights; physics-constrained MLP pretrained on 7.3k source rows and fine-tuned on target (the user's spec asks for it; judged against the boosters and baselines, not assumed better)
- ruled out: random row splits (same composition at many temperatures would leak); deep nets trained on target rows alone (206 rows); pooling computed transport data (none used)
- metric: MAE of derived zT on held-out compositions (primary); MAE and R2 per transport target (secondary)

## Figures
- Figure 01_missingness.png: 5 of 12 columns have missing values; worst is zT_calc at 7.3%.
- Figure 02_target_balance.png: zT_calc ranges 4.6e-10 to 3.08 with median 0.282; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 5 numeric features; 3 are strongly skewed (sigma_S_cm, kappa_W_mK, is_single_crystal), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with zT_calc: T_K (0.39); anything above 0.95 is a leakage suspect.
- Figure 02_target_family_transport_vs_t.png: Measured sigma, S and kappa vs T for the 257 trainable SnS/SnSe rows (27 compositions, 11 papers). SnS has only 28 rows, so SnS predictions lean on transfer from SnSe and the wider dataset.
- Figure 02_doping_class_coverage.png: Rows per doping class: single=180, pure=53, dual=24. There are no triple-co-doped rows at all, so every triple candidate the screen ranks is an extrapolation and must be flagged.
- Figure 02_temperature_coverage.png: 150 of 257 target rows lie in the 300-600 K window (green). Training uses all temperatures; predictions are only reported in the window.
- Figure 04_features_and_split.png: Left: the 15 features most correlated with log10 sigma on training rows only (top: mp_eleneg_avgdev, |r|=0.39); none is near 1, so no single feature leaks the target. Right: the frozen test set holds 51 rows from 5 compositions never seen in training (Cd0.0075Pb0.005Se0.5Sn0.4875, Cd0.0175Pb0.005Se0.4988Sn0.4788, Na0.015Se0.5013Sn0.4837, Pb0.01Se0.5Sn0.485Zn0.005, S0.455Se0.045Sn0.5).
- Figure 12_cv_model_comparison.png: Out-of-fold zT error on compositions each model never saw, 300-600 K. Best: nn_finetuned (MAE 0.122) vs mean baseline 0.272. The XGBoost warm-start variant is left off the chart: its MAE was 12.2, a failure recorded in the PR. Source-only and ridge do worse than the mean baseline, so transfer only helps once target rows are used.
- Figure 12_oof_parity.png: Predicted vs measured zT for held-out compositions. The mean baseline is a flat line. Target-only XGBoost collapses to near-zero zT for one held-out composition family (points along the x-axis); the transfer models and the consensus follow the diagonal and under-predict the highest zT (>1.5, mostly above 600 K), which come from very few compositions.
- Figure 12_oof_transport_targets.png: Per-target parity. kappa is learned well (R2 up to 0.84); sigma moderately (best R2 0.33); the Seebeck coefficient is the weak link (best MAE 61 uV/K), including sign errors that zT = S^2 sigma T / kappa hides. Screening therefore flags candidates whose predicted S sign disagrees with the dopant type.
- Step 14 final test: zT_MAE=0.3230 (touch 1, 2026-12-05)
- Figure 13_error_slices.png: Consensus out-of-fold error by temperature, number of extra elements, host, and against the model spread. Error grows with T (MAE 0.09 below 300 K to 0.47 at 700 K and above) because zT grows with T. SnS has only 23 training rows. Worst composition: Se0.4872Sn0.5128 (MAE 0.77, measured zT up to 0.04). Model spread correlates with error at r=0.46, so it is a usable (rough) warning, not a calibrated interval.
