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

- Override: final test - user approved a second evaluation 2026-12-05 - reason: Raj added new datasets and chose "New test from new papers": a fresh one-time test of ~20 % of the rows of papers absent from sysTEm/ESTM, grouped by DOI; the 5 v1 test compositions (already used once) move into training. v1 results kept in final_test_v1.json.

## Rerun v2 with new data (2026-12-05)

New sources (see docs/DATA_SOURCES.md): Starrydata2 SnS/SnSe curves (snapshot 2026-11-16), Starrydata2
clean 50 K table (2025-05 snapshot), Fakhri et al. 2026 source data; ESTM merged at paper level.
Steps 1-16 are rerun on the merged data under the same contract; results in the v2 rows below.

| # | Step | v2 result |
|---|---|---|
| 1-2 | Inspection, EDA | 91,350 rows merged; 89,471 trainable. Target family 2,132 rows / 144 compositions / 55 papers (v1: 257 / 27 / 11); SnS 309 rows (v1: 28); 342 single-crystal rows; dual-doped 296 rows, triple essentially none |
| 4 | Cleaning | as v1, plus: Starrydata films, non-experimental samples, two-curves-per-property samples and unknown element symbols excluded; Fakhri sheets read first block only |
| 5 | Engineering | paper-level ESTM drop (4,817 rows); extras de-duplicated at (DOI, composition) (2,914 rows) |
| 6 | Split v2 | test = 9 papers absent from sysTEm/ESTM, 369 rows (213 in 300-600 K, 175 n-type, 263 rows of 26 compositions never in training), DOI-grouped; train 1,763 target rows incl. v1 test; 87,339 source rows. 1 test row has a near-duplicate (same composition and T, S/sigma/kappa within 2 %) in training |
| 9-12 | Baseline, training, evaluation | OOF zT MAE 300-600 K: mean 0.316, target_only 0.205, xgb_transfer 0.193, cat_weighted 0.157, NN 0.281 (v1 0.122), xgb_warmstart 0.259 (v1 12.2). Seebeck OOF R2 0.89 (best). Hyperparameters unchanged (target_weight 5 kept although the source/target ratio grew ~10x) |
| 11 | Deployment choice | NN dropped from the consensus on CV evidence (with NN 0.181, without 0.159); recorded in models/deploy.json. Validation only |
| 13 | Error analysis | worst OOF composition Na0.005Se0.5013Sn0.4937 (MAE 0.97, measured zT up to 2.55); spread vs error r=0.32 |
| 14 | Final test v2 | zT MAE 0.163 in 300-600 K (mean baseline 0.322), 0.206 all T; unseen compositions 0.215; S sign right on 90 % of rows and 81 % of n-type rows; S MAE 160 uV/K. Worst: Br-doped SnSe (n-type, MAE 0.70-0.77) |
| 15 | Screening, inverse design | 4,960 candidates, 49 WF-rejected; n-type candidates predicted n-type 1,095 of 1,984 (v1: 0). Inverse design (poly, maxiter 10): 65/65 valid, best Sn0.9442Ag0.0142Mg0.0274Na0.0142Se0.8412S0.1588 zT_avg 1.34 (spread 0.50); SnS best 0.37 |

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
- Figure 04_features_and_split.png: Left: the 15 features most correlated with log10 sigma on training rows only (top: mp_ion1_avgdev, |r|=0.43); none is near 1, so no single feature leaks the target. Right: split v2. The one-time test holds 369 rows from 9 papers that no source in the earlier build contained (26 of its 30 compositions never appear in training); training has 1763 target rows, including the v1 test compositions.
- Figure 01_missingness.png: 5 of 12 columns have missing values; worst is zT_calc at 0.7%.
- Figure 02_target_balance.png: zT_calc ranges -0.000618 to 4.51 with median 0.287; a mean-predictor baseline is the number to beat.
- Figure 02_correlations.png: Strongest correlation with zT_calc: kappa_W_mK (0.26); anything above 0.95 is a leakage suspect.
- Figure 02_target_family_transport_vs_t.png: Measured sigma, S and kappa vs T for the 2132 trainable SnS/SnSe rows (144 compositions, 55 papers). SnS has only 309 rows, so SnS predictions lean on transfer from SnSe and the wider dataset.
- Figure 02_doping_class_coverage.png: Rows per doping class: single=1091, pure=745, dual=296. Triple-co-doped compositions are essentially absent, so every triple candidate the screen ranks is an extrapolation and must be flagged.
- Figure 02_temperature_coverage.png: 1256 of 2132 target rows lie in the 300-600 K window (green). Training uses all temperatures; predictions are only reported in the window.
- Figure 12_cv_model_comparison.png: Out-of-fold zT error on compositions each model never saw, 300-600 K. Best: cat_weighted (MAE 0.157) vs mean baseline 0.316. The XGBoost warm-start variant is left off the chart: its MAE was 0.3, a failure recorded in the PR. Source-only and ridge do worse than the mean baseline, so transfer only helps once target rows are used.
- Figure 12_oof_transport_targets.png: Per-target parity. kappa is learned well (R2 up to 0.45); sigma moderately (best R2 0.70); the Seebeck coefficient is the weak link (best MAE 66 uV/K), including sign errors that zT = S^2 sigma T / kappa hides. Screening therefore flags candidates whose predicted S sign disagrees with the dopant type.
- Figure 12_oof_parity.png: Predicted vs measured zT for held-out compositions (deployed consensus = xgb_transfer + cat_weighted). The mean baseline is a flat line; the transfer models follow the diagonal but under-predict the highest zT values, which come from few compositions. Window MAE: target-only 0.205, cat_weighted 0.157, consensus 0.159.
- Figure 12_oof_transport_targets.png: Per-target parity, out-of-fold. Best R2: log sigma 0.70, log kappa 0.45; best Seebeck MAE 66 uV/K. Sign errors in S are hidden by zT = S^2 sigma T / kappa, so screening still flags candidates whose predicted S sign disagrees with the dopant type.
- Figure 13_error_slices.png: Consensus out-of-fold error by temperature, number of extra elements, host, and against the model spread. Error grows with T (MAE 0.01 below 300 K to 0.37 at 700 K and above) because zT grows with T. SnS has only 251 training rows. Worst composition: Na0.005Se0.5013Sn0.4937 (MAE 0.97, measured zT up to 2.55). Model spread correlates with error at r=0.32, so it is a usable (rough) warning, not a calibrated interval.
- Figure 12_cv_model_comparison.png: Out-of-fold zT error on compositions each model never saw, 300-600 K. Best: cat_weighted (MAE 0.157) vs mean baseline 0.316. XGBoost warm start (left off the chart for scale in v1, when it failed at 12.2): 0.259. Source-only and ridge do worse than the mean baseline, so transfer only helps once target rows are used.
- Step 14 final test: zT_MAE=0.2062 (touch 1, 2026-12-05)
- Post-test audit 2026-12-05 (review finding): 9 source (non-target) rows of test paper 10.1021/jacs.7b05881 (Na0.01(Sn0.8Pb0.2)0.99Se, Starrydata2 clean 50 K) were in source_train.csv. Re-scored from the saved predictions, no new evaluation: window zT MAE 0.163 on all 9 papers, 0.183 on the 8 untouched papers (mean baseline 0.339), 0.098 on the affected paper. run_prep now drops every row of a test paper from training (train_frames) and collects old-source DOIs before row filtering. Models not retrained; the test is not re-run without a new agreed strategy. guard.final_test now consumes each Override line after one use.
- Override: final test - user approved a third evaluation 2026-12-05 - reason: after the v2 leak audit Raj answered "do it" to a clean retrain and a fresh evaluation. v3 test: ~25 % of the rows of new papers (DOI not in sysTEm/ESTM) that no earlier test scored, grouped by DOI; the 9 v2 test papers move to training; no row of a test paper reaches training; all models retrained and the NN retuned on cross-validation only before the single v3 evaluation. v2 records kept as *_v2.*.
- Figure 04_features_and_split.png: Left: the 15 features most correlated with log10 sigma on training rows only (top: mp_ion1_avgdev, |r|=0.42); none is near 1, so no single feature leaks the target. Right: split v3. The one-time test holds 388 rows from 8 papers that no source in the earlier build contained and no earlier test scored (20 of its 30 compositions never appear in training); training has 1744 target rows, including the v1 test compositions and the v2 test papers.
- Figure 12_cv_model_comparison.png: Out-of-fold zT error on compositions each model never saw, 300-600 K. Best: consensus_3 (MAE 0.138) vs mean baseline 0.305. XGBoost warm start (left off the chart for scale in v1, when it failed at 12.2): 0.507. Source-only and ridge do worse than the mean baseline, so transfer only helps once target rows are used.
- Figure 12_oof_parity.png: Predicted vs measured zT for held-out compositions (deployed consensus = xgb_transfer + cat_weighted). The mean baseline is a flat line; the transfer models follow the diagonal but under-predict the highest zT values, which come from few compositions. Window MAE: target-only 0.174, cat_weighted 0.156, consensus 0.156.
- Figure 12_oof_transport_targets.png: Per-target parity, out-of-fold. Best R2: log sigma 0.67, log kappa 0.39; best Seebeck MAE 81 uV/K. Sign errors in S are hidden by zT = S^2 sigma T / kappa, so screening still flags candidates whose predicted S sign disagrees with the dopant type.
- Figure 12_oof_parity.png: Predicted vs measured zT for held-out compositions (deployed consensus = xgb_transfer + cat_weighted + nn_finetuned). The mean baseline is a flat line; the transfer models follow the diagonal but under-predict the highest zT values, which come from few compositions. Window MAE: target-only 0.174, cat_weighted 0.156, consensus 0.138.
- Figure 13_error_slices.png: Consensus out-of-fold error by temperature, number of extra elements, host, and against the model spread. Error grows with T (MAE 0.01 below 300 K to 0.37 at 700 K and above) because zT grows with T. SnS has only 190 training rows. Worst composition: Na0.015Se0.5013Sn0.4837 (MAE 0.96, measured zT up to 3.08). Model spread correlates with error at r=0.49, so it is a usable (rough) warning, not a calibrated interval.
- Step 14 final test: zT_MAE=0.3114 (touch 1, 2026-12-05)
- v3 NN retune (before the test, cross-validation only; ml_pipeline/run_nn_tune.py, nn_tuning.json): pretraining without the physics losses (lambda_wf=0, lambda_zt=0) and fine-tuning all layers (no freezing) at lr 3e-4 for 400 epochs gave out-of-fold window MAE 0.145, against 0.279 for the v2 setting. The NN was tuned on the same folds it is scored on, so 0.145 is slightly optimistic. Deployment fixed before the test (models/deploy.json, use_nn=true): consensus with the NN 0.138, without it 0.156.
- v3 one-time test result 2026-12-05 (8 papers, 388 rows, 235 in 300-600 K): window zT MAE 0.251 (mean baseline 0.340); all temperatures 0.311; the 20 compositions never seen in training 0.316; Seebeck MAE 126 uV/K; S sign right on 99.5 % of rows and 96 % of the 56 n-type rows; 40 % of rows carry the out-of-domain flag. Worse than cross-validation (0.138).
- v3 test by paper (window, ml_pipeline/final_test_by_paper.csv): six papers score 0.03-0.12; 10.1038/ncomms13713 scores 0.372 (measured mean zT 0.47, predicted 0.10); 10.1021/jacs.8b12450 (Na + Te co-doped SnSe, Starrydata2) scores 0.834 (measured zT 0.76 at 300 K to 1.37 at 600 K, predicted 0.09-0.43). Without jacs.8b12450 the other 7 papers score 0.135 on 196 rows. Starrydata2 lists that paper's samples as bulk with relative density and grain size, so they are probably polycrystalline, and their room-temperature zT is far above anything comparable in training (only 3 Na + Te compositions). No label, filter or model was changed after seeing this; the numbers above stand as the v3 result.
- v3 screening (step 05, rerun with v3 models): 4,960 candidates, 147 rejected by Wiedemann-Franz, 1,174 of 1,984 n-type candidates predicted p-type (sign_mismatch; v2: 889). Top ranks are Na-doped SnSe-SnS alloys, all outside the training domain (ood_frac 1.0).
- Step 07 device efficiency (added 2026-12-05, Raj chose "own leg solver, checked vs TEGNet"): tesd/device.py solves one leg in 1D (Joule + Thomson, no contact losses); constant-property limit matches the textbook formula within 0.2 %. Checked against TEGNet (Li et al., Nature 2026; Apache-2.0) on its own SnSe and SnS property curves at 40 operating points each: median relative difference in maximum efficiency 5.2 % (SnSe) and 1.5 % (SnS), in maximum power 6.8 % / 2.0 %, cold-side heat vs the finite-element data 0.3 % / 0.1 %. TEGNet cannot score new compositions (one emulator per fixed property curve), so it is only a reference. Top 30 screening candidates, 300->600 K, 3.5x3.5x7 mm leg: predicted efficiency 9.1-14.8 %, model spread about 3.5 points; TEGNet's SnSe curve gives 16.3 % on the same leg.
- Figure 17_device_check_vs_tegnet.png: Left: maximum efficiency from the 1D solver against TEGNet's SnSe and SnS emulators at the same geometry and temperatures; points sit on the diagonal, with SnSe slightly above it at the highest efficiencies. Right: cold-side heat from the solver against TEGNet's finite-element training data at recorded currents; they agree within 0.3 %. The device model is therefore not the limiting uncertainty: the zT prediction is.
- Optional feature groups (added 2026-12-05, Raj asked for items 1-4 of the old-code comparison): Sn-site vacancy fraction (v_Sn) and nine KRICT DFT band descriptors (dft_*, superposed dopant shifts from Results_Summary_Final.xlsx). Tested by cross-validation only (ml_pipeline/run_feature_ablation.py, feature_ablation.json; same frozen split and GroupKFold, xgb_transfer + cat_weighted, the v3 test not touched). Window zT MAE of the two-model consensus: base 0.156, +vacancy 0.154, +DFT 0.164, +both 0.164. Seebeck MAE got worse with each group (cat_weighted 92 -> 136 uV/K with vacancy, 193 with DFT). The 0.002 zT gain from v_Sn is within fold noise and comes with a much worse Seebeck, so neither group is enabled (config/feature_groups.json all false) and the deployed models are unchanged. Vacancy still enters the composition itself (cation fractions scaled by 1 - v), so screening and inverse design can use it.
