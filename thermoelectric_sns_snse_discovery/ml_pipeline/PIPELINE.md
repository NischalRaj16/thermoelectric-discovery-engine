# ML pipeline log: SnS/SnSe transport prediction

Spec: docs/BUILD_SPEC.md. Data: sysTEm v1 (public, MIT) downloaded for validation; ESTM
(`estm_clean_4830.csv`) not available in this session, loader written and unit-tested.

## Steps

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | 8,650 sysTEm rows; 73 exact within-source duplicates dropped; 249 mixed formulas (`+ wt%`) excluded; 140 rows violate Wiedemann-Franz (kappa <= L(S) sigma T) and are excluded; 7,567 trainable. `data_profile.json`, `data_report.json` |
| 2 | EDA | done | target family (SnS/SnSe, Sn site >= 0.80) = 257 trainable rows, 27 compositions, 11 papers, SnS only 28 rows; 0 triple-co-doped rows; 31 single-crystal rows (DOI-tagged). Figures below |
| 3 | Prediction contract | done, awaiting Gate A | see Contract |
| 4 | Data cleaning | todo | rules already implemented in `tesd.data_pipeline` (unit harmonisation, mixed-formula exclusion, zT and WF audits, de-dup) |
| 5 | Data engineering | todo | |
| 6 | Split | todo | |
| 7 | Feature engineering | todo | |
| 8 | Preprocessing | todo | |
| 9 | Baseline | todo | |
| 10 | Training | todo | |
| 11 | Tuning | todo | |
| 12 | Evaluation | todo | |
| 13 | Error analysis | todo | |
| 14 | Final test | todo | |
| 15 | Deployment | todo | |
| 16 | Monitoring | todo | |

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

## Figures
- Figure 01_missingness.png: 5 of 12 columns have missing values; worst is zT_calc at 7.3%.
- Figure 02_target_balance.png: zT_calc ranges 4.6e-10 to 3.08 with median 0.282; a mean-predictor baseline is the number to beat.
- Figure 02_distributions.png: Histograms of 5 numeric features; 3 are strongly skewed (sigma_S_cm, kappa_W_mK, is_single_crystal), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with zT_calc: T_K (0.39); anything above 0.95 is a leakage suspect.
- Figure 02_target_family_transport_vs_t.png: Measured sigma, S and kappa vs T for the 257 trainable SnS/SnSe rows (27 compositions, 11 papers). SnS has only 28 rows, so SnS predictions lean on transfer from SnSe and the wider dataset.
- Figure 02_doping_class_coverage.png: Rows per doping class: single=180, pure=53, dual=24. There are no triple-co-doped rows at all, so every triple candidate the screen ranks is an extrapolation and must be flagged.
- Figure 02_temperature_coverage.png: 150 of 257 target rows lie in the 300-600 K window (green). Training uses all temperatures; predictions are only reported in the window.
