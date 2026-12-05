# Data sources

Raw files are third-party and never committed (`data/raw/` is gitignored). Place them as listed and
run `python src/01_data_pipeline.py`; any extra source that is missing is skipped with a message.

| Source | File(s) under `data/raw/` | Rows kept after merge | SnS/SnSe rows | Licence / terms |
|---|---|---|---|---|
| sysTEm v1: Tang et al., *IMMI* 15, 181 (2026), doi:10.1007/s40192-026-00446-5 | `sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx` | 8,577 | 258 | MIT (github.com/tankylz/sysTEm_dataset) |
| ESTM: Na & Chang, *npj Comput. Mater.* 8, 214 (2022) | `ESTM_Dataset/estm_clean_4830.csv` (user's cleaned copy) | 13 | 0 | as published with the paper |
| Starrydata2 SnS/SnSe curves, snapshot 2026-11-16 (Katsura et al., NIMS) | `starrydata2/snsse_samples_20261116.csv.gz`, `snsse_curves_20261116.csv.gz` | 2,048 | 2,048 | CC BY 4.0 |
| Starrydata2 clean 50 K table (May 2025 snapshot, teMatDb filter: Ryu et al., arXiv:2505.19150) | `starrydata2/starrydata2_clean_50K.csv` | 80,677 | 20 | CC BY 4.0 (Starrydata2); teMatDb code MIT |
| Fakhri et al., *Nat. Commun.* 17, 10803 (2026), doi:10.1038/s41467-026-77691-x, source data | `source_data/fakhri2026_sns_naag/Figure 2.xlsx` | 35 | 35 | journal source data |

Not used: UCSB/MRL thermoelectrics JSON (no SnS/SnSe rows; its MRL data is already in sysTEm) and
`systEm_extra_clean.csv` (a subset of sysTEm).

## Merge and de-duplication (`tesd.data_pipeline.merge_sources`)

Priority sysTEm > ESTM > extras.
1. ESTM rows are dropped for any paper (DOI) that sysTEm already contains: 4,817 of 4,830.
2. Extras are dropped at (DOI, composition) level if that pair is already present: 2,848 clean-50K rows
   and 66 Starrydata-2026 rows.
3. 73 exact duplicate rows inside sysTEm are dropped.

Two papers appear both in sysTEm and in Starrydata with *different* compositions (undoped vs doped);
those rows are kept, but those papers can never be in the test set.

## Starrydata curve handling (`tesd.extra_sources.load_starrydata_curves`)

- S, sigma (or 1/rho) and kappa are interpolated linearly onto a 50 K grid inside the temperature
  range all three curves cover (no extrapolation). A digitised ZT curve becomes `zT_reported`, so
  the same zT self-consistency audit as for sysTEm applies.
- Excluded: films (11 samples), non-experimental data (6), samples with two curves for one property
  such as two axes or heating/cooling (20, skipped rather than guessed), samples missing S, sigma or
  kappa (121). 213 of 371 SnS/SnSe samples are kept.
- `Form = SingleCrystal` sets `is_single_crystal = 1` with `axis = unknown`.
- Formulas with an unknown element symbol (Starrydata typos such as `AI` for Al, `TI` for Tl) are
  excluded, never corrected by guessing.

## Fakhri 2026 (`tesd.extra_sources.load_fakhri2026`)

Sn(0.99-x)Na(0.01)Ag(x)S Bridgman single crystals, x = 0 to 0.04, 300 to 573 K, Figure 2a (S),
2b (sigma, S/cm converted to S/m) and 2d (total kappa; the "±" uncertainty is dropped). Measured
along b: the x = 0.03 values at 300 K equal the b-axis column of Supplementary Figure 29.
Only the first block of each sheet is read; the later blocks (mobility, lattice kappa and a DFT
kappa simulation) must not be mixed in.
