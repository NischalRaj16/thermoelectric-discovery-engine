# Build specification: SnS / SnSe co-doping discovery engine (300–600 K)

This is the cleaned, explicit version of the original build prompt. It keeps
the intent of every section, states units and definitions where the original
left them implicit, and corrects the places where the original was physically
or numerically inconsistent. Every correction is listed in §9 with its reason,
so the original and this document can be compared line by line.

Status tags used below:

- **[LIT]** value or rule taken from published work; cite it when used.
- **[DERIVED]** computed in code from [LIT] inputs.
- **[HEURISTIC]** a design choice of this project, not a physical law. It is a
  configurable default and must be reported as such in any thesis text.
- **[UNVERIFIED]** stated in the original prompt, not checked against a
  primary source here. Kept as a configurable default, flagged in output.

---

## 1. Scope

Predict σ, S and κ (and derived PF, zT) for Pnma SnS and SnSe with dual or
triple co-doping, 300–600 K, single crystal or polycrystal; rank candidate
compositions (forward screening); and search for compositions that reach a
requested property (inverse design), with a lab precursor calculator.

The engine is a **ranking and hypothesis tool trained on experimental data**.
It does not replace measurement, and nothing it outputs is a measurement.

## 2. Units (canonical, enforced at ingestion)

All internal arrays are SI. Display units are converted only at output.

| Quantity | Internal | Display | Notes |
|---|---|---|---|
| T | K | K | |
| σ | S/m | S/cm | sysTEm stores S/cm (×100 on load); ESTM `sigma_S_m` is already S/m |
| S | V/K, **signed** | µV/K | sign kept: it encodes carrier type |
| κ (total) | W/(m·K) | W/(m·K) | |
| PF | W/(m·K²) | µW/(cm·K²) | 1 W/(m·K²) = 10⁴ µW/(cm·K²) |
| zT | – | – | zT = S²σT/κ with the SI units above |
| n | cm⁻³ | cm⁻³ | only in the stoichiometry calculator |

Every loaded row is re-checked: zT_reported vs S²σT/κ. Rows off by more than
a tolerance (default 20 %) are flagged `zt_inconsistent` and excluded from
training by default (sysTEm already validated at 10 %, so this mainly catches
unit errors in user-added data).

## 3. Crystal structure and anisotropy

- Pnma, axis convention **a = out-of-plane (layer-stacking, longest axis)**,
  b and c in-plane. Papers using Pbnm/Cmcm settings must be mapped to this
  convention at ingestion; the mapping is recorded per DOI.
- Qualitative ordering for doped single crystals: σ_b > σ_c > σ_a, lowest κ
  along a [LIT: Zhao et al., Nature 508, 373 (2014); Zhao et al., Science 351,
  141 (2016)]. This is used **only** to infer axis labels (§4.3), never as a
  numeric multiplier.
- Features: `is_single_crystal` (0/1), one-hot `axis_a`, `axis_b`, `axis_c`
  (all zero for polycrystal).
- Inference default: single crystal → b-axis; polycrystal → all axes 0.
- The original "3–5× higher mobility for Bridgman crystals" is **[UNVERIFIED]**
  and is **not** hard-coded; the model learns the crystallinity effect from
  tagged data.

## 4. Data pipeline (`01_data_pipeline.py`)

### 4.1 Sources

| Source | File | Native units | Licence note |
|---|---|---|---|
| ESTM (Na & Chang, npj Comput. Mater. 8 (2022), doi:10.1038/s41524-022-00897-2) | `data/raw/ESTM_Dataset/estm_clean_4830.csv` | T K, `seebeck_uV_K`, `sigma_S_m`, `kappa` W/mK, `pf` W/mK², `zt` | not redistributed |
| sysTEm (Tang et al., Integr. Mater. Manuf. Innov. 15, 181 (2026), doi:10.1007/s40192-026-00446-5) | `data/raw/sysTEm_raw/sysTEm_raw/sysTEm_dataset.xlsx` | S/cm, µV/K, W/mK, µW/cmK² | MIT, still not committed |

### 4.2 Merge rule (correction of the original)

**sysTEm already contains ESTM** (its `Initial Dataset` column is `ESTM` for
≈5,054 rows). Concatenating both files double-counts those rows and, worse,
lets the same measurement land in both a training and a test fold. Merge rule:

1. Normalise DOI (lower-case, strip `https://doi.org/`), reduced composition
   and T (rounded to 1 K).
2. Key = (DOI, composition, T, σ rounded to 3 significant figures). The σ term
   keeps distinct axes of one crystal measured at the same T.
3. On a key collision keep the sysTEm row (it passed zT validation); count and
   report dropped ESTM rows.

### 4.3 Tags added per row

- `formula_type`: `stoichiometric` or `mixed` (sysTEm `Type of Formula`;
  formulas containing `+`, `wt%`, `mol%` are `mixed`). Mixed rows are excluded
  from training by default because their composition is not a site formula.
- `is_target_family`: row is a Sn monochalcogenide of the §5 form
  (Sn-dominant cation site ≥ 0.80, S+Se(+Te) anion site ≥ 0.75, cation:anion
  within 12 % of 1:1).
- `is_single_crystal`, `axis`, `crystallinity_source`: from
  `config/crystallinity_overrides.csv` (DOI → crystal/axis). Neither ESTM
  nor sysTEm records crystallinity or axis, so untagged rows default to
  polycrystal with `crystallinity_source = default_assumed`. For a DOI tagged
  single-crystal with an unknown axis, rows sharing (DOI, composition, T) are
  ranked by σ and labelled b > c > a (`crystallinity_source =
  inferred_sigma_rank`). This is a heuristic and is reported as one.
- `wf_violation`: κ ≤ L(S)·σ·T (§6.3) in the measured data itself.

## 5. Composition rules (enforced in code, `tesd.composition`)

General formula

    Sn(1−x−z) M1_x M2_z  Q(1−y) X_y        Q ∈ {S, Se}

| Symbol | Meaning | Allowed species | Window |
|---|---|---|---|
| x | aliovalent carrier dopant on Sn site | p: Na⁺, Ag⁺ — n: Bi³⁺, Sb³⁺ | [0.005, 0.03] [UNVERIFIED solubility cap] |
| z | isovalent cation tuner on Sn site | Pb²⁺, Mg²⁺ | [0.02, 0.12] [UNVERIFIED, see §9] |
| y | isovalent anion alloy | Se in SnS: [0.05, 0.25]; Te in SnSe: [0.03, 0.15]; S in SnSe: [0.05, 0.25] (extension) | as listed |

Hard constraints (candidate rejected if violated):

1. Site sums: cation site sums to 1, anion site sums to 1 (charge-neutral
   nominal formula, vacancies not modelled). `1−x−z ≥ 0.80`, `1−y ≥ 0.75`.
   With the windows above these always hold; they are still asserted so a
   user-edited window cannot silently break them.
2. **Anti-compensation:** never combine a p-type (Na, Ag) and an n-type
   (Bi, Sb) dopant. Two dopants of the same type are allowed (e.g.
   Na + Ag, an extension used in the literature); their fractions add into x.
3. Dual = carrier dopant + one tuner (z or y). Triple = carrier dopant + z + y.
4. Pure host and single-dopant entries are allowed as baselines only.

Carrier type sets the sign of S used in sanity checks (p → S > 0).

Caveats kept in output notes: Sb can occupy the anion site and act as an
acceptor in Sn chalcogenides; Bi/Sb n-type doping of SnS is experimentally
difficult. Halogen (Cl, Br, I) anion-site donors are the more common n-type
route for SnSe and can be enabled as an option; they are off by default to
match the original scope.

## 6. Physics (`tesd.physics`, `tesd.stoichiometry`)

### 6.1 Carrier dopant fraction x

    x = n_target / (η · Δv · N_Sn)

- `n_target` in cm⁻³ (default window 1×10¹⁹ – 4×10¹⁹ [HEURISTIC]).
- `Δv = |v_dopant − 2|` = 1 for Na⁺, Ag⁺, Bi³⁺, Sb³⁺.
- `η ∈ (0, 1]`, doping efficiency, default 0.3 (range 0.1–0.5) [HEURISTIC].
- **N_Sn is derived, not hard-coded:** N_Sn = 4 / V_cell (4 Sn per Pnma cell),
  V_cell = a·b·c from room-temperature lattice parameters, Vegard-interpolated
  for alloys. SnS a,b,c = 11.19, 3.98, 4.33 Å → 2.07×10²² cm⁻³;
  SnSe 11.50, 4.15, 4.44 Å → 1.89×10²² cm⁻³ [LIT, RT values; replace with your
  own XRD refinement]. The original's 1.85×10²² for SnSe is ≈2 % low.
- If the computed x falls outside [0.005, 0.03] it is clipped, and the
  calculator reports the carrier concentration the clipped x actually implies
  (`n_implied = η·Δv·N_Sn·x_clipped`). With η = 0.5 and n = 1×10¹⁹ the raw x is
  ≈0.001, i.e. **below** the window; the clip is not cosmetic.

### 6.2 Phonon point-defect scattering (Klemens)

Mass term, general multi-sublattice form (Yang/Abeles):

    Γ_M = Σ_s (c_s / Σc) · (M̄_s / M̄)² · Σ_i f_{s,i} (1 − M_{s,i}/M̄_s)²

with M̄_s the mean mass on sublattice s and **M̄ the mean mass per atom of the
whole compound**. For SnQ(1−y)X_y this reduces exactly to the original's

    Γ_M = 0.5 · y(1−y) · ((M_X − M_Q) / M̄)²

**only if M̄ is the per-atom compound mean** (not the anion-site mean). That
definition is now explicit. Γ_M covers dopants and tuners on the cation site
too.

Strain term: the code reports the ε-free descriptor

    Γ_R = Σ_s (c_s/Σc)(M̄_s/M̄)² Σ_i f_{s,i} (1 − r_{s,i}/r̄_s)²

and `Γ_strain = ε·Γ_R` only when ε is supplied explicitly. Reason: ε and the
ionic radii are not constrained by the literature for this system (the He
et al. 2019 reconstruction in this project found the strain term equal to
the mass term and quadratic in an unpublished radius choice). Radii are
Shannon (1976) CN6 where tabulated; Sn²⁺ has no Shannon CN6 entry and uses
1.18 Å [ASSUMED].

**y is not chosen to maximise Γ_M.** Γ_M ∝ y(1−y) peaks at y = 0.5, outside
every allowed window. y is chosen inside its solubility/band-convergence
window (Se in SnS: He et al., Science 365, 1418 (2019), best at y = 0.09)
and Γ_M is a model feature.

### 6.3 Transport identities and the Wiedemann–Franz constraint

    PF = S²σ          zT = S²σT/κ          κ_e = L·σ·T

- L is S-dependent by default (Kim et al., APL Mater. 3, 041506, 2015):
  L = [1.5 + exp(−|S|/116 µV K⁻¹)] × 10⁻⁸ W Ω K⁻². The constant
  L = 1.5×10⁻⁸ of the original is its non-degenerate lower limit; using it as
  the constraint makes the check too lenient for degenerate samples
  (true L up to 2.44×10⁻⁸). The constant remains available as an option.
- Constraint: κ > κ_e + κ_L,min with κ_L,min ≥ 0 (default 0.0, configurable).
  Predictions violating it are **rejected** in screening and **penalised** in
  the neural network loss (§7.2).

## 7. Models

### 7.1 Features (`02_physics_features.py`)

- Magpie-style composition statistics (fraction-weighted mean, min, max,
  range, mean absolute deviation) over: atomic number, atomic mass, period,
  group, Pauling electronegativity, covalent radius, valence s/p/d electron
  counts, first ionisation energy, melting point. Element data from the
  vendored `elements.py` (Gohlke, BSD-3). This is "Magpie-style", not the
  matminer Magpie preset; matminer is not a dependency.
- `delta_VEC` = Σ_i f_i (VEC_i − VEC_host) on each site (sp valence count),
  signed: < 0 acceptor-like, > 0 donor-like on the cation site.
- `gamma_M`, `gamma_R` (§6.2), host one-hot (SnS/SnSe/other), site fractions
  x, z, y, carrier-dopant sign, `is_single_crystal`, axis one-hot, T, 1/T.

### 7.2 Targets and validation (`03_ml_transfer.py`, `04_dl_pinn_transfer.py`)

Targets: log10 σ[S/m], S [µV/K] signed, log10 κ [W/mK]. zT is derived from
the three (physics-consistent). A separate direct-zT model as a cross-check
is NOT implemented in this build (deferred); only the derived zT is reported.

Domains: **source** = all stoichiometric rows of the merged set; **target** =
`is_target_family` rows.

ML (XGBoost, CatBoost):
- Transfer: XGBoost stage 1 on source; the deployed stage 2 (`xgb_transfer`) is a
  new XGBoost on target rows that takes the stage-1 prediction as an extra
  feature. Continued boosting from stage 1 (`xgb_warmstart`) was tried and failed
  in cross-validation (zT MAE 7.6); it is kept only as a reported negative result.
  CatBoost trains once on source ∪ target with sample weights
  w_target (default 5) vs 1 [HEURISTIC].
- Validation: `GroupKFold` (k = min(5, n_groups)) on **target groups**, group =
  normalised composition. In each fold the held-out target groups are removed
  from *both* stages. Baselines reported side by side: target-only and
  source-only. Transfer is only claimed if it beats both out-of-fold.
- Grouping by composition is this project's choice, stated as such.

Neural network (`04`): residual MLP with a learned feature-attention gate and
three heads. It is a **physics-constrained network**, not a PINN in the PDE
sense; the name "PINN" is kept for the file only. Loss:

    L = Σ_heads masked MSE
      + λ_WF · mean(ReLU(log κ_e,pred − log κ_pred + m)²)
      + λ_zT · masked MSE(log zT_pred, log zT_obs)

Stage 1 trains on source; stage 2 fine-tunes on target with the first block
frozen and a lower learning rate. Same GroupKFold protocol as ML.

All metrics are out-of-fold, on the target domain, per target, in display
units. Nothing in-sample is reported.

### 7.3 Data volume, stated up front

In sysTEm v1 the target family is ≈300 rows from ≈11 papers and ≈30
compositions; almost no rows combine a carrier dopant with an anion alloy and
a cation tuner (the triple-co-doped space is essentially unsampled). Any
triple-co-doped prediction is therefore an extrapolation and is flagged.

## 8. Discovery

### 8.1 Forward screening (`05`)

Enumerate hosts × carrier dopant(s) × optional tuner × optional anion alloy on
a grid inside §5 windows, T = 300–600 K step 50. For each candidate:
validate §5, featurise, predict with XGB, CatBoost and the NN, reject WF
violations, then:

- consensus zT = mean over models; spread = std over models;
- score = mean zT over 300–600 K minus k·spread (k = 1) [HEURISTIC];
- `ood_flag` if the nearest-neighbour distance to target training rows in
  standardised feature space exceeds the 95th percentile of training
  NN distances; `novelty` = which axis of composition space is unsampled.

### 8.2 Inverse design (`06`)

- Optimiser: differential evolution over (x, z, y) for each discrete
  (host, dopants) family, objective either max zT_avg or |prop − target|,
  constraints from §5 and §6.3 as penalties. Tree models are piecewise
  constant, so gradient methods are not used.
- Theoretical calculator: x from (n_target, η) per §6.1; y from a requested
  Γ_M by solving §6.2 numerically inside the y window.
- Precursor calculator: batch mass (g) → mass of each precursor, elemental by
  default (Sn, S/Se/Te, Na, Ag, Pb, Mg, Bi, Sb), optional compound precursors
  (Na₂S, Na₂Se, …) with the host-anion balance corrected; purity correction
  optional; chalcogen excess for volatility is an explicit user option,
  default 0.

### 8.3 CLI (`app_cli.py`)

`predict`, `screen`, `inverse`, `calc-x`, `calc-y`, `precursors`; every output
row carries `provenance` (models used, trained-on data hash) and flags.

## 9. Corrections to the original prompt

| # | Original | Problem | Correction |
|---|---|---|---|
| 1 | Merge ESTM + sysTEm | sysTEm already contains ESTM → duplicates and train/test leakage | de-duplicate on (DOI, composition, T, σ) keeping sysTEm (§4.2) |
| 2 | "Tag `is_single_crystal`" | neither dataset records crystallinity or axis | DOI override table + σ-rank axis inference, every tag carries its source (§4.3) |
| 3 | Γ_M = 0.5·y(1−y)(ΔM/M_avg)² | M_avg undefined; correct only for the per-atom compound mean | general sublattice formula, M̄ defined (§6.2) |
| 4 | "y calculated to maximise Γ_M" | Γ_M peaks at y = 0.5, outside the window | y chosen inside its window; Γ_M is a feature (§6.2) |
| 5 | Γ_R | no ε or radii given; result depends quadratically on an unconstrained choice | ε-free Γ_R descriptor; ε only if given (§6.2) |
| 6 | N_Sn = 1.85×10²² for SnSe | ≈2 % off RT lattice; constant for alloys | derived from lattice parameters with Vegard (§6.1) |
| 7 | x formula + [0.005, 0.03] cap | for η = 0.5, n = 10¹⁹ the formula gives x ≈ 0.001 | clip and report implied n (§6.1) |
| 8 | L = 1.5×10⁻⁸ fixed | lower bound of L; makes the WF check lenient | S-dependent L (Kim 2015), constant optional (§6.3) |
| 9 | "predict \|S\|" | discards carrier type, which the anti-compensation rule is about | predict signed S, report \|S\| (§7.2) |
| 10 | "Bridgman 3–5× mobility" | unsourced multiplier | not hard-coded; learned from tags (§3) |
| 11 | "PINN" | no PDE residual | physics-constrained NN; WF and zT-identity penalties (§7.2) |
| 12 | Pb/Mg z ∈ [0.02, 0.12]; Na/Ag solubility 3 % | not checked here | kept as configurable [UNVERIFIED] defaults |
| 13 | n-type Bi/Sb on Sn site only | Sb amphoteric; halogens are the usual SnSe donors | caveat in output; halogen option (§5) |
| 14 | 5-fold GroupKFold "transfer" | groups unspecified; transfer not shown to help | groups = composition, held out of both stages, baselines reported (§7.2) |

## 10. Lessons carried over from earlier audits in this project

- Identifiers in generated specs are usually real; the errors sit at the
  joins between correct parts (here: ESTM ⊂ sysTEm).
- Silent failures (unit mix-ups, double counting, in-sample metrics) are the
  ones that cost a thesis chapter; every one listed above has a test.
- Never pool computed (constant-τ) transport with measured transport. Both
  sources here are experimental; if computed data is added later, it gets its
  own column names and its own head.
- A synthetic fixture exists for tests only (`tesd.synthetic`), every row
  carries `is_synthetic = True`, and the CLI refuses to rank from models
  trained on it unless `--allow-synthetic` is passed, which stamps every
  output row.
