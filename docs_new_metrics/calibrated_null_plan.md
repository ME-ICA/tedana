# Plan: calibrated inference for the new TE-dependence metrics

Revised 2026-11-21 after an adversarial review of the first draft. The simulation
harness is in `docs_new_metrics/calibration/` (`sim.py`, `run_calibration.py`).

## Why the current p-values fail

The adversarial review and follow-up simulations found that none of the three
p-values (`p_t2`, `p_s0`, `p_s0_gt_t2`) controls its false-positive rate.

There are three separate causes:

1. **Shuffling one basis changes the fit, not just the alignment.** `p_t2`
   shuffles φ_T2\* across voxels but keeps the local φ_S0, and `p_s0` does the
   opposite. Each shuffled pair overlaps differently from a real pair, so the
   statistic shifts even when nothing is aligned.
2. **Voxels aren't independent.** ICA maps, T2\* maps, and noise are all
   spatially smooth. Permuting or sign-flipping individual voxels treats
   thousands of correlated voxels as independent evidence.
3. **Squared projections are biased.** The explained sum of squares of a basis
   includes the noise variance of the projection. Echo noise is unequal across
   echoes, so this bias differs between the S0 and T2\* bases. The contrast is
   therefore nonzero on average even when the true contrast is zero.

## Questions

| Question | Status |
|---|---|
| **Q1.** Is this component's echo profile more T2\*-like (BOLD) or more S0-like? | The question tedana actually needs answered. Do this first. |
| **Q2.** Does the local T2\* map explain the echo profile better than chance? | In scope (decided 2026-11-21). `p_t2` and `p_s0` both test this, because both bases depend only on T2\*, so they become one test. |

Both questions are asked **given the voxel's measured T2\* map**: the bases come
from that map, so Q1 is also partly a test of the map.

## Inference target: conditional on the fitted ICA model

All proposed tests hold fixed:

- the ICA mixing matrix M,
- the spatial weights (computed once, from the observed betas),
- the voxel set, the T2\* map, and the control map (Q2).

The estimands are functions of the true betas *given* these. This doesn't account
for uncertainty from estimating ICA, or from choosing high-weight voxels, on the
same data. Including those would require re-running ICA in each resample and
matching components, which is far more expensive. That option is set aside, and
this limitation is documented.

## Estimands

The betas come from tedana's joint regression of each echo on the whole mixing
matrix: `B̂ = Y M (M'M)⁻¹`.

For a voxel, let `P_x` be the projection onto basis x (scale-free, so rescaling a
basis changes nothing). Define the explained sum of squares `SSR_x = β'P_xβ`, for
the S0-only, T2\*-only, and full (both bases) models.

**Q1:**

- **Contrast:** `D = Σ_v w_v (SSR_S0,v − SSR_T2*,v)`. D > 0 means more S0-like.
- **Shapley (LMG) T2\* share:** `C_T2 = ½ (SSR_T2 + SSR_full − SSR_S0)`, summed
  with weights.
- **Fraction:** `C_T2 / SSR_full`. This is only reported when the corrected
  `SSR_full` is at least 3 bootstrap SEs above zero; otherwise it's marked
  unavailable.

**Q2:** `Δ = Σ_v w_v (SSR_full(local T2*) − SSR_full(control T2*))`. Δ > 0 means
the local map explains the profiles better than a map that keeps only broad
structure. The control map is the T2\* map smoothed by normalized convolution
within the mask (σ = 3 voxels). The tissue variant smooths within each tissue
class separately, so tissue means and boundaries are kept.

This replaces the surrogate-map design. A surrogate-map null assumes the measured
T2\* map is exchangeable with random smooth fields, which isn't true of brain
anatomy. The control-model design asks a narrower but well-defined question:
does the *fine* local T2\* structure, beyond broad and tissue-level structure,
explain the echo profiles?

## Bias correction and standard errors: one residual block bootstrap

1. **Fit the full model:** the fitted values `Ŷ = B̂ M'` and the residuals `R`
   (whole volume, all echoes). Inflate R by `√(T/(T − C))` for the degrees of
   freedom used by the fit.
2. **Resample:** each draw builds `Y* = Ŷ + R[:, :, idx]`, where `idx` is a
   moving-block resample of time points. It then refits `B̂* = Y* M (M'M)⁻¹`
   and recomputes every SSR with the *same* weights and bases.
3. **Correct the bias:** every estimand is a quadratic form in the betas, so
   `mean(draws) − observed` estimates the noise term. Subtract it from the
   observed value. Because the blocks keep the residuals' temporal
   autocorrelation, this targets the long-run noise covariance, not the
   same-time covariance.
4. **Intervals and tests:** the SE is the SD of the draws. Compare three
   intervals:
   - normal, ± z·SE around the corrected estimate
   - basic bootstrap
   - the analytic same-time correction, as a reference

   Bootstrap-t (which needs a nested bootstrap) is a fallback if both fail.
5. **Block length:** start at `round(T^(1/3))`. Later, choose it from the
   residual autocorrelation (for example with Politis–White automatic
   selection), and report the number of blocks per draw.
6. **Cost:** each draw is one `(V·E × T) @ (T × C)` product plus projections.
   No residual covariance needs storing, because the bootstrap replaces it.

## How to validate before any tree uses these

1. **Simulation harness** (`calibration/run_calibration.py`). It currently
   covers:
   - joint regression on the full mixing matrix
   - data-derived weights
   - a brain-shaped mask
   - spatially smooth noise
   - noise that grows with TE and is correlated across echoes
   - AR(1) temporal noise
   - 3 vs. 5 echoes
   - short scans (T = 100)
   - a tissue-confounded T2\* map
   - power conditions for both Q1 and Q2

   Still to add:
   - T2\* map estimation error (estimate the map from the simulated data)
   - varying adaptive masks
   - nonstationary noise and censored volumes
   - real TE schedules from the test datasets
   - stronger AR (ρ = 0.6–0.8)
2. **Pass criteria.** Use Clopper–Pearson intervals from at least 1,000
   components per condition.
   - At α = 0.05: the upper 95% bound on the false-positive rate is ≤ 0.065,
     and the lower bound on 95% coverage is ≥ 0.93.
   - At α = 0.01: the upper bound is ≤ 0.02.

   Components from one simulated dataset share noise, so also check that
   rates computed per dataset agree.
3. **Real-data null built from residuals.** Shifting or phase-randomizing a time
   course doesn't make its betas zero, because the data still contain the
   signal. Instead, fit the ICA model and keep the residuals. Then build null
   data from moving-block resampled residuals alone (true betas exactly zero),
   with the fitted M as the design. Check that the betas average zero and the
   p-values are uniform.

   Use these datasets, in `/mnt/c/Users/tsalo/Documents/datasets`, rather
   than tedana's small test datasets. Inputs are fMRIPrep's per-echo
   `desc-preproc_bold` files in native run space, plus the T2\* map in the same
   space. Echo times come from the raw sidecars.

   | Dataset | Raw | fMRIPrep derivatives | Runs | Echoes, TE (ms) | TR (s), volumes | T2\* map |
   |---|---|---|---|---|---|---|
   | DIVA | `ds002278` | `ds002278-fmriprep-medic-svht` | 56 runs, 5 subjects, 6 tasks | 4: 11.8, 28.0, 44.3, 60.5 | 1.5, ~300 | `space-run_T2starmap` |
   | PAFIN | `ds006131` | `ds006185` | 102 runs, 51 subjects (`bao`, `rat`, `rest`) | 5: 14.2, 38.9, 63.7, 88.4, 113.1 | 1.761, ~243 | `space-boldref_T2starmap` |
   | Motor task with task-correlated motion (Reddy et al.) | `ds004662` | `ds007661` | 16 runs, 8 subjects (`handgrasp`) | 5: 10.8, 28.0, 45.3, 62.5, 79.7 | 2.0, ~210 | `space-boldref_T2starmap` |

   Notes:
   - The datasets differ in echo count, TE range, and resolution (2.0–2.5 mm),
     so they also test generalization across protocols.
   - The simulation harness's TEs are PAFIN's. Add the DIVA and motor-task TE
     schedules as harness conditions.
   - The branch's writeups tuned thresholds on PAFIN `sub-20188`
     (`ds006185`). Exclude that subject from any held-out evaluation.
   - Folders of earlier kappa/rho analyses already exist on these data
     (`ds007661-kapparho-heldout`; `ds002278-fmriprep-medic-svht/derivatives/regressor-kapparho`
     and `tedana-kapparho-conserv`). Check whether they hold component labels
     or splits worth reusing before building new ones.
4. **End-to-end check.** Run the decision tree on simulated data with known
   labels and report component-level error rates and the family-wise rate per
   run, not just each metric on its own.
5. **Hold out datasets when setting thresholds.** Choose thresholds on one
   dataset and report component-level sensitivity and specificity on the
   others, using manual labels. The motor-task dataset is the sharpest test of
   the S0-dominant rejection, because its task-correlated motion components
   are a known target. Rotate which dataset is used for tuning, so each one is
   held out once.

## Results so far

See the "Calibration results" section, which is appended after each harness run.

## Implementation order

1. ~~Build the simulation harness and reproduce the failures.~~ Done.
2. Revise the harness per the adversarial review. Done: conditional residual
   bootstrap, Q2 control-model test, conditional truth, Clopper–Pearson
   intervals, both α levels. Still to add: the harness items listed under
   "How to validate" above.
3. Run the harness at 1,000+ components per condition. Tune block length and
   choose the interval method until the pass criteria hold.
4. Add `compute_te_contrast_bootstrap` to `dependence.py`. It returns D, its
   SE, the p-value, the Shapley fraction (or unavailable), and Δ for Q2. Add
   unit tests for unbiasedness and coverage on a small grid.
5. Run the real-data residual null and the end-to-end tree check.
6. Rewire `permutation.json`:
   - S0-dominant rejection: use the new contrast and its interval.
   - Replace the `p_t2`/`p_s0` gates with the Q2 test once it passes.
   - Fix the fall-through to "Likely BOLD" found in the first review.
7. Have Codex review the implementation.

## Open decisions

- **Weights:** keep `map weight ** 2` (held fixed, as above), or switch to
  something less dominated by a few voxels (capped weights, or a fixed top-k
  voxels)? The choice changes what is being estimated, so make it before
  thresholds are set.
- **Tissue labels for the Q2 control on real data:** the harness uses the
  simulator's true labels. Real data needs a segmentation, either anatomical or
  from clustering the T2\* map. Clustering the T2\* map makes the control
  depend on the map being tested.
- **Bootstrap scope:** all voxels, or only the top-weight voxels to save time?
  Restricting to top-weight voxels is another data-dependent selection.

## Calibration results

### Run 1 (2026-11-21): revised harness

Settings: 30 datasets × 10 components = 300 components per condition, and 199
bootstrap draws (`run_calibration.py --n-datasets 30 --n-boot 199`). Values are
rates with 95% Clopper–Pearson intervals. Components within a dataset share
noise, so the intervals are somewhat too narrow.

**Q1 (S0-vs-T2\* contrast), 95% CI coverage of the conditional truth (target
0.95):**

| Condition | Normal | Basic bootstrap | Analytic same-time |
|---|---|---|---|
| white | 0.950 [0.919, 0.972] | 0.937 | 0.953 |
| smooth | **0.897 [0.857, 0.929]** | 0.883 | 0.893 |
| smooth+echo | 0.933 [0.899, 0.959] | 0.917 | 0.927 |
| smooth+echo+AR0.4 | 0.923 [0.887, 0.951] | 0.917 | 0.923 |
| 3 echoes | 0.933 [0.899, 0.959] | 0.910 | 0.933 |
| short scan (T=100) | 0.950 [0.919, 0.972] | 0.947 | 0.943 |
| tissue confound | 0.920 [0.883, 0.948] | 0.893 | 0.927 |

- **Rejecting D = 0 in null conditions:** 6–11% at α = 0.05 and 1–3% at
  α = 0.01. Part of the excess at 0.05 is because the conditional truth is
  close to, but not exactly, zero.
- **Power:** 95–96% at α = 0.05. The current `p_s0_gt_t2` reaches only 22–34%
  in the same conditions, and rejects 0–4% under the null.
- **Shapley fraction:** coverage is 0.90–0.97 and it was always defined.
- **The normal interval is the best of the three.** The analytic same-time
  correction does about as well as the bootstrap bias correction, so the
  remaining undercoverage looks like a **standard-error** problem, not a bias
  problem. It is worst with spatially smooth noise.

**Q2 (local T2\* map vs. control map):**

- **Coverage:** 0.92–0.95 with either control.
- **False positives** (among components whose conditional truth is Δ ≤ 0): at
  most 0.8% at α = 0.05, including the tissue-confound condition.
- **Power:** 24–91% at α = 0.05. It's lowest with 3 echoes (35%), and the
  tissue control costs some power when the T2\* map has tissue structure.
- **Comparison:** the current `p_t2` and `p_s0` reject 29–44% of components in
  null conditions, and 70%/48% under tissue confounding. Fourier surrogates
  reject 5–12%, and 52% under tissue confounding.
- **The near-zero false-positive rate isn't a sharp test.** In these null
  conditions, the local map usually fits *worse* than the control, so the
  conditional truth sits well below zero. A boundary condition with Δ ≈ 0 is
  needed.

**Not yet passing:**

- Q1 coverage in the smooth-noise conditions. The lower bounds are 0.857–0.899,
  against a target of ≥ 0.93.
- Q2 coverage is slightly below target in some conditions.

### Diagnostic (2026-11-21): why is the Q1 SE too small?

This uses the standardized error `z = (estimate − conditional truth) / SE`. If
the SE is right, SD(z) is 1.

- **Not a bias or skew problem.** In Run 1 the mean of z is about 0 (−0.09 to
  0.03) and its skew is about 0. SD(z) is 0.98–1.17.
- **The data-derived weights looked like about half the shortfall, but a second
  run didn't reproduce it** (see "Cross-fitting the weights" below). Same
  conditions, 200 components per cell. With 200 components, SD(z) itself is
  uncertain by about ±0.05.

  | Weights | white | smooth | tissue confound | smooth+echo+AR0.4 | Mean |
  |---|---|---|---|---|---|
  | data (`mean_e β̂²`, as in tedana) | 1.198 | 1.082 | 1.093 | 1.085 | 1.115 |
  | oracle (from the true betas) | 1.078 | 1.020 | 1.088 | 1.068 | 1.064 |
  | uniform | 1.009 | 1.043 | 1.011 | 1.155 | 1.055 |

  The weights are computed from the same noisy betas, so they're correlated
  with the noise. Holding them fixed in the bootstrap, as if they were
  independent, misses that correlation.
- **Block length doesn't matter here.** In the AR(1) condition, SD(z) was 1.085
  at the default (6), 1.085 at 12, and 1.078 at 25.
- **A remaining shortfall of about 3% doesn't come from the weights.** For one
  fixed dataset with oracle weights, the noise alone was redrawn 150 times. The
  true SD of the estimate divided by the mean bootstrap SE had a median of
  1.027 (white noise) and 1.037 (smooth noise) across components, for Q1. Q2
  gave 1.038 and 1.034.

Candidate fixes to test next:

1. **Cross-fitting:** estimate the weights from one half of the run and the
   contrast from the other, then swap halves and average. This makes the
   weights independent of the noise they are applied to, and the estimand
   stays conditional on the weights.
2. **Recompute the weights in every bootstrap draw.** This captures how the
   weights vary, but the target becomes the estimand with population weights,
   and squared weights are themselves biased upward by noise.
3. **The remaining ~3%:** check moving-block end effects (try circular
   blocks) and the residual degrees-of-freedom inflation.

### Cross-fitting the weights (2026-11-21)

`sim.bootstrap_tests` now takes `weight_mode` and `circular`. The weight modes
are:

- `data`: whole-run weights, as tedana does.
- `crossfit`: weights from each half applied to the other half, then averaged.
- `split`: weights from the first half, estimands from the second half only.
- `given`: true-beta (oracle) weights.

There are 250 components per cell, so SD(z) is uncertain by about ±0.045.

| Condition | data | crossfit | split | given (oracle) |
|---|---|---|---|---|
| white | 1.122 | 1.068 | 1.177 | 1.043 |
| smooth | 1.031 | 1.041 | 1.121 | 1.111 |
| tissue confound | 1.087 | 1.071 | 1.164 | 1.055 |
| smooth+echo+AR0.4 | 1.081 | 1.126 | 1.173 | 1.163 |

Q1 coverage was 0.91–0.95 in every column. Q2 SD(z) was 1.02–1.16.

What this shows:

- **The weights are not the cause.** Even oracle weights give SD(z) of
  1.04–1.16, and cross-fitting doesn't help consistently. The weight effect in
  the first diagnostic was within Monte Carlo noise.
- **Cross-fitting costs little power, and split-half costs more.** In the
  power condition, Q1 power was 0.952 with whole-run weights and 0.940 with
  cross-fitting. Q2 power was 0.724 and 0.744. Split-half lowered Q2 power by
  0.05–0.15 in the null conditions' positive components.
- **Circular blocks don't help.** In the fixed-dataset check (white noise,
  oracle weights, noise redrawn 150 times), true SD / mean SE had a median of
  1.056 with moving blocks and 1.054 with circular blocks.
- **The shortfall is in the residual bootstrap itself.** In a second
  fixed-dataset check, the raw (uncorrected) contrast's true SD was 1.094 × the
  bootstrap SE, and the corrected one's was 1.096 × (SD ratio 1.002). So the
  bias correction adds no variance. The bootstrap's spread is about 5–10% too
  small even with white noise and fixed weights.

### Wild bootstrap (2026-11-21)

`sim.bootstrap_tests(..., resample="wild")` keeps each residual at its own time
point and multiplies it by a random sign. The sign is shared across voxels and
echoes, and within blocks of time points (`block=1` is the ordinary wild
bootstrap). Residuals are first divided by √(1 − h_t), the HC2 leverage
adjustment.

**Fixed-dataset check** (oracle weights, noise redrawn 120 times, the same
draws for every method). Values are true SD / mean bootstrap SE, as the median
across 10 components. Each value is uncertain by about ±0.06.

| Noise | Moving blocks | Wild, block = 1 | Wild, block = 6 |
|---|---|---|---|
| white, Q1 | 1.047 | **0.993** | 1.054 |
| white, Q2 | 1.062 | 1.040 | 1.081 |
| smooth+echo+AR0.4, Q1 | 1.082 | 1.300 | 1.077 |
| smooth+echo+AR0.4, Q2 | 1.114 | 1.337 | 1.141 |

What this shows:

- **With white noise, the per-time-point wild bootstrap is calibrated.**
  Methods that use blocks are about 5% too narrow.
- **A likely explanation:** projecting out temporally smooth mixing columns
  makes residuals at nearby time points slightly negatively correlated
  (`Cov(r_t, r_s) = −σ² h_ts`). Block methods treat neighbors within a block as
  carrying their real correlation, so this artifact enters the variance and
  shrinks it.
- **With AR(1) noise, `block = 1` misses the autocorrelation** (30% too
  narrow). Block-sign wild and moving blocks both come out about 8% too narrow.
  That is about the size of the known O(1/b) downward bias of block variance
  estimates with b = 6 under AR(1), ρ = 0.4.
- **Across simulated datasets** (whole-run weights, 250 components per cell),
  the wild bootstrap with block-shared signs gave SD(z) of 1.02–1.12 for Q1
  and 0.99–1.16 for Q2. Moving blocks gave 1.04–1.14 and 1.02–1.12, so neither
  is better overall.

**Proposed next fix: an AR-sieve wild bootstrap.**

1. Fit a low-order AR model to each voxel's residuals.
2. Take the innovations and multiply them by per-time-point random signs,
   shared across voxels and echoes.
3. Pass them back through each voxel's AR filter.

This drops blocks altogether, which removes both the within-block artifact and
the O(1/b) bias, while keeping the spatial and echo correlation.

### AR-sieve wild bootstrap (2026-11-21)

`sim.bootstrap_tests(..., resample="sieve", ar_order=p)` works in three steps:

1. Fit Yule–Walker AR(p) to each voxel-echo series of the leverage-adjusted
   residuals.
2. Multiply the innovations by per-time-point random signs, shared across voxels
   and echoes.
3. Pass them back through each series' AR filter.

A unit check recovered φ ≈ (0.59, 0.00) from AR(1) noise with ρ = 0.6, and the
sieve draws reproduced the noise variance (1.55 vs. 1.56).

**Fixed-dataset check** (oracle weights, noise redrawn 100 times, the same
draws for every method). Values are true SD / mean SE, as the median across 10
components. Each value is uncertain by about ±0.07.

| Noise | Moving blocks | Wild, block = 1 | Sieve AR(1) | Sieve AR(2) |
|---|---|---|---|---|
| white, Q1 / Q2 | 1.017 / 0.992 | 0.994 / 0.973 | 1.023 / 0.996 | 1.047 / 0.998 |
| smooth+echo+AR0.4, Q1 / Q2 | 1.074 / 1.121 | 1.328 / 1.333 | 1.045 / 1.070 | 1.061 / 1.064 |
| smooth+echo+AR0.7, Q1 / Q2 | 1.204 / 1.196 | 1.551 / 1.674 | 1.135 / 1.143 | 1.141 / 1.143 |

**Across simulated datasets** (whole-run weights, 250 components per cell),
SD(z) for moving blocks → sieve AR(2):

| | white | smooth | tissue confound | AR 0.4 | AR 0.7 |
|---|---|---|---|---|---|
| Q1 | 1.086 → 1.080 | 1.126 → 1.096 | 1.117 → 1.024 | 1.166 → 1.167 | 1.154 → 1.091 |
| Q2 | 1.055 → 1.077 | 1.063 → 1.072 | 1.140 → 1.103 | 1.066 → 1.101 | 1.217 → 1.185 |

Q1 coverage went from 0.888–0.932 to 0.920–0.948.

What this shows:

- **The white-noise block shortfall in the earlier diagnostic was Monte Carlo
  noise.** Here moving blocks gave 1.017 with white noise.
- **Under autocorrelation, the sieve does better than blocks but doesn't close
  the gap.** It's 4–6% too narrow at ρ = 0.4 and 14% at ρ = 0.7, against 7–12%
  and 20% for moving blocks.
- **The likely cause is AR coefficients estimated too low.** Fitting the
  regression removes the temporally smooth mixing columns, and with them
  low-frequency power from the residuals. Yule–Walker estimates are also
  biased downward in finite samples. Both shrink the estimated long-run
  variance, which is sensitive to ρ when ρ is high.
- **Across datasets, no method yet reaches SD(z) = 1.** Values are still
  1.02–1.17 with whole-run weights. That is somewhat above the fixed-dataset
  values, so the data-derived weights may add a small part after all.

**Next steps for the harness:**

- Correct the sieve's AR estimates for the projection. The residual
  covariance is `(I − H) Γ (I − H)`, where Γ is the noise autocovariance. Fit
  Γ's AR parameters to match that, rather than fitting the residuals as if they
  were the noise.
- Or calibrate the interval with an iterated (parametric) bootstrap: simulate
  noise from the fitted AR model, measure the SE shortfall in that simulated
  world, and inflate the SE accordingly. Candidates:
  - the residuals' unequal leverage (a wild bootstrap with leverage-adjusted
    residuals would test this)
  - the time courses being temporally smooth and correlated with each other
  - a fully analytic variance for the quadratic form, as a reference
- Consider a **split-half cross-product estimator**, `D = Σ_v w_v (β̂_A' P β̂_B)`
  with A and B the two halves. Its noise has mean zero without any bias
  correction, because the noise in the two halves is independent (apart from
  autocorrelation across the boundary), and its variance has a simple form. Candidates are
  block length, the normal approximation for a quadratic statistic, and
  bootstrap-t.
- Add a Q2 boundary null (an echo profile generated from the control map).
- Raise to 1,000+ components per condition.

### Projection-corrected AR-sieve (2026-11-21)

`resample="sieve_pc"` fits the noise's AR model rather than the residuals'.
The residuals are `r = Q ε` with `Q = I − M(M'M)⁻¹M'`, so the expected sample
autocovariance of the residuals at lag k is `Σ_j A_kj γ_j`, with
`A_kj = tr_k(Q L_j Q) / T` (`sim.residual_lag_operator`). For each voxel-echo
series, `sim.fit_ar_projected` picks the AR(1) or AR(2) coefficients, from a
grid over the stationary region, whose implied residual autocorrelation ratios
best match the observed ones. The lag-0 match then gives the noise variance.
The bootstrap generates unprojected AR noise from these parameters, with shared
random signs on rescaled innovations, and the refit projects it again. A unit
check recovered ρ = 0.390 and 0.691 for true values of 0.4 and 0.7. Plain
Yule–Walker on the residuals gave 0.331 and 0.628.

**Fixed-dataset check** (oracle weights, noise redrawn 80 times, the same draws
for every method). Values are true SD / mean SE, as the median across 10
components, each uncertain by about ±0.08.

| Noise | Moving blocks | Sieve AR(1) | Corrected sieve AR(1) | Corrected sieve AR(2) |
|---|---|---|---|---|
| white, Q1 / Q2 | 1.006 / 1.060 | 1.030 / 1.049 | 0.987 / 1.022 | 1.001 / 1.029 |
| smooth+echo+AR0.4, Q1 / Q2 | 1.081 / 1.060 | 1.066 / 1.024 | 1.017 / 0.977 | 1.029 / 0.984 |
| AR0.7, Q1 / Q2 | 1.171 / 1.159 | 1.098 / 1.102 | 1.008 / 1.003 | 1.023 / 1.016 |

**Across simulated datasets** (whole-run weights, corrected sieve AR(1), 250
components per cell; SD(z) is uncertain by about ±0.05, coverage by about
±0.03):

| | white | smooth | tissue confound | AR 0.4 | AR 0.7 |
|---|---|---|---|---|---|
| Q1 SD(z) | 0.992 | 1.006 | 1.128 | 1.074 | 0.997 |
| Q1 coverage | 0.968 | 0.940 | 0.936 | 0.936 | 0.948 |
| Q2 SD(z) | 1.051 | 0.998 | 1.042 | 1.077 | 1.066 |
| Q2 coverage | 0.932 | 0.964 | 0.932 | 0.924 | 0.952 |

What this shows:

- **The projection correction closes the fixed-dataset SE gap.** At ρ = 0.7,
  the ratio fell from 1.17 (blocks) and 1.10 (plain sieve) to 1.01 for both
  Q1 and Q2. At ρ = 0.4 it is within noise of 1. The correction costs nothing
  with white noise.
- **AR(1) is enough here.** AR(2) is no better, which is expected because the
  simulated noise is AR(1). Real data may need AR(2), and the AR(2) results
  show the extra coefficient costs little.
- **Across datasets, coverage is now 0.924–0.968 for both questions.** That is
  consistent with 0.95 given ±0.03 Monte Carlo error. SD(z) is near 1 except
  under tissue confound for Q1 (1.13) and AR 0.4 (1.07–1.08). Those are 1.5–3
  Monte Carlo SEs above 1, and z values within a dataset are correlated, so
  these could be noise. They could also be the small extra variance from
  data-derived weights noted earlier.

**Next steps for the harness:**

- Make `sieve_pc` with AR(2) the default resampler, so real data with more
  complex autocorrelation are covered.
- Rerun the full harness (Run 2) with `sieve_pc` at 1,000+ components per
  condition. This would show whether the tissue-confound and AR 0.4 SD(z)
  excess is real, and give the rejection rates under the Q1 null.
- Add a Q2 boundary null, and the DIVA and motor-task TE schedules.
- ~~Speed up the resampler.~~ Done; see below.

### Faster sieve bootstrap (2026-11-21)

Profiling one `sieve_pc` call (1,008 voxels, 5 echoes, 200 volumes, 10
components, 199 draws) took 23 s. Of that, 15.5 s was `residual_lag_operator`,
which formed `Q L_j Q` for each of 200 lags. About 7 s was the per-draw AR
filter and refit. Three changes:

- **`residual_lag_operator`** uses
  `Σ_t (Q L_j Q)[t, t+k] = Σ_{|a−b|=j} R_k[a, b]`, with
  `R_k[a, b] = Σ_t Q[t, a] Q[b, t+k]`. That takes one matrix product per lag k
  and a `bincount`, instead of two products for every j.
- **`sieve_noise_betas`** replaces `sieve_draw`. A draw's noise betas are
  linear in its signs: `design' L⁻¹ (u ∘ s) = Σ_t s_t u_t G_t`, with
  `G = L⁻ᵀ design`. G is computed once per series by a backward recursion, and
  then all draws' betas take a single matrix product.
- **The estimands are evaluated in batches of 50 draws** (`weighted_ssr`
  accepts a leading draw axis).

The outputs match the old code to floating-point precision for every
resampler, including the same random draws: relative differences are at most
2 × 10⁻¹². Time per `bootstrap_tests` call:

| Resampler | Before | After |
|---|---|---|
| moving blocks | 2.2 s | 1.8 s |
| wild | 2.0 s | 1.9 s |
| sieve | 6.6 s | 0.6 s |
| sieve_pc, AR(2) | 26.9 s | 1.2 s |

The corrected sieve is now the fastest resampler except the plain sieve. At
about 1.2 s per component set, a 1,000-component run (100 datasets of 10
components) takes about 2 minutes per condition for the bootstrap. The
current `compute_te_variance_permutation` and the surrogate test, which the
harness also runs, will add to that.
