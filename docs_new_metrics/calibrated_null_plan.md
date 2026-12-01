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

### Run 2 (2026-11-21): projection-corrected AR(2) sieve

`run_calibration.py --n-datasets 100 --seed 2 --resample sieve_pc --ar-order 2`:
10 conditions (Run 1's 9 plus smooth+echo+AR0.7), 1,000 components each, 199
draws, whole-run (data) weights. Each condition took 3–5 minutes. Rates have
95% Clopper–Pearson intervals of about ±0.015 near 0.95 and ±0.015 near 0.06.
Those intervals are somewhat too narrow, because components in a dataset share
a T2* map and noise.

**Q1 (S0 vs. T2*)**

| Condition | SD(z) | Coverage | Reject D = 0, α = .05 | α = .01 | Current `p_s0_gt_t2` ≤ .05 |
|---|---|---|---|---|---|
| white | 1.045 | 0.948 | 0.053 | 0.016 | 0.000 |
| smooth | 1.067 | 0.934 | 0.070 | 0.018 | 0.003 |
| smooth+echo | 1.048 | 0.934 | 0.073 | 0.022 | 0.007 |
| smooth+echo+AR0.4 | 1.006 | 0.940 | 0.060 | 0.012 | 0.016 |
| smooth+echo+AR0.7 | 1.013 | 0.945 | 0.058 | 0.014 | 0.039 |
| 3 echoes | 1.044 | 0.944 | 0.063 | 0.018 | 0.046 |
| short scan (T = 100) | 1.099 | 0.926 | 0.080 | 0.027 | 0.033 |
| tissue confound | 1.011 | 0.956 | 0.054 | 0.011 | 0.015 |
| power | 1.029 | 0.945 | **0.948** | 0.931 | 0.266 |
| power, tissue map | 1.005 | 0.950 | **0.941** | 0.926 | 0.256 |

The basic bootstrap interval covered 0.913–0.943, slightly worse than the
normal interval in every condition. The analytic same-time correction
covered 0.927–0.956. The Shapley T2* fraction was defined for every component,
with coverage 0.921–0.956.

**Q2 (local T2* vs. smoothed control map)**

| Condition | SD(z) | Coverage | FP, α = .05 (n) | Power, α = .05 (n) | Current `p_t2` ≤ .05 | Fourier surrogate ≤ .05 |
|---|---|---|---|---|---|---|
| white | 1.061 | 0.941 | 0.000 (808) | 0.880 (192) | 0.322 | 0.107 |
| smooth | 1.007 | 0.946 | 0.001 (807) | 0.756 (193) | 0.347 | 0.107 |
| smooth+echo | 1.003 | 0.959 | 0.005 (816) | 0.614 (184) | 0.319 | 0.092 |
| smooth+echo+AR0.4 | 0.979 | 0.962 | 0.005 (803) | 0.467 (197) | 0.339 | 0.102 |
| smooth+echo+AR0.7 | 1.021 | 0.933 | 0.003 (792) | 0.481 (208) | 0.336 | 0.099 |
| 3 echoes | 1.036 | 0.938 | 0.009 (786) | 0.360 (214) | 0.316 | 0.106 |
| short scan (T = 100) | 1.026 | 0.941 | 0.005 (800) | 0.495 (200) | 0.315 | 0.099 |
| tissue confound, smooth control | 1.021 | 0.949 | 0.009 (466) | 0.809 (534) | 0.725 | 0.543 |
| tissue confound, tissue control | 1.011 | 0.952 | 0.000 (811) | 0.619 (189) | | |
| power | 1.001 | 0.949 | | 0.715 (1000) | 0.970 | 0.926 |
| power, tissue map, smooth control | 1.018 | 0.938 | | 0.892 (1000) | 0.996 | 0.987 |
| power, tissue map, tissue control | 1.022 | 0.943 | | 0.749 (1000) | | |

Without tissue classes, the smooth and tissue control maps are the same, so
their rows match.

What this shows:

- **Autocorrelation is no longer the problem.** The two AR conditions are now
  among the best calibrated (Q1 SD(z) 1.006 and 1.013, rejection 5.8–6.0%).
  In Run 1, with moving blocks, they were the worst.
- **Q1 is close to nominal but slightly liberal.** Rejection of D = 0 at
  α = 0.05 is 5.3–8.0% (Run 1: 6–11%), and 1.1–2.7% at α = 0.01. The remaining
  excess is largest for the short scan (SD(z) 1.10) and the smooth conditions
  (1.05–1.07), not under autocorrelation. Likely sources are the small extra
  variance from data-derived weights and the normal approximation for a
  quadratic statistic with T = 100. A bootstrap-t interval or a small-sample
  inflation of the SE would address it.
- **Q1 power is 94–95%, against 26–27% for the current `p_s0_gt_t2`.**
- **Q2 is calibrated where it can be checked** (SD(z) 0.98–1.06, coverage
  0.933–0.962). The false-positive rates (0–0.9%) are far below α only
  because most null components have Δ well below zero. A boundary null, with
  Δ = 0 exactly, is still needed to show the test is sharp.
- **The tissue control map does its job.** Under the tissue confound, the
  smooth control makes 53% of components truly positive, because the
  tissue contrast in the echo profiles counts as structure the smooth map
  lacks, and the test finds 81% of them. Against the tissue control, 81% of
  components are null and none of those is rejected. The current `p_t2`
  rejects 73% and the Fourier surrogate 54%, so neither can tell tissue
  contrast from local T2* structure.
- **The current Q2 p-values remain badly miscalibrated.** `p_t2` rejects
  32–35% and `p_s0` 39–43% in conditions with no local effect.

**Next steps for the harness:**

- Add the Q2 boundary null.
- Tighten Q1 for short scans: try a studentized (bootstrap-t) interval, or
  inflate the SE by its small-sample shortfall measured in a parametric
  simulation from the fitted noise model.
- Add the DIVA and motor-task TE schedules as conditions.
- Then move to the real-data residual null on DIVA, PAFIN, and the motor task.

### Q2 boundary null (2026-11-21)

`sim.Condition(q2_profile="boundary")` makes every component's true Q2 gain
exactly zero. For each component, it builds two echo profiles from the same
amplitudes: one from the local T2* map, whose gain is ≥ 0, and one from the
control map, whose gain is ≤ 0. The control map is the tissue-aware one when
`tissue=True`. `brentq` then finds the mixture of the two at which the
weighted gain (with true-beta weights) is 0. The Q1 contrast is not held at
zero in these conditions. A check found the true gain to be zero to within
4 × 10⁻¹⁵ of the full-model SSR, and to 4 decimals with data-derived weights.

At this boundary, the one-sided rejection rate over all components is the
test's size. Run with `--n-datasets 100 --seed 4` (1,000 components per
condition) and the projection-corrected AR(2) sieve; each condition took
4–6 minutes.

| Condition (control) | SD(z) | Coverage | Size, α = .05 | Size, α = .01 | Current `p_t2` ≤ .05 | Fourier surrogate ≤ .05 |
|---|---|---|---|---|---|---|
| boundary (smooth) | 1.019 | 0.946 | 0.058 [0.044, 0.074] | 0.015 | 0.922 | 0.737 |
| boundary, AR 0.4 (smooth) | 1.034 | 0.941 | 0.056 [0.043, 0.072] | 0.010 | 0.911 | 0.697 |
| boundary, T = 100 (smooth) | 1.026 | 0.940 | 0.065 [0.051, 0.082] | 0.015 | 0.867 | 0.662 |
| boundary, tissue map (tissue) | 1.002 | 0.954 | 0.048 [0.036, 0.063] | 0.008 | 0.993 | 0.966 |
| boundary, tissue map (smooth) | 1.017 | 0.946 | 0.723 | 0.625 | | |

What this shows:

- **The Q2 test is close to its nominal size at the boundary.** It rejects
  4.8–6.5% at α = 0.05 and 0.8–1.5% at α = 0.01. As for Q1, the short scan
  is the most liberal.
- **The tissue-aware control works as intended.** When the local map adds
  nothing beyond tissue structure, the test against the tissue control
  rejects 4.8%. The test against the smooth control rejects 72%, which is
  correct for that question, since the tissue contrast is real structure the
  smooth map lacks. Which control to use is a choice about what counts as
  "local".
- **The current p-values cannot be used at the boundary.** `p_t2` rejects
  87–99% and the Fourier surrogate 66–97%, even though the local map explains
  the echo profiles no better than the control map.

**Next steps for the harness:**

- Tighten both tests for short scans (Q1 rejects 8.0% and Q2 6.5% at T = 100):
  try a studentized (bootstrap-t) interval, or a small-sample SE inflation.
- Add the DIVA and motor-task TE schedules as conditions.
- Then move to the real-data residual null on DIVA, PAFIN, and the motor task.

### Short scans: leverage adjustment and studentized test (2026-11-21)

At T = 100, Q1 rejects a true null 8.0% of the time (Run 2) and Q2 6.5% (the
boundary null), both at α = 0.05. Three diagnostics and two attempted fixes:

1. **Not the data-derived weights.** Across 80 datasets at T = 100, SD(z) was
   the same with oracle (true-beta) and data-derived weights: Q1 1.08 vs. 1.07,
   Q2 1.07 vs. 1.08. The skew of z was small (−0.06 to +0.31).
2. **Not a leverage (HC0-type) effect.** `sieve_pc` now divides the residuals
   by `sqrt(1 − h_t)` before forming innovations (`leverage_adjust=True`, the
   default). On the same data, this changed true SD / mean SE by only
   0.005–0.02 (T = 100: 0.978 → 0.974 for Q1, 1.040 → 1.033 for Q2), and SD(z)
   across datasets by 0.01–0.02.
3. **The mean SE is about right; the SE varies with the error.** On 4 fixed
   datasets × 120 noise draws at T = 100 (oracle weights), true SD / mean SE
   was 1.02 (Q1) and 0.99 (Q2). However, the SE varied by 14–15% between noise
   draws, and corr(error, SE) was −0.15 (Q1) and −0.21 (Q2). That makes z
   heavier-tailed than normal, roughly like a t-distribution with 25 degrees
   of freedom, which predicts about 6% rejection at 1.96 (observed 6.3–6.7%).
   The earlier single-dataset ratio of 1.07 was dataset-to-dataset variation;
   a second dataset gave 0.98.

**Studentized (bootstrap-t) test.** `sim.studentize` computes each draw's
own SE without an inner bootstrap. For sign-symmetric noise,
`Var q(β + η) = 4 Var L(β, η) + Var q(η)`, with L the bilinear term, and both
variances are taken over the existing draws. The pivots are
`t*_b = (q*_b − mean q*) / SE(β*_b)`, and the test uses their quantiles in
place of ±1.96. At the observed betas, this SE matched the plain bootstrap SE
to within about 1%. It adds about 2 minutes per 1,000-component condition.

Results (1,000 components per condition, `--seed 5`), rejection at α = 0.05,
normal vs. studentized:

| Condition | Q1 SD(z) | Q1 reject D = 0 | Q2 SD(z) | Q2 size (boundary) |
|---|---|---|---|---|
| smooth | 0.970 | 0.054 → 0.060 | 1.053 | |
| smooth+echo | 1.013 | 0.053 → 0.062 | 1.004 | |
| short scan (T = 100) | 1.108 | 0.097 → 0.102 | 1.065 | |
| Q2 boundary | (Q1 not null) | | 1.043 | 0.050 → 0.055 |
| Q2 boundary, T = 100 | (Q1 not null) | | 1.013 | 0.059 → 0.066 |

**The studentized test does not help, and it is slightly worse everywhere.**
The bootstrap pivots are close to normal, so the bootstrap does not reproduce
the extra SE variability seen across noise draws. Whatever drives that
variability is held fixed inside the bootstrap. The most likely candidate is
the per-series noise model: each voxel-echo series gets its own AR(2)
coefficients and variance, estimated from only 100 time points, and every
draw reuses them.

This run's short-scan Q1 rejection (9.7%, normal) is also higher than Run 2's
8.0%. The two runs used different seeds, and this one had the leverage
adjustment on. The difference is within about two Monte Carlo SEs.

**Next steps:**

- Test whether the per-series AR estimation is the source: pool the AR
  coefficients (and the shape of the innovation variance) across voxels,
  either globally per echo or within spatial neighborhoods, and rerun the
  short-scan conditions.
- If pooling fixes it, use neighborhood pooling for real data, where the
  noise autocorrelation varies smoothly in space.
- Drop `studentize` from the default path if it doesn't earn its cost.

### Pooled AR coefficients (2026-11-22)

`fit_ar_projected(..., pool=True)` (`ar_pool=True` in `bootstrap_tests`,
`--ar-pool` in the runner) averages the residual autocorrelations over voxels
within each echo before matching, so every voxel of an echo shares one set of
AR coefficients. The noise variance is still estimated per series. At T = 100,
both fits recover the mean coefficient (0.01, 0.39, and 0.68 for true ρ = 0,
0.4, and 0.7), and pooling cuts the spread of the fitted coefficient across
series from about 0.10 to about 0.02.

The studentized test is now opt-in (`studentized=True`, `--studentized`).

Paired run: the same seed (`--seed 6`), so the datasets and bootstrap signs
match; 1,000 components per condition; rejection at α = 0.05.

| Condition | Q1 SD(z), per-series → pooled | Q1 reject D = 0 | Q2 SD(z) | Q2 size (boundary) |
|---|---|---|---|---|
| smooth | 1.055 → 1.049 | 0.065 → 0.063 | 1.047 → 1.047 | |
| smooth+echo+AR0.4 | 1.046 → 1.043 | 0.065 → 0.063 | 1.036 → 1.033 | |
| short scan (T = 100) | 1.017 → 1.001 | 0.068 → 0.060 | 0.989 → 0.982 | |
| Q2 boundary, T = 100 | (Q1 not null) | | 1.056 → 1.047 | 0.060 → 0.062 |

What this shows:

- **Per-series AR estimation is at most a small part of the excess.** Pooling
  lowered Q1 rejection at T = 100 from 6.8% to 6.0% and changed everything
  else by 0.3 points or less.
- **The short-scan excess varies a lot between seeds.** At T = 100, Q1
  rejection was 8.0% (Run 2, seed 2), 9.7% (seed 5), and 6.8% here (seed 6).
  With 1,000 components the nominal 95% interval is about ±1.6 points, but
  the 10 components of a dataset share a T2* map and noise, so the effective
  sample is closer to 100 datasets and the real Monte Carlo error is larger.
  Pooled over the three seeds, T = 100 rejects about 8%, and T = 200 about
  5.5–7%.
- **A remaining candidate is the per-series noise variance.** It is
  estimated from only T − C degrees of freedom per series (CV about 15% at
  T = 100), the bootstrap holds it fixed, and the weights are concentrated on
  few voxels (component amplitudes are log-normal), so those errors don't
  average out. That would explain an SE that varies about 14% between noise
  draws, as measured. Two ways to address it: smooth the variance estimates
  spatially, or keep them and replace ±1.96 with t quantiles using a
  Satterthwaite effective df computed from each voxel's share of the
  variance.

### DIVA and motor-task echo schedules (2026-11-22)

The short-scan excess is accepted for now (about 8% Q1 rejection at
α = 0.05 for T = 100; see above).

`sim.Condition` now takes `tes` (seconds). When it isn't set, the condition
uses the first `n_echos` of `sim.TES`, PAFIN's schedule. `run_calibration.py`
adds three conditions per real-data schedule, all with the noisy settings
(smooth noise that grows with TE and is correlated across echoes) and AR 0.4:

- **DIVA:** 4 echoes at 11.8, 28.0, 44.3, and 60.5 ms; 300 volumes.
- **Motor task:** 5 echoes at 10.8, 28.0, 45.3, 62.5, and 79.7 ms; 210 volumes.

Run with `--n-datasets 100 --seed 7` (1,000 components per condition), using
the projection-corrected AR(2) sieve with per-series fits. Each condition took
2–3 minutes.

**Q1 (S0 vs. T2\*)**, α = 0.05:

| Condition | SD(z) | Coverage | Proposed: reject D = 0 | Current `p_s0_gt_t2` ≤ .05 |
|---|---|---|---|---|
| DIVA, null | 1.016 | 0.950 | 0.051 | 0.042 |
| motor, null | 1.033 | 0.944 | 0.064 | 0.030 |
| DIVA, Q1 not null (boundary / power) | 1.027 / 1.026 | 0.949 / 0.937 | 0.922 / 0.914 | 0.264 / 0.253 |
| motor, Q1 not null (boundary / power) | 1.013 / 1.051 | 0.946 / 0.940 | 0.936 / 0.930 | 0.254 / 0.272 |

**Q2 (local T2\* vs. smoothed control map)**, α = 0.05:

| Condition | SD(z) | Coverage | Proposed | Current `p_t2` ≤ .05 | Fourier surrogate ≤ .05 |
|---|---|---|---|---|---|
| DIVA, null | 1.026 | 0.952 | FP 0.005 (n = 796) | 0.339 | 0.094 |
| DIVA, boundary | 1.013 | 0.946 | size 0.053 | 0.801 | 0.553 |
| DIVA, power | 1.014 | 0.952 | power 0.403 | 0.899 | 0.776 |
| motor, null | 0.990 | 0.949 | FP 0.003 (n = 800) | 0.340 | 0.101 |
| motor, boundary | 1.017 | 0.939 | size 0.056 | 0.836 | 0.626 |
| motor, power | 1.024 | 0.941 | power 0.484 | 0.925 | 0.835 |

At α = 0.01 the boundary size was 0.010 (DIVA) and 0.011 (motor).

What this shows:

- **Both tests stay calibrated with the real-data schedules.** Q1 rejects a
  true null 5.1% (DIVA) and 6.4% (motor) of the time, and Q2's size at the
  boundary is 5.3% and 5.6%. SD(z) is 0.99–1.05 throughout.
- **Q1 power is 91–94%** against 25–27% for the current `p_s0_gt_t2`.
- **Q2 power is lower with DIVA's schedule** (40% vs. 48% for the motor task
  at the same noise). DIVA has 4 echoes up to 60.5 ms, and the motor task 5
  up to 79.7 ms. A shorter TE range leaves less leverage to tell local from
  smoothed T2* apart, as with 3 echoes in Run 2.
- **The current Q2 p-values remain unusable.** At the boundary, `p_t2`
  rejects 80–84% and the Fourier surrogate 55–63%.

**Next step:** the real-data residual null on DIVA, PAFIN, and the motor task.

### Real-data null: pilot and a zero-signal problem (2026-11-22)

`calibration/real_null.py` builds the real-data null for each run:

1. Load the per-echo data in the mask, demean each series, and subsample voxels
   on a regular grid (`--stride 2`).
2. Fit the run's ICA mixing matrix and keep the residuals.
3. Circularly shift the residuals in time, jointly for all voxels and echoes,
   so every true beta is exactly zero.
4. Run `sim.bootstrap_tests` with the run's mixing matrix, and optionally the
   current `compute_te_variance_permutation`.

The T2\* control map is computed on the full mask before subsampling.
`sim.segment_bootstrap` now processes components in chunks (`comp_chunk`) to
bound memory; that leaves every output unchanged.

Pilot inputs:

- **Motor task:** sub-01 handgrasp run-1, with the mixing matrix and T2\* map
  from `ds007661-kapparho-heldout/.../source-1_weight-optcom_mean`, which
  dropped 10 dummy volumes.
- **DIVA:** sub-Blossom ses-01 EIRT run-1, with the mixing matrix from
  `regressor-kapparho/stage3/.../seed-1_weight-optcom_mean`.
- **PAFIN:** most per-echo files are git-annex links without content. Only
  sub-20188 (excluded) and sub-20463 rat PA run-01 have data, and the latter
  has no mixing matrix, so tedana was run on it locally.

**Motor-task pilot** (13k voxels, 33 components, 200 volumes; 3 shifts, 99
component tests; rejection at α = 0.05):

| Variant | Q1 SD(z), mean(z) | Q2 SD(z) | Q1, Q2 rejection |
|---|---|---|---|
| proposed, data weights | 0.55, +0.57 | 0.62 | 0%, 0% |
| + corrected SE (see below) | 0.64, +0.65 | 0.89 | 1%, 3% |
| cross-fitted weights, corrected SE | 0.68, −0.22 | 0.67 | 0%, 2% |
| current `p_t2` / `p_s0` / `p_s0_gt_t2` | | | 40% / 89% / 76% |

Each shift took about 2 minutes, with a peak of about 7 GB.

**Two problems at zero signal**, which the simulations hid because the
signal dominated:

- **The bootstrap SE is too large.** The draws are centered on noisy betas,
  so for a quadratic form `q`, `E[Var*] = 4 β'PΣPβ + 6 tr((PΣ)²)`, whereas
  the true variance is `4 β'PΣPβ + 2 tr((PΣ)²)`. For sign-symmetric noise,
  `2 tr((PΣ)²) = Var q(η)`, which the bootstrap noise alone estimates.
  `bootstrap_tests` now also returns `*_se_c`, with
  `SE_c² = max(Var(draws) − 2 Var q(η), Var q(η))`.
- **Data-derived weights bias Q1.** The weight (mean over echoes of β̂)²
  measures β̂ along a flat, S0-like profile, so under pure noise the
  heavily weighted voxels are those whose noise looks S0-like. The bootstrap
  holds the weights fixed and cannot see this.

**Is the null construction to blame?** Shifted residuals have already had
the mixing matrix projected out once. The simulator settles it: pure noise
with every true beta zero, tested both as raw noise and as shifted residuals
of the noise (smooth+echo+AR0.4, 40 datasets, 400 component tests per row):

| Weights, SE | Q1 SD(z) | Q1 mean(z) | Q1 reject | Q2 SD(z) | Q2 reject |
|---|---|---|---|---|---|
| data, plain | 0.45 | −1.56 | 0.18 | 0.81 | 0.007 |
| data, corrected | 0.48 | −1.75 | 0.29 | 0.93 | 0.022 |
| cross-fit, plain | 0.62 | +0.05 | 0.00 | 0.57 | 0.003 |
| cross-fit, corrected | 0.86 | +0.07 | 0.015 | 0.83 | 0.035 |

Shifted residuals gave SDs within 0.04 and means within 0.1 of raw noise, so
**the construction is not the problem; the method is.** With data-derived
weights, Q1 is strongly biased at zero signal. Its direction depends on how
the noise varies across echoes: negative in this simulation, positive in the
motor-task data. In the simulator it rejects 18–29%. Cross-fitting the
weights removes the bias, and the corrected SE brings both tests most of the
way to calibrated (SD(z) 0.83–0.86, so still about 15% conservative).

**Open questions before the full real-data run:**

- Make cross-fitted weights and the corrected SE the defaults, then rerun
  the harness's signal conditions to check that they don't break the
  calibration found there. Cross-fitting halves T for each segment, which
  matters most for short scans.
- Find the remaining 15% conservatism at zero signal, or accept it.

### New defaults: cross-fitted weights and the corrected SE (2026-11-22)

`sim.bootstrap_tests` now defaults to `weight_mode="crossfit"`, and `*_se` is
the corrected SE (`se_correction=True`); the plain SD of the draws is in
`*_se_raw`. `sim.Condition(zero_signal=True)` sets every true beta to zero and
keeps the noise level, and the harness has two such conditions (T = 200 and
T = 100). The runner reports SD(z), mean(z), and rejection rates with both
SEs. `real_null.py` defaults to cross-fitting, with `q*_z` using the corrected
SE and `q*_zraw` the plain one.

**Real-data null pilots with the new defaults** (3 shifts per run; rejection
at α = 0.05):

| Run | Voxels (stride 2), echoes, volumes, components | Q1 SD(z), mean(z) | Q2 SD(z) | Q1, Q2 rejection | Current `p_t2` / `p_s0` / `p_s0_gt_t2` |
|---|---|---|---|---|---|
| DIVA sub-Blossom EIRT run-1 | 10,946, 4, 300, 111 | 0.57, −0.32 | 0.65 | 0.000, 0.015 | 0.57 / 0.66 / 0.42 |
| PAFIN sub-20463 rat PA run-01 | 22,383, 5, 363, 45 | 0.71, −0.35 | 0.77 | 0.015, 0.037 | 0.72 / 0.79 / 0.16 |

With the plain SE, SD(z) was 0.47–0.53 throughout. Each shift took 5–7
minutes, with a peak of about 11 GB. The PAFIN mixing matrix and T2\* map come
from a local tedana run (`--seed 42`, default options) on that run's
fMRIPrep echoes.

- **The current p-values are unusable on real data.** They reject 16–79% of
  components whose true betas are all zero.
- **The proposed tests are conservative on real data, more than in the
  simulator.** The corrected SE moves SD(z) from about 0.5 to 0.57–0.77, still
  short of 1. Q1 also keeps a mean of about −0.3 even with cross-fitting.
- These are 3 shifts of one run each, so the components are far from
  independent; treat them as a pilot.

### Run 3: harness with the new defaults (2026-11-22)

All 23 conditions, 100 datasets each (1000 components), seed 8, with
cross-fitted weights and the corrected SE. Rejection at α = 0.05.

**Zero signal** (every true beta is zero):

| Condition | Q1 SD(z), corrected / raw SE | Q1 mean(z) | Q1 rejection, corrected / raw | Q2 SD(z), corrected / raw | Q2 rejection, corrected / raw |
|---|---|---|---|---|---|
| zero signal (T = 200) | 0.92 / 0.67 | +0.05 | 0.023 / 0.001 | 0.85 / 0.59 | 0.025 / 0.004 |
| zero signal, T = 100 | 0.94 / 0.70 | −0.09 | 0.037 / 0.005 | 0.89 / 0.62 | 0.039 / 0.009 |

Cross-fitting removes the Q1 bias at zero signal in the simulator (mean(z)
was about −1.6 with data weights). The corrected SE brings SD(z) from about
0.67 to 0.92 (Q1) and from about 0.6 to 0.85–0.89 (Q2). The tests stay
somewhat conservative but no longer almost never reject.

**Conditions with signal.** In Q1 the corrected and raw SE are identical to
three decimals, and in Q2 they differ by at most about 0.04 in SD(z), so the
correction changes nothing where it shouldn't. Compared with the earlier runs
(data weights):

| Condition | Q1 SD(z), Run 3 / earlier | Q1 size, Run 3 / earlier | Q2 boundary size, Run 3 / earlier |
|---|---|---|---|
| white | 0.995 / 1.045 | 0.059 / 0.053 | |
| smooth | 1.065 / 1.067 | 0.081 / 0.070 | |
| smooth+echo | 1.058 / 1.048 | 0.069 / 0.073 | |
| smooth+echo+AR0.4 | 1.080 / 1.006 | 0.074 / 0.060 | |
| smooth+echo+AR0.7 | 1.021 / 1.013 | 0.057 / 0.058 | |
| 3 echoes | 1.027 / 1.044 | 0.059 / 0.063 | |
| short scan (T = 100) | 1.130 / 1.099 | 0.086 / 0.080 | |
| tissue confound | 1.071 / 1.011 | 0.067 / 0.054 | |
| DIVA TEs, null | 1.043 / 1.016 | 0.064 / 0.051 | |
| motor TEs, null | 1.062 / 1.033 | 0.071 / 0.064 | |
| Q2 boundary | | | 0.044 / 0.058 |
| Q2 boundary, AR0.4 | | | 0.055 / 0.056 |
| Q2 boundary, T = 100 | | | 0.061 / 0.065 |
| Q2 boundary, tissue map (tissue control) | | | 0.049 / n/a |
| DIVA TEs, Q2 boundary | | | 0.050 / 0.053 |
| motor TEs, Q2 boundary | | | 0.062 / 0.056 |

- Q2 is unchanged: boundary sizes are 0.044–0.062.
- Q1 size rises slightly, from an average of about 0.062 to 0.069 across the
  ten null conditions, and SD(z) by about 0.02. The runs use different seeds
  and most differences are inside the Clopper–Pearson intervals, but the
  direction is consistent (8 of 10). Cross-fitted weights are noisier, which
  plausibly adds a little variance that the bootstrap doesn't see.
- Power costs little: Q1 power 0.938 vs. 0.948 (power) and 0.932 vs. 0.941
  (power, tissue map).

**Verdict.** The new defaults fix the zero-signal failure in the simulator at
a cost of about one point of Q1 size where there is signal. The real-data
pilots remain more conservative (SD(z) 0.57–0.77, Q1 mean about −0.3) than
the simulator's zero-signal conditions (0.85–0.94, mean ≈ 0), so the remaining gap
is something the simulator doesn't reproduce.

### Diagnosis: why the real-data null is more conservative (2026-11-22)

The real-data pilots gave SD(z) 0.57–0.77 and a Q1 mean(z) of about −0.3,
compared with 0.85–0.94 and about 0 in the simulator's zero-signal conditions.
Scratchpad scripts `diag12.py`–`diag18.py` tested five explanations in turn.

**Ruled out:**

1. *Number of components.* The simulator uses 10 components; DIVA has 111
   (with cross-fitting, 111 per half of 150 volumes). Sweeping C in the
   simulator (T = 200, C = 10–75) keeps Q1 SD(z) at 0.89–1.05, though Q1
   mean(z) drifts to −0.33 at C/(T/2) = 0.75. On DIVA, testing a random 10, 40,
   or all 111 components gives the same Q1 SD(z) (0.62, 0.58, 0.59).
2. *Projecting out many components before shifting.* In the simulator,
   residuals of a 10-, 45- or 111-component fit, shifted and tested on 10
   components, behave like raw noise (Q1 SD(z) 0.86–0.91).
3. *The bootstrap's noise model.* On DIVA, the betas over all 299 circular shifts
   give the null's actual distribution exactly (via FFT). The sieve_pc draws
   match it: per-echo beta variances within 0–10%, cross-echo correlations
   within 0.01, and the SDs of the quadratic forms (median ratio 1.005 for Q1,
   1.06 for Q2).
4. *Data-derived or cross-fitted weights.* With fixed weights from the
   original run's ICA maps, which are independent of the null noise, DIVA's Q1
   SD(z) is still 0.59 (data weights 0.65, cross-fitted 0.55; Q2 0.70, 0.81,
   0.68).
5. *A self term in the bilinear variance.* Removing each time point's own
   contribution from Var\*L changed nothing (Q1 SD(z) 0.58). The null betas lie
   outside the span of the resampled residuals, so there is no shared term to
   remove. The code was reverted.

**Cause: low effective rank of the quadratic forms.** The per-component
estimate's spread across shifts is about half its SE (median ratio 0.52 for
Q1). The Gaussian identities behind the corrected SE hold on average:
Var q\* ≈ 2 tr(PΣPΣ) to within 0.75–1.17. But the plug-in bilinear variance
Var\*L(β̂, η\*) ranges from 0.03 to 3.8 times its expectation across
components. At zero signal both the estimate and its SE depend on the same few
noise coordinates. A large estimate comes with a large SE, so z is squeezed
into a bounded, left-shifted ratio.

A toy model reproduces this. Let q = Σᵢ (xᵢ² − 1) over n_eff equal
directions, with the harness's corrected SE:

| n_eff | 1 | 2 | 3 | 5 | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|---|---|---|---|
| SD(z) | 0.51 | 0.61 | 0.66 | 0.71 | 0.77 | 0.85 | 0.91 | 0.97 |
| mean(z) | −0.20 | −0.19 | −0.17 | −0.15 | −0.13 | −0.09 | −0.06 | −0.02 |

The full-model SSR's effective rank, 2 E[q\*]² / Var q\*, has a median of about
25 (11.6–35.1) in the simulator's zero-signal condition and 3.0 (1.2–27.5) on
DIVA. That puts the simulator at SD(z) ≈ 0.85 and DIVA at ≈ 0.65, as
observed. Real noise is dominated by a few spatially extended patterns, and
the weights concentrate on the ICA maps' peaks, so few directions carry the
quadratic forms. The simulator's spatially independent noise, smoothed by only
1.5 voxels, spreads them over many directions.

**What this means.**

- The zero-signal conservatism is a property of a plug-in SE for a quadratic
  form near zero, not a defect of the bootstrap. Better noise modeling won't
  remove it.
- At zero signal it is safe: false positives are rarer than nominal. These are
  components with no TE-dependent signal, so neither test can say anything
  about them anyway.
- The simulator's signal conditions were calibrated at n_eff ≈ 25. It is still
  untested whether calibration holds at real-data n_eff ≈ 3 when there is
  signal: at the Q1 null (D = 0 with β ≠ 0) and the Q2 boundary. With weak
  signal, a low-rank SE could err in either direction. That needs a
  semi-synthetic test: real shifted residuals plus planted components with a
  known D = 0 or Δ = 0.

## Full real-data null (2026-11-23)

15 runs: motor run-1 for sub-01 to sub-08 (5 echoes, 200 volumes, 33–77
components); DIVA, two tasks for each of Blossom, Bubbles and Buttercup (4
echoes, 236–300 volumes, 48–111 components); PAFIN sub-20463 (5 echoes, 363
volumes, 45 components; the only PAFIN subject with local data, other than the
excluded sub-20188). Full-model residuals were circularly shifted in time, 5
shifts per run, voxel stride 2, cross-fitted weights, corrected SE. Every true
beta is zero, so every rejection is a false positive. 4,315 component tests.

| | all | motor | DIVA | PAFIN |
|---|---|---|---|---|
| Q1 SD(z) (raw) | 0.73 (0.55) | 0.77 (0.58) | 0.68 (0.51) | 0.61 (0.46) |
| Q1 mean(z) | −0.12 | −0.17 | −0.04 | −0.36 |
| Q1 rejection, 0.05 | 0.006 | 0.008 | 0.005 | 0.000 |
| Q2 SD(z) (raw) | 0.74 (0.53) | 0.75 (0.51) | 0.74 (0.54) | 0.68 (0.47) |
| Q2 mean(z) | −0.17 | −0.13 | −0.22 | 0.00 |
| Q2 rejection, 0.05 | 0.009 | 0.011 | 0.007 | 0.013 |
| Rejections at 0.01 (Q1, Q2) | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| Current `p_t2` rejection, 0.05 | 0.54 | 0.45 | 0.62 | 0.72 |
| Current `p_s0` rejection, 0.05 | 0.66 | 0.74 | 0.57 | 0.74 |
| Current `p_s0_gt_t2` rejection, 0.05 | 0.45 | 0.70 | 0.22 | 0.12 |

Per run, Q1 SD(z) ranges 0.60–0.86 and Q2 SD(z) 0.68–0.81; the highest
per-run rejection rate at 0.05 is 0.021 (Q2, Bubbles ses-03). No run is
anticonservative. The pooled Clopper–Pearson intervals treat components of one
run as independent and are too narrow, but the per-run spread shows the
conclusion does not hinge on one run.

**Reading.**

- The new tests hold size on real noise in all three datasets: false
  positives at 0.05 are 0.5–1.3%, at 0.01 none. They are conservative at zero
  signal, as the low-effective-rank diagnosis predicts (SD(z) 0.6–0.8).
- The current permutation p-values are not valid on this null: 45–74% of
  pure-noise components are called significant at 0.05, and `p_s0_gt_t2`
  ranges from 4% to 99% of components depending on the run. They cannot be
  read as p-values.
- Open: calibration with signal at real-data n_eff (the semi-synthetic test
  above). This run says nothing about power or about size at the Q1 null with
  nonzero betas.

## Semi-synthetic test: real noise plus planted signal (2026-11-23)

`calibration/semi_synth.py`. The same 15 runs as the full real-data null, 2
circular shifts of the full-model residuals each, cross-fitted weights,
corrected SE. For every component of a run, new betas are planted on the real
mixing matrix. Their amplitude maps are the run's own echo-averaged component
maps (with 30% voxelwise jitter for the S0 and T2\* parts), rescaled to the real
maps' norm times a level: 1.0 (real strength) or 0.3 (weak). The weights
therefore concentrate where the real ones do, and the noise keeps its low
effective rank. Two conditions, built as in `sim.simulate`:

- `q1_null`: local-T2\* profiles with D = 0 exactly under the true-beta
  weights. Q2's true gain is positive, so this also gives Q2's power.
- `q2_boundary`: a mix of local- and control-map profiles with Δ = 0 exactly
  under the true-beta weights. D is not 0.

The tests use cross-fitted weights estimated from the data, so the conditional
truth (planted betas, observed weights) is near zero rather than exactly zero.
At real strength, |D_true| / SE has a median of 0.03 at the Q1 null (90% within
±0.17), and |Δ_true| / SE a median of 0.01 at the Q2 boundary (all within
±0.39). Coverage of the conditional truth is exact regardless; the rejection
rates below are therefore *approximate* sizes. Keeping only components with
|truth| / SE < 0.25 gives the same rates (Q1 0.032 instead of 0.037; Q2
unchanged).

Each condition and level has 1,726 component tests (DIVA 796, motor 840, PAFIN
90) from 15 runs × 2 shifts. Components within a run share noise, so the 95%
intervals are bootstraps over runs (2,000 resamples).

| | Q1 null, 1.0 | Q1 null, 0.3 | Q2 boundary, 1.0 | Q2 boundary, 0.3 |
|---|---|---|---|---|
| Q1 SD(z) (raw) | 0.91 (0.72) | 0.77 (0.58) | 0.93 (0.73) | 0.77 (0.58) |
| Q1 mean(z) | −0.21 | −0.17 | −0.20 | −0.17 |
| Q1 coverage | 0.964 [0.947, 0.978] | 0.984 [0.975, 0.992] | 0.962 [0.949, 0.972] | 0.986 [0.977, 0.993] |
| Q1 reject D = 0, 0.05 | **0.037** [0.023, 0.054] (approx. size) | **0.014** [0.008, 0.024] (approx. size) | 0.375 | 0.049 |
| Q2 SD(z) (raw) | 0.85 (0.64) | 0.76 (0.54) | 0.84 (0.64) | 0.75 (0.54) |
| Q2 coverage | 0.974 [0.965, 0.982] | 0.990 [0.984, 0.995] | 0.977 [0.965, 0.986] | 0.988 [0.982, 0.993] |
| Q2 reject, all components, 0.05 | – | – | **0.017** [0.010, 0.025] (approx. size) | **0.016** [0.009, 0.024] (approx. size) |
| Q2 power (Δ > 0), 0.05 | **0.203** [0.130, 0.293] | **0.032** [0.018, 0.050] | – | – |
| Current `p_s0_gt_t2` ≤ 0.05 | 0.128 | 0.316 | 0.233 | 0.307 |
| Current `p_t2` ≤ 0.05 | 0.966 | 0.731 | 0.917 | 0.685 |

By dataset (no run-level intervals; PAFIN is one run):

- Q1 approximate size at real strength: DIVA 0.030, motor 0.040, PAFIN 0.067.
- Q2 power at real strength: DIVA 0.19, motor 0.18, PAFIN 0.52 (one run, so
  not a dataset-level estimate).
- Current `p_s0_gt_t2` at the Q1 null, real strength: DIVA 0.05, PAFIN 0.04,
  motor 0.21; weak: motor 0.52.
- Per-run SD(z) at real strength: Q1 0.63–1.13, Q2 0.53–1.05. No run is
  clearly anticonservative; the highest per-run Q1 SD(z), 1.13 (Buttercup
  ses-02), comes from about 100 tests.

**Limits of the design.**

- "Level 1.0" is only roughly real strength. The planted amplitude maps are
  the run's *estimated* echo-averaged betas, which include estimation noise,
  so their norms overstate the latent signal somewhat. This does not affect
  calibration, which is judged against the planted betas, but the power
  figures are at an approximately real, not exactly real, signal level.
- The planted maps and the noise come from the same run, so the noise is not
  independent of the planted signal's spatial pattern. Circular shifting
  breaks their temporal alignment but not this spatial overlap.

**Reading.**

- **Q1 holds (approximate) size with signal at real-data noise structure:**
  3.7% [2.3, 5.4] at real strength and 1.4% when weak, with coverage of
  96–99%. The conservatism weakens as signal grows (SD(z) 0.77 → 0.91),
  consistent with the low-effective-rank explanation, and never turns into
  excess rejection. The pilot's positive mean(z) (+0.35, one run) did not
  hold up: the pooled mean is about −0.2.
- **Q2 holds (approximate) size** (1.6–1.7% at the boundary) **but has little
  power**: 20% [13, 29] of components whose echo profiles truly follow the
  local T2\* map are detected at real strength, and 3% when weak.
- **The current p-values fail here too.** `p_s0_gt_t2` rejects 13–32% of
  components at the Q1 null (motor up to 52%), and `p_t2` rejects 69–92% at
  the Q2 boundary.
- Not measured: Q1's power in a designed condition. The `q2_boundary`
  rejections of D = 0 (37.5% at real strength) depend on randomly drawn
  S0/T2\* balances, not on a controlled effect size.

## Q1 versus kappa/rho against manual labels (2026-11-23)

Reference standard: the motor dataset authors' manual accept/reject labels
(ds004662 `derivatives/manual_ica/task-handgrasp_ica-classification.xlsx`) for
their own ICA decompositions, 16 runs (run-1 and run-2 of sub-01 to sub-08),
693 components, 129 accepted. kappa, rho, and tedana's classification (baseline
tree) come from tedana run on the authors' mixing matrices
(`ds007661-kapparho-heldout/.../source-authors_weight-optcom_mean`). Q1 and Q2
were computed once on the real data with the same mixing matrices
(`calibration/real_q1.py`: stride 2, cross-fitted weights, corrected SE, 199
draws). AUCs have run-level (cluster) bootstrap intervals.

| Score (higher = more BOLD-like) | AUC, manual accept vs. reject |
|---|---|
| kappa | 0.83 [0.79, 0.88] |
| −rho | 0.88 [0.85, 0.90] |
| kappa − rho | 0.89 [0.86, 0.92] |
| log(kappa / rho) | **0.91** [0.88, 0.93] |
| Q1, −z (T2\*-like positive) | **0.64** [0.59, 0.69] |
| Q1, −D (raw bias-corrected contrast) | 0.54 |
| Q1 Shapley T2\* fraction (defined for 114) | 0.76 [0.57, 0.90] |
| Q2 z | 0.68 [0.62, 0.73] |

| Decision rule | Accepted | Sensitivity | Specificity | Balanced accuracy |
|---|---|---|---|---|
| tedana (baseline tree) | 422 | 0.977 | 0.475 | 0.726 |
| Q1: accept if T2\*-like (z < −1.96) | 73 | 0.256 | 0.929 | 0.592 |
| Q1: accept unless S0-like (z ≤ 1.96) | 629 | 0.946 | 0.101 | 0.523 |
| Q1: accept if D < 0 | 352 | 0.667 | 0.528 | 0.598 |
| tedana and not S0-like | 406 | 0.922 | 0.491 | 0.707 |

- Q1 reaches |z| > 1.96 for only 20% of components; 86 of the 126 components
  that tedana and the raters both accept are "unclear". Of tedana's 296
  manually rejected acceptances, Q1 calls 9 S0-like and 28 T2\*-like.
- The gap is not only power. Split at the median variance explained, Q1's AUC
  is 0.65 in both halves while log(kappa/rho)'s is 0.92, and the raw contrast
  D is near chance (0.54). Spearman ρ between Q1's z and log(kappa/rho) is
  0.27.
- Task-flagged components (11): Q1 calls 3 T2\*-like, 8 unclear.
  Motion-flagged (303): 13 S0-like, 29 T2\*-like, 261 unclear.

**Caveats.** The labels are not a pure S0-versus-T2\* reference: raters also
reject BOLD-like physiological and vascular noise, which Q1 is not meant to
catch. The raters probably saw tedana's kappa/rho when labeling (not confirmed
from the dataset's files), which would favor kappa/rho. One dataset, 5 echoes.

**Reading.** As defined, Q1 is a valid test but a poor classifier: it ranks
components far worse than kappa/rho, including log(kappa/rho), which is a
contrast of the same two models. A likely cause is the scaling: D weights each
voxel's SSR by the squared echo-mean beta, so it grows with the fourth power of
amplitude and is dominated by a few voxels, while kappa and rho are per-voxel
fit ratios (scale-free) averaged with normalized map weights.

### Which part of the contrast matters (point estimates)

Scratchpad `normq1.py` / `auc_norm.py`, same 693 components. For each
component, from per-voxel echo betas b (fit on the authors' mixing, voxel
stride 2, no adaptive echo mask), with S0 and T2\* one-regressor models:

- **Weights** (the rows' three columns): β² = (echo-mean beta)², as Q1 uses;
  t² = squared residual-variance t-statistic in the optimally combined data;
  tedana = `dependence.calculate_weights` (standardized parameter estimates of
  the optimally combined data) squared, the weights tedana's kappa/rho use.
- **Per-voxel scaling** (the rows): raw D; D / Σw; the scale-free contrast
  (SSR_T2 − SSR_S0) / ||b||²; the weighted mean of log(F_T2 / F_S0); and
  log(weighted-mean F_T2 / weighted-mean F_S0), i.e. log(kappa/rho) recomputed.
- **Bases**: from the T2\* map (as Q1 uses), or from the mean signal (tedana's).

Replica check, with mean-signal bases and tedana's weights: Spearman 0.99
(kappa), 0.98 (rho), and 0.99 (log kappa/rho) with tedana's stored values.

| Score, T2\*-map bases | β² weights | t² weights | tedana weights |
|---|---|---|---|
| −D | 0.52 | 0.66 | 0.63 |
| −D / Σw | 0.53 | 0.66 | 0.64 |
| (SSR_T2 − SSR_S0) / ‖b‖², weighted mean | 0.70 | 0.83 | 0.83 [0.80, 0.87] |
| log(F_T2 / F_S0), weighted mean | 0.71 | 0.87 | 0.86 [0.83, 0.89] |
| log(weighted F_T2 / weighted F_S0) | 0.71 | 0.92 | 0.91 [0.89, 0.94] |

Mean-signal bases add 0.00–0.03 to every cell. For reference, the stored
log(kappa/rho) is 0.91 and Q1's bootstrap z is 0.64.

- Both ingredients matter. Noise-normalized weights (t² or tedana's) raise
  every normalized score by about 0.12–0.21 over β². Per-voxel normalization
  raises the AUC from about 0.65 (raw D) to 0.83–0.87 with the same weights.
- Only the kappa/rho form, log of the ratio of weighted mean F values,
  reaches 0.91–0.92. That is kappa/rho recomputed with T2\*-map bases, not a
  normalized D; the scale-free per-voxel contrast reaches 0.83, and the mean
  log F ratio 0.86–0.87.
- T2\*-map versus mean-signal bases makes little difference *within this
  replica*. The replica omits tedana's adaptive echo mask and uses a voxel
  subset, so this is not a statement about tedana's exact scores.

**Limits.** These are full-run point estimates with data-derived weights: no
cross-fitting, no bias correction, no SE. They show how alternative contrasts
would rank components, not that a modified Q1 test would stay calibrated. The
normalized scores are ratios rather than quadratic forms, so the bias
correction and corrected SE of `sim.bootstrap_tests` would have to be reworked
and recalibrated before any of them could replace Q1's test. The labels'
caveats above apply here too.

## Design: a calibrated, normalized Q1 (2026-11-23, revised after review)

### Revised strategy (2026-11-28): calibrated inference first

**Goal.** A rigorous alternative to comparing kappa and rho directly. Kappa
and rho are weighted F statistics of two separate one-regressor fits, each
tested against zero, so comparing them is not a test of one model against the
other. Q1 contrasts the S0 and T2\* fits on the same echo betas. The target
is a test of that contrast whose size and coverage hold on real noise, for as
many components as possible.

**What the criteria are.**

- **Primary, inferential:** size on the real-data null (V2); coverage of the
  conditional truth and SD(z) in simulation (V1) and in real noise with
  planted signal (V3); the fraction of components that are estimable. Each
  must hold in every stratum.
- **Power:** measured only at planted effects with known truth (V1, V3).
- **Comparison only:** agreement with kappa/rho and AUC against the motor
  labels are reported next to the results, but never used as a pass
  criterion or to choose between variants. The labels' raters may have seen
  kappa/rho, so a method that improves on kappa/rho cannot show it on them.

**Consequences for the design below.**

- **The choice of weights is reopened.** ω was adopted because it scored best
  against the motor labels (see "Which part of the contrast matters"), which
  this strategy no longer counts as a reason. It stays the working candidate
  for an inferential reason: its noise effective rank (V2: median 90, against
  16 for the current weights) removes the low-rank conservatism of the current
  weights. The alternatives (the current weights, the scale-free ω_c, uniform
  weights) are compared on the primary criteria: calibration, effective rank,
  data requirement, and power at planted effects.
- **ω's kappa/rho form is not a justification.** A calibrated D_ω tests a
  principled version of "kappa = rho", which is a legitimate target, but
  whether it is the right weighting is decided by the criteria above.
- **V0 and V4 become descriptive** (see the revised table).

**Current blockers, in order.**

1. **The bias correction fails on real noise.** The bootstrap overestimates
   the noise-only bias (exact shift-null check), so V2 fails. Next: rerun the
   check with per-voxel AR on Bubbles ses-03 (the 2026-11-24 attempt was
   interrupted before it produced results), and test the null construction in
   the simulator at DIVA-like C/T with T2\*-like noise.
2. **The data requirement.** d_min = 60 leaves 58% of the real-data
   components untestable. Lowering it is a calibration goal in its own right,
   for example with a split that does not halve the data behind the
   contrast.
3. **Power at known truth.** V3 with planted components of known T2\* and S0
   fractions (0 to 1), at real noise, with kappa versus rho reported on the
   same planted components for comparison.

### The kappa/rho-form contrast

For one voxel with E usable echoes, echo betas b, and one-regressor S0 and
T2\* models, let F_k = (E − 1) SSR_k / SSE_k with SSE_k = ‖b‖² − SSR_k. Then,
for *uncapped* F computed from the *same* b,

    F_T2 − F_S0 = (E − 1) ‖b‖² (SSR_T2 − SSR_S0) / (SSE_T2 · SSE_S0).

Averaging with weights w,

    Σ w (F_T2 − F_S0) / Σw = 1/Σw · Σ_v ω_v (SSR_T2,v − SSR_S0,v),
    ω_v = (E_v − 1) w_v ‖b_v‖² / (SSE_T2,v · SSE_S0,v).

This is a contrast of the kappa/rho *form*, not tedana's kappa and rho
exactly:

- tedana caps each F at 500. Flooring the SSEs instead (as `normq1.py` does)
  is a different functional, not an algebraic equivalent; the identity is
  exact only where no cap or floor is active.
- tedana's bases are the mean signal and TE × mean signal, and E_v is the
  voxel's adaptive-mask echo count (`calculate_f_maps`). The design uses
  T2\*-map bases, and the harness uses all echoes.

In the full-run point estimates (tedana weights, T2\*-map bases, SSE floor),
the weighted form has Spearman 1.000 with kappa − rho computed the same way,
but differs from it by up to 2.4 in absolute value where the floor is active.
How often the floor is active is measured in V0.

### What a cross-fitted test tests

With ω from one half of the run and the SSRs from the other, the coefficient
and the contrast come from *different* betas. So D_ω = Σ ω (SSR_S0 − SSR_T2)
= 0 is not "kappa = rho" for either half, or for the full run. It is a
frozen-weight surrogate whose weights have the kappa/rho form. Its target is
the conditional truth (the contrast on the true betas with the frozen
weights), and what justifies it is that the test of that target is
calibrated (V1–V3). Its sign agreement with the full-run kappa/rho-form
contrast (V0) is reported for comparison, not required.

Given frozen ω, D_ω is a quadratic form with fixed weights, the class that
`sim.bootstrap_tests` handles. Two assumptions carry over from the current Q1:

- **Gaussian fourth moments.** The corrected SE uses Var q(η) = 2 tr((AΣ)²)
  for the noise-only quadratic form, which holds for Gaussian noise. (The
  comment in `sim.bootstrap_tests` says "sign-symmetric", but the
  derivation needs Gaussian fourth moments.) This has been checked
  empirically for the current Q1, not proved, and must be rechecked for the
  new weights.
- **Independent halves.** The two halves are treated as independent. Under
  AR noise they are correlated across the split for a few volumes. The
  current cross-fitted Q1 has the same structure and passed AR 0.4 and 0.7,
  the real-data null, and the semi-synthetic test. To reduce the dependence
  at little cost, leave a gap of g = 5 volumes at the split out of both
  halves. The gap does not remove it: at AR(1) ρ = 0.7 the samples on either
  side of the gap still correlate at ρ⁶ ≈ 0.12. Only the few volumes nearest
  the split are affected, and each half's weights depend on the whole half,
  so the residual dependence should be small; V1 checks this empirically
  (AR 0.7), and V2 on real data.

### Proposed test

The weights and bases below were chosen *after* comparing variants on the
motor labels (previous section), so they are not prespecified in any useful
sense. Under the revised strategy (above), that comparison is no longer a
reason for the choice; ω is the working candidate, to be compared with the
alternatives on the inferential criteria.

- **Weights.** ω_v as above, with w_v = (`calculate_weights` of the optimally
  combined data)², T2\*-map bases, E_v = all echoes for now, and SSE_k floored
  at ‖b‖² (E − 1) / (500 + E − 1). Each half's ω is computed from that half
  alone and applied to the other half, with the gap above.
- **Test.** The bias-corrected D_ω with the corrected SE and a two-sided z, as
  for the current Q1.
- **Minimum data.** Not estimable when either half has fewer than d_min
  residual dof (half length − components); d_min is set in V1 (see the V0
  decision below).
- **Effect size, for ranking.** δ = N_c / M_c, with N = Σω(SSR_T2 − SSR_S0) =
  −D_ω and M = Σω(SSR_T2 + SSR_S0), each bias-corrected (subscript c) and
  averaged over the two halves. The raw ratio lies in [−1, 1]; after bias
  correction δ need not, and M_c can be ≤ 0.
  - **Gate.** δ is reported only when M_c / SE(M_c) ≥ 3, the threshold
    `frac_t2` already uses; otherwise it is missing. Missing values are
    counted, and ranked last, in V4.
  - **Covariance.** The corrected covariance of (N, M) is Cov(draws) −
    2 Cov(noise-only draws), under the same Gaussian fourth-moment assumption
    (Cov(q_i, q_j) = 2 tr(A_i Σ A_j Σ)). It need not be positive
    semidefinite, so each variance gets the scalar floor (Var_c ≥ Var q(η)),
    and the correlation is clipped to [−1, 1].
  - **Interval.** Fieller's interval for the ratio, from the corrected
    covariance. A delta-method interval is not used, because it is
    unreliable when M_c is only a few SEs from zero. Coverage is required
    *conditional on the gate*.
- **Secondary.** ω_v = w_v / ‖b_v‖² (scale-free), reported alongside, not
  used for decisions.

### Validation, with pass criteria

Each pass criterion must hold separately in every stratum: 3, 4 and 5 echoes,
and full scans versus short scans (about 100 volumes per half). A pooled pass
does not count.

Revised 2026-11-28 (see "Revised strategy"): V0 and V4 are descriptive and
have no pass criterion. Adoption requires V1–V3 to pass in every stratum, with
the fraction of estimable components reported. The original V0 and V4
criteria are kept in parentheses, as a record of what was run against them.

| Step | What | Pass |
|---|---|---|
| V0 | Cross-fitted point estimates on the 693 motor components | *Descriptive since 2026-11-28.* Reports sign agreement of the cross-fitted D_ω with the full-run kappa/rho-form contrast, AUC against the labels, floor and cap frequency, and the largest single voxel's share of Σω. (Originally: sign agreement ≥ 95% in the top half of full-run \|kappa − rho\| and AUC ≥ 0.88.) |
| V1 | Simulator: null, boundary, AR 0.4 and 0.7, short scan, 3/4/5 echoes, zero signal, and a designed Q1 power condition at controlled effect sizes; a dof sweep (residual dof per half 10, 20, 40, 60, 100, crossed with AR 0.4 and 0.7) | Coverage of the conditional truth ≥ 0.93 for D_ω, and for δ conditional on the gate; SD(z) 0.9–1.1; power reported per effect size, ≥ 0.8 at the largest. d_min = the smallest swept dof at which coverage and SD(z) pass at both AR levels; fixed for V2–V4, which report the fraction not estimable |
| V2 | Real-data null, 15 runs, 3 shifts | Rejection ≤ 0.05 at α = 0.05 (run-cluster CI). The noise effective rank 2 E[q]² / Var q, from the bootstrap, is reported next to the current Q1's |
| V3 | Semi-synthetic, levels 1.0 and 0.3, with planted Q1 nulls and planted components of known T2\* and S0 fractions (0 to 1) | **Coverage** of the conditional truth ≥ 0.93 (run-cluster CI) for D_ω, and for δ given the gate. Rejection at the planted null is reported as approximate size, not used as a criterion. Power is reported per planted fraction and level; kappa versus rho on the same planted components is reported alongside, for comparison |
| V4 | Labeled data | *Descriptive since 2026-11-28.* The AUC of δ against the motor labels, next to stored log(kappa/rho), reported as selection-biased and possibly kappa/rho-biased. (Originally: adoption required a second labeled dataset on which δ's AUC is not worse than log(kappa/rho)'s.) |

Diagnostics reported at every step: floor and cap frequency, the largest
voxel's share of Σω, and the fraction of components passing the gate.

**Runtime.** V0 about 15 minutes; V1 2–3 hours; V2 about 3 hours; V3 about 4
hours; V4 about 1 hour per dataset.

### Risks

- **Heavy-tailed weights.** ω grows as 1/(SSE_T2 · SSE_S0). In a half whose
  betas are noise-dominated both SSEs are noisy, so a few voxels can dominate.
  The Kish effective-voxel counts from the full-run point estimates (median
  19 for the current Q1, 132 for ω, 2,300 for the scale-free weighting)
  describe how concentrated each contrast is, not the test's noise effective
  rank, which V2 measures. If V1–V3 fail because of weight dominance, the
  fallback is the scale-free weighting, not further tuning.
- **Cross-fitting** halves the data behind ω, which could cost ranking
  accuracy and sign agreement (V0).
- **Weak components.** δ is gated, so some components will have no effect
  size; that fraction is reported with every step.
- **Labels.** The only labeled dataset was used to choose the design, and its
  raters may have seen kappa/rho. Under the revised strategy the labels are
  only a comparison, so this no longer blocks adoption, but it means they say
  little about whether Q1 improves on kappa/rho.
- **Adaptive echo mask.** Not handled in the harness. It is required before
  integration into `dependence.py`, and its absence matters most in dropout
  regions.

### V0 result (2026-11-23): fails as specified; passes only with enough data per half

Scratchpad `v0.py`, `v0_summary.py`, `v0b_summary.py`; the 693 motor
components (authors' mixing, 16 runs, 200 volumes, 14–91 components). Halves
of 97–98 volumes with a 5-volume gap; ω from each half applied to the other;
point estimates, first without and then with `sim.analytic_bias` (same-time
noise-bias correction, which ignores autocorrelation; the real test would use
the bootstrap's). Reference sign: the full-run kappa/rho-form contrast with
the same weights and bases.

**As specified (no bias correction): fail.** Sign agreement in the top half by
|kappa − rho| is 0.66 (criterion ≥ 0.95). The AUC criterion passes (0.917
[0.87, 0.95] ≥ 0.88). Diagnostics are clean: the SSE floor is active in
0.07% of voxels (median; at most 0.5%), the largest voxel carries > 50% of
the ω-weighted total in 0.3% of cases, and M ≤ 0 never occurs.

The disagreement is systematic: cross-fitted contrasts lean S0-like (32% of
components T2\*-like, against 72% full-run), and most in runs with many
components. With bias correction, stratified by residual degrees of freedom
per half (half length minus components):

| Residual dof per half | Runs | Components | Top-half sign agreement, uncorrected → corrected | T2\*-like: full / corrected cf | Corrected cf δ AUC (stored log(kappa/rho)) |
|---|---|---|---|---|---|
| > 60 | 7 | 181 | 0.90 → **0.99** | 0.78 / 0.70 | **0.948** (0.948) |
| 21–60 | 7 | 331 | 0.64 → 0.84 | 0.73 / 0.57 | 0.883 (0.901) |
| ≤ 20 | 2 | 181 | 0.46 → 0.43 | 0.64 / 0.25 | **0.386** (0.786) |
| all | 16 | 693 | 0.66 → 0.76 | 0.72 / 0.52 | 0.847 [0.76, 0.92] (0.906) |

With bias correction, M_c ≤ 0 for 22% of components, mostly in the low-dof
runs; the gate would leave those without a δ.

**Reading.**

- Two separate causes. Uncorrected noise bias explains most of the failure
  where the halves have enough data: with correction, the runs with > 60
  residual dof per half pass the sign criterion (0.99) and match stored
  kappa/rho's AUC exactly. Saturated halves explain the rest: the two runs
  with 90 and 91 components (7–8 residual dof per half) fail whatever the
  correction, with an AUC *below* chance.
- Cross-fitting needs data. In this dataset it works at > 60 residual dof
  per half, partly at 21–60, and not at ≤ 20. The current Q1 uses the same
  halves, so its estimates in those runs are affected the same way.
- The same-time analytic correction ignores autocorrelation; the bootstrap's
  correction may do better in the middle stratum. That is untested.
- Runs where T/2 − C is small needed a rule before V1 (options and decision
  below).

**Options for low-dof runs.**

1. **Require enough data.** Report the test only when each half has at least
   a minimum number of residual dof (e.g., 40, to be set in V1), and mark it
   not estimable otherwise. Simple and honest; loses the runs with the most
   components.
2. **Full-run weights when halves are saturated.** Use ω from the full run
   ("data" mode). This brings back the correlation between weights and noise
   that cross-fitting was introduced to remove (it biased Q1 for weak
   components), so V1 would have to measure that bias at low dof.
3. **Less noisy weights.** Spatially smooth, or shrink, the half-run ω before
   applying them, so that saturated halves contribute less noise. More
   complex, and adds a tuning choice that would need its own validation.

**Decision (2026-11-23): option 1.** The test requires a minimum residual dof
per half, d_min, and is reported as not estimable below it, for every
component in the run (dof depends on the run, not the component). Scratchpad
`v0_dof.py` gives the V0 results by threshold, with bias correction:

| d_min | Runs kept | Components | Top-half sign agreement | Cross-fitted δ AUC (stored log(kappa/rho), same runs) |
|---|---|---|---|---|
| 0 | 16 | 693 | 0.76 | 0.847 (0.906) |
| 10–30 | 14 | 512 | 0.90 | 0.905 (0.921) |
| 40 | 13 | 446 | 0.94 | 0.925 (0.929) |
| 50 | 12 | 397 | **0.96** | 0.925 (0.935) |
| 60 | 7 | 181 | 0.99 | 0.948 (0.948) |

Per run, top-half agreement is 0.39–0.47 at 6–7 dof, 0.65 at 31, 0.75–1.00 at
48–57, and 0.94–1.00 above 60: it improves steadily, with no sharp break. These are
in-sample numbers on the selection labels, so they show the shape, not the
threshold: d_min is set in V1 (below), and V0's 50 is only the starting value.
At 200 volumes and a 5-volume gap, d_min = 50 means at most about 47
components; tedana's decompositions often have more, so the not-estimable
fraction is reported at every step and counted in V4.

The design above now includes this rule (*Proposed test*, "Minimum data") and
the V1 dof sweep that sets d_min (validation table).

### V1 result (2026-11-23): fails as specified; the SE is too small with many components

`calibration/run_v1.py` (sieve_pc bootstrap, 199 draws, ω_kr weights,
cross-fitting with a 5-volume gap); about 600 components per condition; output
in the scratchpad (`v1_out/`). Coverage intervals come from resampling
simulated datasets. "Reject" is the two-sided rejection rate of D_ω = 0 at
α = 0.05.

The "Q1 null" conditions are null only for the current Q1's weights (true-beta
echo means squared). With ω weights the conditional truth is small but not
zero (median δ_true 0.000–0.008), so their rejection rates (0.47–0.62) are not
a size and the criteria are coverage and SD(z) only, as planned.

**Conditions with 10 components** (dof per half 87; 37 at T = 100):

| Condition | SD(z) | D coverage [CI] | δ coverage given gate | Gated | Reject | Pass |
|---|---|---|---|---|---|---|
| Q1 null, AR 0.4 | 1.065 | 0.935 [0.917, 0.952] | 0.932 | 1.00 | 0.62 | yes |
| Q1 null, AR 0.7 | 1.040 | 0.935 [0.915, 0.955] | 0.937 | 1.00 | 0.62 | yes |
| Q1 null, 3 echoes | 1.082 | 0.925 [0.907, 0.945] | 0.927 | 1.00 | 0.47 | no |
| Q1 null, 4 echoes (DIVA TEs) | 1.089 | 0.935 [0.915, 0.955] | 0.937 | 1.00 | 0.52 | yes |
| Q1 null, T = 100 | 1.107 | 0.935 [0.913, 0.955] | 0.932 | 0.99 | 0.50 | no |
| Mixed profiles | 1.086 | 0.922 [0.902, 0.942] | 0.937 | 1.00 | 0.87 | no |
| Zero signal | 0.786 | 0.997 [0.992, 1.000] | — | 0.00 | 0.003 | no (conservative) |
| Power, ratio 1.25 (median δ_true 0.031) | 1.033 | 0.947 | 0.942 | 1.00 | 0.70 | yes |
| Power, ratio 1.5 (0.056) | 1.056 | 0.942 | 0.938 | 1.00 | 0.84 | yes |
| Power, ratio 2 (0.088) | 1.042 | 0.932 | 0.938 | 1.00 | 0.94 | yes |
| Power, ratio 3 (0.126) | 1.084 | 0.922 | 0.923 | 1.00 | 0.99 | no |
| Power, ratio 2, 3 echoes | 1.068 | 0.935 | 0.928 | 1.00 | 0.88 | no (δ) |
| Power, ratio 2, T = 100 | 1.149 | 0.923 | 0.933 | 0.99 | 0.88 | no |

Here the failures are narrow: every coverage CI includes 0.93, and SD(z) is
1.03–1.15. Excluding the 1% largest |z| brings SD(z) to 1.00–1.09 (kurtosis
2.8–4.1), so the excess is partly a few tail cases. The SE is about 5% too
small, and more so at T = 100. Zero signal is conservative (SD(z) 0.79), as
for the current Q1: the SE floor at Var q(η) is the binding term there.

**dof sweep** (250 volumes; dof per half 122 − C):

| dof per half (C) | AR 0.4: SD(z), D coverage | AR 0.7: SD(z), D coverage | Gated (AR 0.4 / 0.7) |
|---|---|---|---|
| 10 (112) | 1.20, 0.909 | 1.41, 0.853 | 0.57 / 0.83 |
| 20 (102) | 1.29, 0.897 | 1.33, 0.881 | 0.91 / 0.89 |
| 40 (82) | 1.21, 0.905 | 1.33, 0.875 | 1.00 / 1.00 |
| 60 (62) | 1.16, 0.905 | 1.23, 0.890 | 1.00 / 1.00 |
| 100 (22) | 1.10, 0.925 | 0.99, 0.959 | 1.00 / 1.00 |

By the rule set in the V0 decision, d_min is the smallest swept dof that
passes at both AR levels. None does (dof 100 fails at AR 0.4 on coverage,
0.925), so **V1 fails** and d_min is not set.

**Reading.**

- The miscalibration follows the number of components more than the dof. At
  37 dof with 10 components (T = 100), SD(z) is 1.11 and coverage 0.935; at 40
  dof with 82 components, SD(z) is 1.21–1.33 and coverage 0.875–0.905. A
  minimum-dof rule alone would not fix it.
- At low dof the raw SE does better than the corrected SE (SD(z) 0.94 against
  1.20 at dof 10, AR 0.4): the noise-by-noise correction removes too much
  there. Above 40 dof the two SEs are within 5% of each other and both too
  small, so the correction is not the main cause.
- Not yet separated: whether the shortfall comes from the ω weights or from
  the bootstrap itself (the sieve AR fit and its projection correction when C
  is a large fraction of the half length). The current Q1 uses the same
  bootstrap, and the real runs have up to 91 components, so this matters for
  it too.
- Power is ≥ 0.8 from ratio 1.5 (median δ_true 0.056) and 0.99 at ratio 3; the
  power criterion passes.

**Next diagnostic (not run).** Repeat the dof sweep (AR 0.4) with (a) the
current Q1's weights and (b) oracle weights given from the true betas, and add
a C sweep at fixed dof (C = 10, 30, 60 at 60 dof, by varying T). If (a) and
(b) fail the same way, the cause is the bootstrap at large C / T, not ω.

### V1 diagnostic (2026-11-23): the shortfall is in the bootstrap, not ω

`run_v1.py --diagnostic` (AR 0.4, about 600 components per condition) and two
scratchpad checks, `beta_var_check.py` and `d_var_check.py`. The two checks
are throwaway scripts that are not in the repository, so their numbers below
are recorded results, not reproducible from this checkout.

**Weights do not explain it.** Component sweep at 60 residual dof per half,
SD(z) / D coverage:

| Components | ω | Current Q1 weights (per half) | Oracle weights (true betas, fixed) |
|---|---|---|---|
| 10 | 1.04 / 0.94 | 1.04 / 0.95 | 1.05 / 0.93 |
| 30 | 1.11 / 0.93 | 1.02 / 0.95 | 1.06 / 0.94 |
| 60 | 1.17 / 0.90 | 1.10 / 0.92 | 1.09 / 0.93 |
| 100 | 1.14 / 0.93 | 1.17 / 0.92 | 1.14 / 0.91 |

The dof sweep with the current and oracle weights fails like ω's: SD(z)
1.30–1.35 at 10 dof, 1.16–1.19 at 40, and 1.03–1.06 at 100. Fixed oracle
weights fail too, so the bootstrap is the cause, and the current Q1 shares it.
ω may add about 0.05 at 30–60 components, which is close to the
condition-to-condition noise in SD(z).

**Not the per-beta variance.** For fixed mixing matrices with 10–100
components (60 dof), the bootstrap variance of each voxel-echo-component noise
beta is 0.93–1.01 of its Monte Carlo variance, at AR 0.4 and 0.7.

**Not the corrections.** One dataset per setting, oracle weights, one segment,
100 noise realizations, AR 0.4:

| | 10 components, T = 70 | 100 components, T = 160 |
|---|---|---|
| SD(z) | 1.16 | 1.12 |
| MC SD of bias-corrected D / mean SE | 1.11 | 1.07 |
| SD of the bias estimate / SE | 0.07 | 0.07 |
| Raw SE / corrected SE | 1.00 | 1.00 |
| Mean error of bias-corrected D, in SEs | +0.00 | −0.03 |

The bias correction is accurate and its own noise is negligible, and the
noise-by-noise SE correction barely matters here. The bootstrap variance of D
itself is too small, although every beta's variance is right. So the
covariance *across* voxels and echoes is too small in the draws.

**Candidate cause: per-voxel AR fits.** Each voxel-echo series gets its own
fitted AR filter, and the estimation errors differ between neighboring voxels,
so the recolored draws are less correlated across voxels than the spatially
smooth real noise. Pooling the AR coefficients within each echo
(`ar_pool=True`), on the same datasets, noise and signs:

| | 10 components, T = 70 | 100 components, T = 160 |
|---|---|---|
| SD(z), per-voxel → pooled AR | 1.16 → 1.13 | 1.12 → **1.05** |
| MC SD / mean SE, per-voxel → pooled | 1.11 → 1.08 | 1.07 → **1.01** |

Pooling removes most of the shortfall at T = 160 and some of it at T = 70.
What remains at short T is not explained (AR estimation bias in short series
is one candidate). Each column is one simulated dataset, so these are
indications, not estimates with intervals.

This does not isolate the cause. Pooling changes the AR filters and, through
them, the innovations and their rescaling, so it cannot separate coefficient
heterogeneity between neighboring voxels from an AR-order misfit or from the
leverage-adjustment and innovation-rescaling steps. Pooling also still fits a
separate filter for each echo, so it does not show that cross-echo
covariance is restored. Varying those steps one at a time would isolate it.

**Implications.**

- Fixing the bootstrap, not adding a dof rule, is the next step. It applies
  to the current Q1 as much as to ω.
- Pooling within echo assumes one AR model per echo. Real data have
  tissue-dependent autocorrelation, so a pooled fit could misfit gray matter
  against CSF. A middle option is spatially smoothed AR coefficients. Either
  choice has to pass the real-data null (V2), which is where the heterogeneity
  shows.
- The minimum-dof rule stays in the design, but d_min is now set after the
  bootstrap is fixed.

### V1 with pooled AR (2026-11-24): passes at 60 dof per half

`run_v1.py --ar-pool`: the same conditions, seed and settings as the
per-voxel V1 run, so the same datasets, with the bootstrap's AR coefficients
pooled within each echo. Run before the Codex fixes to the gate and the
covariance divisor, which do not change D or its SE.

Pooling improves SD(z) and D coverage in every condition, and lowers the
rejection rate slightly. The dof sweep, SD(z) / D coverage, per-voxel →
pooled:

| dof per half | AR 0.4 | AR 0.7 |
|---|---|---|
| 10 | 1.20 / 0.91 → 0.99 / 0.94 | 1.41 / 0.85 → 1.13 / 0.91 |
| 20 | 1.29 / 0.90 → 1.18 / 0.91 | 1.33 / 0.88 → 1.16 / 0.92 |
| 40 | 1.21 / 0.91 → **1.05 / 0.93** | 1.33 / 0.88 → 1.15 / 0.92 |
| 60 | 1.16 / 0.91 → **1.07 / 0.94** | 1.23 / 0.89 → **1.09 / 0.94** |
| 100 | 1.10 / 0.93 → **1.08 / 0.93** | 0.99 / 0.96 → **0.96 / 0.97** |

Bold cells pass. The smallest swept dof that passes at both AR levels is 60,
so **d_min = 60** with pooled AR. That is also where V0's top-half sign
agreement reached 0.99. The 10-dof AR 0.4 cell (0.99) is out of line with 20
dof (1.18); with 112 components and 6 datasets it is likely noise.

With 10 components, pooling moves T = 100, mixed profiles, ratio 2.0 at 3
echoes, and ratio 2.0 at T = 100 to pass. Three conditions still fail:

- 3 echoes: SD(z) 1.07, D coverage 0.928 (interval 0.910–0.947);
- ratio 3.0: SD(z) 1.07, D coverage 0.927 (0.907–0.947);
- zero signal: SD(z) 0.78, coverage 0.997, conservative as before.

The first two miss the 0.93 threshold narrowly and their intervals include
it, so they are not clear failures. Power with pooled AR is 0.69, 0.84, 0.94
and 0.99 at ratios 1.25, 1.5, 2.0 and 3.0, essentially unchanged.

Caveats:

- The simulator's AR is homogeneous within echo, which is the case pooling
  assumes. This result says nothing about tissue-dependent AR; V2 on real data
  is the test.
- At 60–100 dof, SD(z) is still 1.07–1.09 at AR 0.4, so the remaining
  shortfall is about 7–9% in SE. The cause is still open (see the
  diagnostic's caveats).
- d_min = 60 is strict: at 200 volumes and a 5-volume gap it allows at most
  37 components.

### V2 result (2026-11-24): fails; ω's SE is right but D is biased negative

`calibration/run_v2.py`: the 15 runs of the full real-data null, 3 circular
shifts each, stride 2, 199 draws, cross-fitting with a 5-volume gap, AR pooled
within echo. Each null dataset is tested with ω and with the current Q1's
weights. d_min = 60 from V1. 2,589 component tests per weighting.

| | ω | current Q1 |
|---|---|---|
| Not estimable (dof < 60) | 0.58 (7 of 15 runs estimable) | same |
| Rejection, estimable [run-cluster CI] | 0.057 [0.030, 0.096] | 0.006 [0.003, 0.011] |
| — 4 echoes (DIVA, 5 runs) | **0.067 [0.040, 0.110]** | 0.008 |
| — 5 echoes (2 runs) | 0.017 | 0.000 |
| — full scans (6 runs) | **0.060 [0.033, 0.102]** | 0.007 |
| — short scans (1 run) | 0.020 | 0.000 |
| SD(z), estimable | 0.99 | 0.71 |
| mean(z), estimable | **−0.33** | −0.12 |
| Median noise effective rank, full SSR / M | 90 / 72 | 16 / 13 |
| Gated | 0 | 0 |

ω fails V2: rejection exceeds 0.05 in the 4-echo and full-scan strata, and
in the pooled estimate. The other required strata could not have passed
either: the short-scan stratum has one estimable run, so no run-cluster
interval, and there are no 3-echo runs. (`run_v2.py` first marked one-run
strata as passing; it now reports them as not assessable and prints an
overall verdict.) Including the runs below d_min, it is 0.050 overall.

**ω fixes the low-rank conservatism.** Its noise effective rank is 38–171
per run, against 4–28 for the current Q1, so its z is close to Gaussian:
SD(z) 0.81–1.13 per run, against 0.52–0.83. This is the low-effective-rank
problem diagnosed above (2026-11-22), and spreading the weight over more
voxels removes it.

**What fails is the mean.** Mean z is negative in 14 of 15 runs (−0.06 to
−0.90). False rejections are mostly at z < −1.96 (0.037 against 0.013 at
z > 1.96), that is, D < 0, the T2\*-like direction: pure noise called BOLD.
The worst run is DIVA Bubbles ses-03 EIRT (mean z −0.90, rejection 0.16, all
negative). With SD(z) ≈ 1, a mean of −0.35 alone gives a rejection rate of
about 0.065, so the SE is not the problem.

- The offset is a run-level effect, not a per-component one: a component's
  z correlates across shifts by only −0.18 to 0.25 (median 0.05).
- It grows with dof: corr(run mean z, dof) = −0.51. A fixed relative bias
  in D would do that, since the SE shrinks as dof grow while the bias does
  not.
- The current Q1 has the same sign of offset (−0.12, and about −0.12 in the
  earlier per-voxel-AR null), but its SD(z) of 0.71 hides it. ω's calibrated
  spread exposes it.

So the bias correction, or the independence of the two halves, does not hold
on real noise. Candidates:

1. **The bootstrap's bias estimate** (the mean of the noise-only quadratic
   form, tr(AΣ)) is wrong for real noise: the AR(2) sieve with pooled
   coefficients may misstate how noise variance splits across echoes, or miss
   slow drifts. On a shift null, the mean of D over all circular shifts gives
   the exact null mean (via FFT, as in the 2026-11-22 diagnosis), so the
   bootstrap's bias estimate can be checked directly.
2. **Dependence between halves.** Slow drifts outlast a 5-volume gap, so each
   half's ω may correlate with the other half's noise (the Codex finding on
   the V1 commit). Larger gaps, or a split into interleaved blocks, would test
   this.
3. **Pooled AR.** V2 was run only with pooled AR; per-voxel AR on the worst
   runs would show whether pooling causes the offset.

V3 and V4 are blocked until the offset is explained.

### Exact shift-null check (2026-11-24): the bootstrap overestimates the bias

`calibration/shift_exact.py`, on three DIVA runs: the two worst in V2
(Bubbles ses-03 EIRT, Bubbles ses-01 arithmetic) and one that behaved
(Buttercup ses-04 SORPF). On the shift null every true D is zero, so the mean
of the uncorrected D over all `n_t` circular shifts is its exact bias. (This
run included shift 0, which V2 does not sample; it is 1 of about 300 shifts.
`shift_exact.py` now excludes it.) The bootstrap's bias estimate (mean of
draws − observed, pooled AR, 199 draws) is averaged over 5 equally spaced
shifts. Two weightings, both applied across the 5-volume-gap halves: ω from
each half of the null (as in V2), and fixed ω from the run's original data.
The fixed weights do not depend on the shift or on either half, but they are
not independent of the noise, since the original data contain the same
residuals unshifted. Units are each component's mean bootstrap SE; values are
means over components, with the median difference in parentheses.

| Run (V2 mean z) | Weights | Exact bias | Bootstrap bias | Exact − bootstrap | Share with exact − bootstrap < 0 |
|---|---|---|---|---|---|
| Bubbles ses-03 (−0.90) | cross-fitted | −0.50 | +0.48 | −0.98 (−1.06) | 0.96 |
| | fixed | +0.16 | +1.08 | −0.91 (−0.74) | 0.96 |
| Bubbles arithmetic (−0.55) | cross-fitted | −0.28 | +0.33 | −0.62 (−0.54) | 0.85 |
| | fixed | +0.94 | +1.40 | −0.45 (−0.36) | 0.81 |
| Buttercup SORPF (−0.06) | cross-fitted | +0.36 | +0.48 | −0.12 (−0.08) | 0.67 |
| | fixed | +1.78 | +1.86 | −0.08 (−0.08) | 0.76 |

The SD of the bootstrap bias estimate across the 5 shifts, divided by √5, is
0.14–0.16 SE (cross-fitted) and 0.08–0.09 SE (fixed). The shifts are equally
spaced, not random, and reuse the same residuals in a different order, so this
is a spread, not a valid Monte Carlo standard error; it is still far below
the gaps being explained (about 0.5–1 SE). The exact SD of D over shifts is
0.87–1.04 SE.

**Reading.**

- **The offset is the bias correction.** Exact − bootstrap with cross-fitted
  weights is close to V2's mean z run by run (median −1.06 against −0.90,
  −0.54 against −0.55, −0.08 against −0.06). The two are not the same
  quantity: this is a ratio of means over all shifts, and V2's is a mean of
  ratios over 3 random shifts. The SE is close to right (exact SD / SE
  0.87–1.04), as V2's SD(z) ≈ 1 showed, with the same caveat.
- **It is not dependence between halves.** Fixed weights, which are the same
  for both halves and every shift, show the same overestimate (−0.91 and
  −0.45 SE in the two bad runs). So the cause is either the bootstrap's
  noise model or how the null is built; this check cannot separate the two.
- **The two weightings differ in the sign of the exact bias.** With fixed
  weights it is positive; with cross-fitted ω it is negative in the two bad
  runs (−0.50, −0.28). That is consistent with ω, estimated on one half of
  pure noise, picking voxels whose noise is T2\*-like in the other half too,
  for example persistently T2\*-like physiological noise, which cross-fitting
  does not remove. But the two weightings also differ in other ways (full-run
  weights from signal plus noise against half-run weights from noise alone),
  so the comparison does not establish it.
- Buttercup SORPF, the run that behaved in V2, agrees within about 0.1 SE
  for both weightings.

**What this does not settle.** Which part of the noise model or the null is
responsible. The two candidates tested next:

1. **Pooled AR.** Pooling gives every voxel in an echo the same temporal
   filter. Where the per-voxel autocorrelation differs between echoes, the
   recolored draws misstate each voxel's cross-echo covariance at nonzero
   lags. Rerunning the check with per-voxel AR on Bubbles ses-03 tests this
   directly.
2. **The null construction.** The shift null is made of residuals already
   projected on the full mixing matrix, and their power is reduced by about
   C/T (16% for Bubbles). The bootstrap rebuilds unprojected noise, so it may
   overstate the noise-only term. The ratio of bootstrap to exact bias is not
   uniform (1.04–6.8 with fixed weights), so this alone is not a uniform
   rescaling, but it could contribute. A simulator test of the shift-residual
   construction at DIVA-like C/T, with T2\*-like noise, would separate it.

If (2) is the cause, V2 understates ω's validity on raw data; if (1), the
pooled sieve needs per-voxel echo structure back.

Other candidates are not excluded:

- nonstationary or heteroskedastic innovations, which a stationary AR sieve
  with time-constant innovation variance cannot reproduce;
- the AR order (2), if real residuals need a longer filter, for example for
  slow drifts;
- innovations that are not symmetric in sign, or depend nonlinearly on the
  past, which wild signs misrepresent;
- the mismatch between circularly shifting full-run residuals (one process
  over the whole run, with a wraparound join) and refitting each half
  separately.

### Per-voxel AR in the exact check (2026-11-28): most of the gap is pooling

`shift_exact.py --no-ar-pool` on Bubbles ses-03 EIRT, the worst V2 run, with
the same settings as the pooled check (5 bootstrap shifts, 199 draws, stride
2); shift 0 now excluded. The bootstrap draws differ from the pooled run's,
because the pooled run processed another run first. Means over components, in
SE units:

| Weights | Exact bias | Bootstrap bias, pooled → per-voxel | Exact − bootstrap, pooled → per-voxel |
|---|---|---|---|
| cross-fitted | −0.48 | +0.48 → −0.17 | −0.98 → **−0.31** |
| fixed | +0.16 | +1.08 → +0.55 | −0.91 → **−0.38** |

The spread of the bootstrap bias across the 5 shifts (SD/√5) is 0.17 SE
(cross-fitted) and 0.10 SE (fixed). The exact SD / SE is 0.99 and 0.91.

**Reading.**

- **Pooling causes about two-thirds of the gap.** Per-voxel AR shrinks it
  from about −0.95 to about −0.35 SE for both weightings. With cross-fitted
  weights, per-voxel AR also gets the sign of the bias right (−0.17 against
  an exact −0.48), which pooled AR did not (+0.48).
- **About −0.3 to −0.4 SE remains.** That is still enough to inflate the
  rejection rate on this run (with SD(z) ≈ 1, a mean of −0.35 gives about
  0.065). The other candidates listed above are still open.
- **There is a trade-off between the two AR fits.** In the simulator, pooled
  AR fixed an SE that was too small (V1); here, per-voxel AR fixes most of a
  bias that pooled AR got wrong. These are different moments. D = Σ_v w_v
  b_v' A b_v is a sum of per-voxel quadratic forms, so its noise-only bias,
  Σ_v w_v tr(A Σ_v), depends only on each voxel's own covariance across echoes
  and time. That is what a per-voxel fit models, and what pooling distorts
  when voxels' autocorrelation differs. The SE also depends on the covariance
  *between* voxels, which per-voxel fits erode (V1 diagnostic).
- This is one run; the pooled and per-voxel draws differ; and the exact −
  bootstrap difference approximates, but is not, the mean z.

**Next.** A hybrid: take the bias correction from per-voxel AR and the SE
from pooled AR, then check it with `shift_exact.py` on the three DIVA runs and
rerun V1 (SE) and V2 (size). The remaining −0.3 SE needs one of the other
candidates; the cheapest to test is a longer AR order on the same run.

### Hybrid bootstrap in the exact check (2026-11-28): a smaller, uniform gap

`sim.bootstrap_tests(ar_pool="hybrid")` runs the bootstrap with both AR fits.
It shifts the pooled draws (and noise-only draws) so their means match the
per-voxel ones, so the bias correction comes from per-voxel AR and the SE,
d–m covariance, intervals and gate stay pooled. On a simulated dataset with
the same seed, the hybrid's `d_se`, `m_se` and `dm_cov` equal the pooled ones
exactly, and its mean bias correction is within 0.01 SE of the per-voxel one
(the simulator's AR is the same in every voxel).

`shift_exact.py --hybrid` on the three DIVA runs, same settings as the pooled
check. Mean exact − bootstrap difference over components, in SE units (in
parentheses, the fraction of components with a negative difference):

| Run (dof per half) | Weights | Pooled | Per-voxel | Hybrid |
|---|---|---|---|---|
| Bubbles ses-03 EIRT (99) | cross-fitted | −0.98 (0.96) | −0.31 (0.83) | **−0.30** (0.81) |
| | fixed | −0.91 (0.96) | −0.38 (0.94) | **−0.37** (0.94) |
| Bubbles ses-01 arithmetic (99) | cross-fitted | −0.62 (0.85) | | **−0.25** (0.85) |
| | fixed | −0.45 (0.81) | | **−0.29** (0.98) |
| Buttercup ses-04 SORPF (60) | cross-fitted | −0.12 (0.67) | | **−0.20** (0.95) |
| | fixed | −0.08 (0.76) | | **−0.14** (0.92) |

The exact SD / SE is 0.95–1.04 with cross-fitted weights and 0.87–0.90 with
fixed ones, unchanged from the pooled check, because the SE is the pooled one.
The MC error of each component's bootstrap bias is about 0.15 SE (cross-fitted)
and 0.08 SE (fixed); the means over components are much more precise.

**Reading.**

- **The hybrid reproduces the per-voxel bias correction** on Bubbles ses-03
  (−0.30 against −0.31), as designed, while keeping the pooled SE.
- **The gap is now small and nearly the same on every run**: −0.14 to −0.37
  SE, against −0.08 to −0.98 with pooled AR. The two runs with large pooled
  gaps shrink by 60–70%. On Buttercup, where pooled AR was already close, the
  hybrid is slightly worse (−0.20 against −0.12), and its gap is more
  consistently negative across components.
- **What remains is systematic, not noise**: the same sign on every run and
  both weightings, with 81–98% of components negative. Since the fixed
  weights show it too, it is not dependence between the halves. That leaves
  the AR noise model (order, or something AR does not capture) and the null
  construction (circular shifts), which this check cannot tell apart.
- **Expected effect on V2.** With SD(z) ≈ 1 and a mean of −0.25, the two-sided
  rejection is about 0.057; with −0.35, about 0.065. The hybrid may pass V2's
  point criterion on some strata but probably not every stratum's interval.
- Caveats as before: three runs, a ratio of means rather than a mean z.

**Next.** Rerun V2 with `--hybrid` for the false-positive rate, which costs
about twice the pooled V2 run. V1 needs no rerun for the SE: the hybrid's SE is
the pooled SE exactly. The bias correction does change in V1, but its AR is
the same in every voxel, so per-voxel and pooled fits agree there. Separately,
test a longer AR order on Bubbles ses-03, the cheapest probe of the remaining
−0.3 SE.

### V2 with the hybrid bootstrap (2026-11-28): passes where assessable, still not assessable overall

`run_v2.py --hybrid`, same 15 runs, seed and settings as the pooled V2 (3
shifts per run, 199 draws, stride 2, d_min = 60). ω weights, estimable
components only; intervals from resampling runs:

| Stratum | Estimable runs | Reject, pooled | Reject, hybrid | Mean z, pooled → hybrid | SD(z), pooled → hybrid |
|---|---|---|---|---|---|
| all | 7 | 0.057 [0.030, 0.096] | **0.042** [0.026, 0.059] | −0.34 → −0.25 | 0.99 → 0.93 |
| 4 echoes | 5 | 0.067 [0.040, 0.110] | **0.049** [0.035, 0.067] | −0.37 → −0.27 | 1.02 → 0.95 |
| 5 echoes | 2 | 0.017 [0.015, 0.020] | 0.017 [0.010, 0.022] | −0.19 → −0.18 | 0.83 → 0.86 |
| full scans | 6 | 0.060 [0.033, 0.102] | **0.045** [0.031, 0.063] | −0.35 → −0.26 | 1.00 → 0.94 |
| short scans | 1 | 0.020 | 0.010 | −0.21 → −0.17 | 0.81 → 0.85 |

Per run (mean z, rejection), pooled → hybrid: Bubbles ses-03 EIRT −0.90, 0.160
→ −0.60, 0.069; Bubbles ses-01 arithmetic −0.55, 0.076 → −0.25, 0.028; Blossom
PST −0.37, 0.050 → −0.26, 0.075; Buttercup ses-02 −0.27 → −0.21 (0.052 both);
Buttercup ses-04 −0.06 → −0.13 (0.031 both); PAFIN −0.18 → −0.19; motor sub-01
−0.21 → −0.17. The fraction not estimable is unchanged (58%), and no null
component passes the M gate (as it should not: the true M is zero).

Verdict (`run_v2.py`): **NOT ASSESSABLE** for both weightings. No assessable
stratum fails, but 3 echoes is missing (no 3-echo run in the set), and short
scans has only one estimable run.

**Reading.**

- **The hybrid fixes the rejection rate where V2 can measure it.** Every
  assessable stratum is now at or below 0.05, against 0.057–0.067 with pooled
  AR. The worst run (Bubbles ses-03) falls from 0.160 to 0.069, consistent
  with the exact check.
- **It passes partly by being conservative, not only by being unbiased.**
  Mean z is still negative on every run but one (−0.13 to −0.60; −0.25
  overall), as the exact check predicted. SD(z) also fell, to 0.93 (the SE
  is the pooled SE, so the bias-corrected D values themselves spread less;
  why is not yet clear). A
  two-sided test with a mean shift of −0.25 would reject about 0.057 with
  SD(z) = 1; it rejects 0.042 here because the spread is smaller. Rejection at
  0.05 hides a one-sided bias: one-sided tests, and the Fieller interval for
  δ, would be miscalibrated toward negative D.
- 4 echoes passes on its point estimate (0.049), but its interval reaches
  0.067, so it is not a clear pass.
- **V2 cannot pass as specified with this run set.** The 3-echo stratum needs
  3-echo runs, and short scans need more estimable data (92% of short-scan
  components are below d_min = 60). Both blockers are in the data
  requirement, not the bias correction.

**Next.** (1) Find the remaining −0.25 SE. The cheapest probe is a longer AR
order in the exact check on Bubbles ses-03. (2) Add 3-echo runs to the V2
set. (3) Lower the data requirement, the second blocker in the revised
strategy, so short scans become assessable.

### Longer AR order in the exact check (2026-11-28): makes the gap larger

`fit_ar_projected` now fits orders above 2 by fixed-point iteration
(`fit_ar_projected_iterative`). It moves the noise autocorrelation target by
the remaining mismatch and refits by Durbin–Levinson. Checks: at AR(2) it
agrees with the grid fit to within the grid's spacing (median difference
0.008); on simulated AR(3) noise refit on 40 components, the pooled fit
recovers (0.389, 0.149, 0.194) against a true (0.40, 0.15, 0.20), where plain
Yule–Walker gives (0.28, 0.14, 0.15).

A first AR(4) run was broken, not informative. A few per-voxel fits had a
root of modulus 1.0 (clipping the partial autocorrelations at 0.97 does not
bound the roots at order 4), and a few did not converge. These made the
sieve's AR recursion blow up: bias errors up to +17 SE, with MC error about
10 SE. Series with a root modulus ≥ 0.98, or a mismatch above 1e-3, now fall
back to their AR(2) grid fit: 0.15–0.7% of per-voxel series on this run,
and no pooled ones.

Hybrid exact check on Bubbles ses-03 EIRT, same settings. Mean exact −
bootstrap difference in SE units (fraction of components negative):

| Weights | Hybrid AR(2) | Hybrid AR(4) |
|---|---|---|
| cross-fitted | −0.30 (0.81) | **−0.49** (1.00) |
| fixed | −0.37 (0.94) | **−0.54** (0.98) |

The bootstrap bias moves from −0.20 to −0.02 SE (cross-fitted) and from +0.54
to +0.70 (fixed), away from the exact bias (−0.51 and +0.15).

**Reading.**

- **A longer AR order is not the fix.** It increases the gap by about 0.2 SE
  for both weightings. Real-data AR coefficients beyond lag 2 are small
  (medians −0.01 to −0.02), so the change comes mostly from noisier
  per-voxel fits (4 coefficients from about 150 points), not from
  autocorrelation that AR(2) missed. AR(2) stays the default.
- **That leaves the null construction as the leading candidate.** The V2 null
  noise is the full-model residual, rolled in time: noise that was already
  projected off the C components (rank T − C, not stationary AR noise),
  shifted, then refit on each half. The bootstrap models fresh stationary AR
  noise projected once. The two can differ in their noise-only mean, by an
  amount that grows with C / T, and this check cannot separate that from an
  error in the bootstrap. If it is the null construction, the remaining
  −0.25 SE in V2 is an artifact of the test bed, not a bias of the method on
  real data.

**Next.** The simulator test of the null construction (already on the list):
in simulated data with known AR noise, compare the bootstrap's bias on fresh
noise with its bias on the rolled full-model residuals of the same data. If
the rolled residuals reproduce a gap of about −0.3 SE that fresh noise does
not, the gap is the null's.

### Simulator test of the null construction (2026-11-28): the rolled null is not the cause

`null_construction.py`: 10 simulated datasets with the dimensions of Bubbles
ses-03 (4 DIVA echoes, 300 volumes, 48 components, 99 dof per half; V1's base
noise: AR(1) 0.4, spatial smoothing 1.5, echo SD growth 1.5, echo correlation
0.3), cross-fitted ω weights, hybrid bootstrap. Each dataset is tested on two
nulls, both with every true beta zero:

- **rolled**: its full-model residuals, circularly shifted, as in V2. Exact
  bias from all 299 nonzero shifts; bootstrap at 5 shifts.
- **fresh**: new noise from the same noise model and scale. Exact bias from
  299 independent realizations; bootstrap on 5 more.

Means over datasets, in SE units (SE of the mean over datasets in
parentheses):

| Null | Exact bias | Bootstrap bias | Exact − bootstrap | Exact SD / SE |
|---|---|---|---|---|
| rolled | −2.06 | −2.04 | **−0.02** (0.02) | 1.13 |
| fresh | −2.15 | −2.03 | **−0.12** (0.02) | 1.18 |

The rolled gap is within ±0.03 on 9 of 10 datasets; the fresh gap is
negative on 9 of 10.

**Reading.**

- **The null construction does not create the gap.** With a known noise
  model, rolled residuals reproduce the exact bias to within 0.02 SE. If
  anything, the rolled null is about 0.1 SE more lenient than fresh noise,
  because the exact bias on fresh noise is larger (−2.15 against −2.06), while
  the bootstrap's estimate is the same. So the −0.25 mean z in hybrid V2 is
  probably a real property of the test on real noise, not an artifact of the
  test bed, and the bias on genuinely new noise could be slightly larger.
- **The remaining real-data gap therefore comes from features of real noise
  that this simulator lacks.** The simulator's noise is Gaussian, stationary,
  and homogeneous AR(1) within echo. Candidates: tissue-dependent AR (partly
  handled by the hybrid's per-voxel bias), time-varying variance (motion
  spikes, drift), non-Gaussian innovations, and spatially varying echo
  covariance. The sieve keeps each innovation at its own time point, so it
  should keep time-varying variance, but its AR fit assumes stationarity.
- **The simulator shows two smaller problems of its own:** a −0.12 SE bias
  gap on fresh noise, and an SE that is 13–18% too small (exact SD / SE
  1.13–1.18). This is the remaining SE shortfall V1 already recorded
  (7–9% at 60–100 dof with 10 components), here larger at 48 components. On
  real data, exact SD / SE was 0.95–1.04 instead, which this simulator does
  not explain.

**Next.** Measure the candidate features in the real residuals of the V2 runs
(per-voxel AR spread by tissue, time-varying variance, kurtosis), add the ones
that are large to the simulator, and see which reproduces a gap of about −0.3
SE on rolled residuals. That tells which part of the bootstrap to change.

### Real-noise features (2026-11-29): the simulator's noise is unlike real residuals, but matching it does not reproduce the gap

**What was measured.** Each of the 15 V2 runs (stride 2) has full-model
residuals. Each run also gets one simulated dataset with the same echoes, TEs,
volumes and components (BASE noise). The same features are computed on both,
so the simulated value includes the projection's own effect. Medians over
runs:

| Feature | Real | Simulated (BASE) |
|---|---|---|
| Residual lag-1 autocorrelation | −0.09 | +0.13 |
| Residual ACF, sum of lags 3–10 | −0.12 | −0.03 |
| Echo correlation (median over voxels) | 0.06 (DIVA 0.22–0.30, motor 0.03–0.06) | 0.30 |
| Echo correlation, SD over voxels | 0.15 (DIVA 0.24) | 0.08 |
| Noise SD, last echo / first echo | 0.82 | 2.49 |
| Excess kurtosis of AR(2) innovations, median / 95th percentile | −0.03 / 0.66 | −0.07 / 0.53 |
| Squared-innovation ACF, lag 1 (volatility clustering) | −0.004 | −0.013 |
| SD of log variance in 25-volume windows | 0.27 | 0.25 |
| Variance share of the top 5 temporal PCs | 0.05 | 0.20 |

PAFIN sub-20463 is the exception: positive AR, innovation kurtosis 0.39
(95th percentile 1.8), and a global variance peak of 2.2 × the median. The
motor runs are the most negatively autocorrelated.

**Non-Gaussianity and changing variance are not the candidates.** Innovation
kurtosis, volatility clustering and windowed-variance spread are about the
same in real and simulated residuals. Real residuals are also less low-rank
than the simulator's.

**AR mis-specification is small.** The check allows for the projection:
- Fit AR(2), or AR(4), with `fit_ar_projected` (pooled and per voxel).
- Pass the fit through `residual_lag_operator` for lags up to 15.
- Compare the predicted residual ACF with the observed one.

| Lags 3–15, observed − predicted ACF (AR(2), per voxel) | Real | Simulated (BASE) |
|---|---|---|
| Summed over the 13 lags, median over runs | −0.09 | −0.04 |
| Bubbles ses-03 | −0.05 | 0.00 |

AR(4) does not reduce the misfit beyond lag 4. The misfit does not follow the
gap: Bubbles ses-03 has the largest gap (V2 mean z −0.60) and one of the
smallest misfits. Over the 7 runs with at least 20 estimable component-shifts,
no feature's real − simulated difference correlates clearly with the run's V2
mean z. The strongest correlation is lag-1 autocorrelation: Spearman 0.71,
P = 0.07, with 23 features tested.

**Matched simulator.** A sweep on Bubbles ses-03's dimensions found the
settings that reproduce its features: temporal AR 0.12, echo correlation 0.2,
echo SD growth −0.2. These give residual lag-1 autocorrelation −0.04 (real
−0.045), echo correlation 0.20 (real 0.22) and SD ratio 0.80 (real 0.82).
They do not reproduce how much echo correlation varies over voxels: 0.06,
against 0.24 in the real run. The simulator has no setting for that.
`null_construction.py` now takes `--temporal-ar`, `--echo-corr` and
`--echo-sd-growth`. Results on 10 datasets, in SE units:

| Null | Exact bias | Bootstrap estimate | Exact − bootstrap | Exact SD / SE |
|---|---|---|---|---|
| rolled | +0.33 | +0.36 | **−0.04** (0.015) | 0.91 |
| fresh | +0.36 | +0.38 | **−0.02** (0.017) | 0.95 |

**Reading.**

- **Matching the measured features does not reproduce the real gap.** It is
  about −0.04 SE in the matched simulator. On real data it is −0.14 to −0.37,
  with the hybrid AR(2) bootstrap.
- **The matched simulator removes the problems BASE showed.** BASE's −0.12
  SE fresh-noise gap and its 13–18% SE shortfall both go. Exact SD / SE is
  now 0.91–0.95, close to the real 0.95–1.04. Both problems came from strong
  AR (0.4) together with rising echo noise, which real residuals do not have.
- **The sign of the exact bias depends on the echo noise profile.** It is
  −2.1 SE under BASE (noise growing 2.5× over echoes) and +0.35 SE in the
  matched simulator. On real Bubbles ses-03 the cross-fitted exact bias is
  −0.5 to −0.65 SE (the scale differs a little with the bootstrap's SE).
  The hybrid AR(2) bootstrap captures only part of it. So the real noise
  has something that pushes the exact bias negative, which the matched
  simulator lacks and the bootstrap does not see.
- **Remaining candidates are spatial:**
  - noise variance and echo covariance that differ between voxels (vessels,
    CSF, edges), including echo correlation varying over voxels (SD 0.24
    against 0.06);
  - any link between those noise properties and the T2* map or the ω weights.

  The simulator's noise is homogeneous across voxels in variance, and
  homogeneous in echo structure up to sampling error.

**Next.** Add voxel-dependent noise to the simulator: variance and echo
correlation drawn per voxel, optionally tied to the T2* map's tissue classes.
Then rerun `null_construction.py`.

### Shared echo noise (2026-11-29): reproduces the real gap, and its echo profile sets the sign

**Per-voxel structure of real residuals.** Five runs were examined: Bubbles
ses-03, Bubbles arithmetic, Buttercup ses-04, motor sub-01 and PAFIN.
- Noise SD varies widely between voxels: log SD about 0.45 per echo.
- In the DIVA runs, voxels with high echo correlation carry a shared,
  autocorrelated noise component. The top quintile is compared with the bottom
  quintile in this Bubbles ses-03 table:

| Bubbles ses-03 | Lowest echo-correlation quintile (median 0.03) | Highest quintile (median 0.51) |
|---|---|---|
| Lag-1 autocorrelation, first / last echo | −0.08 / −0.08 | −0.01 / +0.09 |
| Lag-1 cross-correlation, echo 1 with last echo (÷ lag 0) | −0.10 | +0.18 |
| Noise SD, last / first echo | 0.77 | 0.94 |
| Leading echo eigenvector, cosine with TE·exp(−TE/T2*) / with exp(−TE/T2*) | 0.87 / 0.88 (all voxels) | 0.98 / 0.90 |

In the top quintile, the lag-1 cross-echo ratio (+0.18) is well above the mean
of the two echoes' lag-1 autocorrelations (+0.04). Per-echo AR filters driven
by shared innovations, as the sieve uses, imply about that mean. So the shared
part has its own, slower dynamics, on top of near-white noise that is
independent across echoes. The other DIVA runs look the same. Motor sub-01 has
little shared noise: median echo correlation 0.02. PAFIN has positive AR in
every quintile.

**Simulator change.** `sim.Condition` has new settings: `physio_frac`,
`physio_spread`, `physio_ar`, `physio_profile` and `voxel_sd_spread`. They
add to the existing (thermal) noise:
- one AR(1) series per voxel, shared across echoes with an echo profile:
  TE·exp(−TE/T2*), or exp(−TE/T2*) for `"s0"`;
- an amplitude that varies over voxels as a smooth log-normal field;
- an overall voxel noise scale.

The voxel fields belong to the dataset: `sim.noise_fields` draws them,
`simulate` returns them, and `make_noise(..., fields=)` reuses them for new
realizations. The first run of this test drew them anew for every fresh
realization. That inflated the fresh arm's spread (exact SD / SE 1.5), so its
result is discarded. The defaults leave the earlier settings unchanged.
`null_construction.py` takes the new settings as flags.

**Matched settings.** A sweep against Bubbles ses-03 chose these settings:
- thermal: AR 0.05, echo correlation 0, SD growth −0.25;
- voxel SD spread 0.55;
- shared noise: fraction 0.3, spread 1.0, AR 0.3.

They reproduce:
- echo-correlation percentiles of 0.03 / 0.10 / 0.20 / 0.41 / 0.72 (real
  0 / 0.10 / 0.21 / 0.35 / 0.60);
- lag-1 autocorrelation −0.04 (real −0.045);
- the bottom quintile;
- a top-quintile lag-1 cross-echo ratio of +0.14 (real +0.18).

They overshoot the top quintile's SD ratio: 1.18 against 0.94.

**Null-construction test.** 10 datasets, hybrid cross-fitted ω, in SE units
(SE over datasets in parentheses):

| Shared-noise profile | Null | Exact bias | Bootstrap estimate | Exact − bootstrap | Exact SD / SE |
|---|---|---|---|---|---|
| T2* (TE·exp(−TE/T2*)) | rolled | −1.90 | −1.76 | **−0.14** (0.02) | 1.02 |
| T2* | fresh | −2.06 | −1.80 | **−0.26** (0.01) | 1.04 |
| S0 (exp(−TE/T2*)) | rolled | +3.09 | +3.12 | **−0.03** (0.03) | 1.05 |
| S0 | fresh | +3.23 | +3.13 | **+0.10** (0.02) | 1.05 |

With the T2* profile the gap is negative on all 10 datasets in both arms.

**Reading.**

- **This reproduces the real-data result.** Shared, autocorrelated noise with
  a T2*-like echo profile gives the same picture as the real runs:
  - a rolled-null gap of −0.14 SE (real: −0.14 to −0.37 with the hybrid
    bootstrap);
  - an SE that is right (exact SD / SE 1.02; real 0.95–1.04).

  Hybrid V2's mean z was −0.25. No earlier simulator setting gave a gap
  beyond −0.04.
- **The mechanism is that the bootstrap shrinks a profile-driven bias toward
  zero.** Shared noise with an echo profile puts a large bias into D: −2 SE
  for a T2* profile, +3 SE for an S0 profile. The bootstrap recovers 87–97%
  of it, so the gap takes the sign of the bias. That is why the S0 control
  flips the sign of the fresh gap.
  - The likely reason is the per-echo AR model. The sieve gives each echo its
    own AR filter and shares only the innovations' signs and sizes. So the
    lagged covariance between echoes is implied by the two echoes' filters.
    That is too small when a slow shared component sits on top of fast
    independent noise, which is the +0.18 against +0.04 seen above.
  - D's bias depends on each voxel's full echo-by-time covariance, so the
    missing lagged cross-echo covariance biases it.
- **The rolled null is lenient here.** On fresh noise with the same model,
  the gap is about 0.12 SE larger (−0.26 against −0.14). The earlier
  simulators showed the same, by about 0.1 SE. On genuinely new noise,
  real-data bias is probably larger than V2 shows, perhaps about −0.3 to −0.5
  SE. A test that passes V2 by a small margin would not be calibrated.
- **On real data, the bias pushes noise-only components toward D < 0.** That
  is the direction of a T2*-like profile, because real shared noise is
  T2*-like. The size is a fraction of an SE, but it is systematic.

**Options to fix the bias.**
1. **A bootstrap that models the echo covariance over time per voxel.** For
   example, a vector AR across echoes, or a shared factor plus independent
   per-echo parts, each with its own AR and projection-corrected. This
   targets the mechanism directly. It is the larger change, and a vector AR
   has E² coefficients per lag to estimate from about 100 volumes.
2. **Estimate the bias without a parametric model:** the mean D over circular
   shifts of the segment's own residuals. This keeps every lagged cross-echo
   covariance. But it inherits the rolled null's leniency (about 0.12 SE
   here), because the residuals have already lost C dimensions. That would
   need a correction, perhaps a dof rescaling, checked in this simulator.
3. **Bound it instead:** report D with an extra uncertainty for bias, sized
   from the simulator. This is the least principled option.

Whichever is chosen, the matched simulator (`null_construction.py` with the
settings above, both profiles) is now the test bed. The fix has to bring the
fresh gap to about 0 for both the T2* and S0 profiles.

### Echo-rotated sieve (2026-11-29): a smoke test; small effect

**What changed.** `segment_bootstrap` and `bootstrap_tests` take an
`echo_rotate` option:
- Each voxel's residuals are rotated into an echo eigenbasis.
- The projection-corrected AR models are fit, and the draws made, per
  eigen-channel.
- The noise betas are rotated back.
- With pooling, AR is pooled within each eigen-channel.

There are two choices of basis:
- `"same"`: from the segment's own residuals.
- `"other"`: from the other half's residuals (cross-fitting and split only).

The basis from the segment's own residuals can overfit, because its top
channels favor directions with chance positive autocorrelation. The other-half
basis avoids that. `null_construction.py` takes
`--echo-rotate {same,other}`.

**Smoke test.** 2 datasets each, 100 fresh realizations, 3 bootstrap
replicates, 99 draws; matched shared-noise settings with the T2* profile, and
BASE. The per-echo rows with 10 datasets are from the sections above. Gaps
are exact − bootstrap, in SE units:

| Noise | Bootstrap | Rolled gap | Fresh gap |
|---|---|---|---|
| Shared noise, T2* profile | per-echo, 10 datasets | −0.14 | −0.26 |
| Shared noise, T2* profile | per-echo, smoke | −0.12 | −0.35 |
| Shared noise, T2* profile | rotated, `"same"` | −0.04 | −0.26 |
| Shared noise, T2* profile | rotated, `"other"` | −0.05 | −0.27 |
| BASE | per-echo, 10 datasets | −0.02 | −0.12 |
| BASE | rotated, `"same"` | +0.19 | +0.06 |
| BASE | rotated, `"other"` | +0.13 | −0.02 |

Over the 2 datasets, the SE of the gap mean is about 0.07 for shared noise and
0.01–0.03 for BASE.

**Reading.** With 2 datasets per row, these are smoke-test observations, not
estimates. The shared-noise changes (for example, −0.12 to −0.05 rolled) are
about one SE of the gap mean. The oracle check below gives a better, paired
estimate of rotation's effect.

- **Rotation appears to raise the bootstrap's bias estimate by about 0.1 SE.**
  The shift is clearest on BASE, where the SE is small: its rolled gap moves
  from −0.02 to +0.13, and BASE has no shared component to fix. On shared
  noise the rolled gap moves toward 0, but within about one SE.
- **The fresh-noise gap is the one that matters, and rotation does not visibly
  close it.** With shared noise it stays near −0.27. Rotation is therefore not
  a fix on its own.
- **The rolled null's leniency grows with shared noise.** On shared noise, the
  rolled exact bias is −2.09 and the fresh one −2.34, a 0.25 SE difference.
  On BASE the difference is 0.09. A bias fix that is checked only on rolled
  residuals (V2) can look right and still be wrong on new data, as the
  rotation does here.
- **What remains:** the bootstrap's per-voxel estimate of E[q_v], the
  noise-only quadratic form at each voxel, is biased under this noise model.
  The test above cannot tell whether the cause is the AR model's shape (an
  AR(2) fit to AR(1) plus white noise in each channel) or estimation noise in
  per-voxel fits from about 100 volumes, which the hybrid's mean shift then
  carries through a non-linear map.

**Next (oracle check).** In the simulator, compute each voxel's true E[q_v]
from the known noise covariance:
- thermal AR(1) per echo, with its echo SD;
- plus shared AR(1) with that voxel's amplitude and profile;
- through the segment's design and the projection.

Then compare Σ w E[q_v] with three things:
1. the exact fresh-noise bias (they should agree);
2. the per-voxel sieve estimate (the hybrid's bias side);
3. the pooled one.

That says whether the bias comes from the noise model's form or from
estimating it per voxel. It decides whether the fix is a better per-voxel
model, shrinking per-voxel fits toward the pooled ones, or a bias estimate
that does not go through a fitted model.

## Oracle check of the sieve's bias (2026-11-30)

In the simulator the noise covariance is known, so the bias of D on fresh noise
can be computed exactly. With weights from the other half,
E[D_half] = Σ_v w_v tr(A_v Cov(b_v)), where A_v = P_S0 − P_T2 and Cov(b_v)
follows from the noise model and the half's design. The script is a scratchpad
script, `oracle_check.py`. Settings: 8 datasets per noise setting, with the V2
dimensions (4 DIVA echoes, 300 volumes, 48 components). Each dataset had 150
fresh realizations, and the sieve was run on 10 of them. The sieve's expected
bias over its random signs is computed exactly (one draw per time point, each
with a single +1 sign, which sums to the expectation over Rademacher signs).
That removes only the sign-draw Monte Carlo error. The sieve values still carry
sampling error from the 10 realizations they were fit on, and all values carry
the spread over the 8 datasets.

The quantities compared:

- **exact:** the mean observed D over realizations.
- **oracle:** the true E[D], with each realization's own cross-fitted weights.
- **population sieve:** what the implemented sieve converges to with infinite
  data. It repeats each step of the real procedure with every sample moment
  replaced by its expectation: the projection-corrected AR(2) fit to the
  expected projected residual autocorrelations (the same grid), the
  HC2-adjusted, residual-derived innovation products with their rescaling to
  the fitted innovation variance, and the rescaled start values. Innovations
  are shared across echoes at the same time point, as in the bootstrap.
- **per-voxel, pooled and rotated sieve:** the sieve's expected bias from
  per-voxel, pooled, and echo-rotated (other-half basis) AR fits.

Values are in units of the bootstrap SE (`d_se` from the pooled-AR bootstrap,
199 draws, on the same realizations), the units of the earlier calibration
tables. The SD of D over realizations is 1.08 (shared) and 1.13 (V1) times the
bootstrap SE; in those units every difference below is within 0.04 of the one
shown. Means are over datasets, with the SE over datasets in parentheses.

| Difference | V1 settings | Shared T2* noise |
|---|---|---|
| exact − oracle | −0.005 (0.004) | +0.002 (0.004) |
| oracle − population sieve (model shape) | −0.03 (0.001) | −0.20 (0.01) |
| population sieve − per-voxel sieve (estimation) | −0.03 (0.005) | −0.06 (0.02) |
| oracle − per-voxel sieve (total, the hybrid's bias) | −0.06 (0.01) | −0.26 (0.01) |
| oracle − pooled sieve | −0.02 (0.01) | −0.53 (0.05) |
| oracle − rotated sieve | −0.01 (0.01) | −0.19 (0.01) |

**A correction.** An earlier version of this section used a "population sieve"
that was a Yule-Walker AR(2) fit to each echo's raw autocorrelation. That is not
what the implemented sieve converges to: the real fit matches the
autocorrelations of projected residuals, and the innovations come from those
residuals. The Yule-Walker version sits 0.07 SE (shared) and 0.03 SE (V1) above
the correct one, so it moved that much of the model-shape error into the
"estimation" row. The old split (shape −0.13, estimation −0.16) was wrong; the
totals did not change.

**Reading.**

- **The oracle matches the exact bias** to within 0.005 SE in both settings.
  It treats the opposite-half weights as fixed and ignores the run-wide
  normalization of the simulated noise; the agreement shows that both effects
  are negligible here (the cross-gap correlation of the shared AR(0.3) noise is
  0.3⁵ ≈ 0.002). The total per-voxel sieve gap with shared noise (−0.26 SE)
  matches the null-construction fresh gap (−0.26 SE), now in the same units.
- **Most of the gap is the model's shape.** A per-echo AR(2) with shared
  innovations cannot represent slow noise shared across echoes on top of fast
  noise that is not shared (−0.20 of −0.26). Even under the V1 settings, where
  every echo has the same AR(1), the population sieve is 0.03 SE low; that
  comes from the sieve's own steps (the AR grid, the leverage adjustment, and
  the start values), not from the noise model.
- **Estimation is a smaller, real bias.** Per-voxel AR fits from about 100
  volumes underestimate the bias by a further 0.03 (V1) to 0.06 (shared) SE.
  This does not average out over voxels, because the bias is a non-linear
  function of the AR coefficients.
- **Pooling trades one error for another.** It removes the estimation bias when
  voxels are alike (V1: −0.02). It is much worse when the shared noise's
  amplitude varies over voxels (−0.53).
- **Rotation helps a little** (−0.26 to −0.19 with shared noise), consistent
  with the model-shape term being the main problem.

**What this points to.** The model shape, not per-voxel estimation, is the main
error, so the next estimator should represent echo-shared, slow noise directly.
Two candidates, both to be judged by the same oracle comparison and then on the
real-data shift checks:

1. **A linear (moment) estimator.** E[D] is linear in the noise
   autocovariances: with Γ_v(k) the echo cross-covariance at lag k,
   Cov(b_vc) = Σ_k Γ_v(k) Σ_t d_tc d_(t+k)c. So a bias estimate could be built
   from the residuals' projection-corrected sample cross-covariances, with no AR
   model. This is a candidate that needs calibration, not an unbiased estimator
   by construction. Truncating the lags (and tapering, or regularizing the
   inversion of the projection operator) adds bias, which is largest for slow
   shared noise. The recovered covariance sequence need not be positive
   semidefinite. An ill-conditioned inversion amplifies per-voxel noise, and
   errors that are spatially correlated need not cancel in the weighted sum. It
   also does nothing for the SE side, which would still come from a sieve.
2. **A low-rank-plus-diagonal model.** Fit, per voxel or per region, a
   covariance model of a few slow echo-shared factors (each with its own echo
   profile and AR dynamics) plus independent per-echo noise, against the
   projected residual covariances, and evaluate E[D] with the trace formula.
   It is positive semidefinite by construction, its regularization is explicit,
   and the same model can drive the bootstrap draws, so the bias and the SE
   come from one noise model.

### Low-rank-plus-diagonal model in the oracle check (2026-11-30): removes most of the shape error

The second candidate above, built and run through the same oracle check
(scratchpad scripts `factor_noise.py` and `oracle_check.py`, same seed, datasets
and realizations as the sieve run; the exact, oracle and bootstrap-SE values of
the two runs agree to the last digit).

**Model.** Each voxel's noise over echoes and time is
Cov(ε_e,t, ε_f,s) = δ_ef ψ_e ρ(φ_e)^|t−s| + B_ef ρ(φ_f)^|t−s|: independent
per-echo noise (each echo with its own AR(1) coefficient) plus a shared part
(B positive semidefinite of rank K, one AR(1) coefficient per voxel). It is fit
to the residuals' symmetrized sample echo cross-covariances at lags 0–5. Their
expectations are linear in the noise autocovariances through the projection on
the mixing matrix, so the fit accounts for the projection exactly. Fitting:

1. On a grid of AR coefficients (−0.5 to 0.95 in steps of 0.05), an
   unconstrained least-squares fit is separable (each diagonal entry a
   two-column fit, each off-diagonal entry a one-column fit); the best grid
   point is chosen.
2. At that point, B is made rank K and ψ non-negative by alternating
   (principal-axis factoring).
3. Each echo's idiosyncratic AR is then re-chosen given B, and step 2 repeated
   (4 rounds). Without this, the per-echo AR is not identified when the diagonal
   lies in the shared part's span, as it does under the V1 settings.

The bias of each half then follows from the trace formula with the fitted
covariance. Variants: rank 1 per voxel (fd1), rank 2 per voxel (fd2), and rank 1
with the AR coefficients chosen once for all voxels (fd1, pooled; ψ and B still
per voxel).

**Unit checks.** Fit to the expected cross-covariances, the model recovers the
oracle bias exactly in both settings (relative error 1.6e-15 in V1 and 1.4e-15
with shared noise; pooled also exact; rank 2 within 5e-4). Both simulator
settings are exactly representable by the model, so the shape error here is
zero by construction (row 2 of the table).

**Results.** Bootstrap-SE units, 8 datasets, 150 realizations each; means over
datasets with the SE over datasets in parentheses. The sieve rows are from the
section above (10 realizations each).

| Difference | V1 settings | Shared T2* noise |
|---|---|---|
| oracle − population fd1 (model shape) | +0.000 (0.000) | −0.000 (0.000) |
| oracle − fd1 (total = estimation) | +0.094 (0.008) | −0.037 (0.006) |
| oracle − fd2 | +0.094 (0.011) | −0.045 (0.005) |
| oracle − fd1, pooled | +0.038 (0.003) | −0.060 (0.003) |
| oracle − per-voxel sieve (for comparison) | −0.06 (0.01) | −0.26 (0.01) |
| oracle − pooled sieve (for comparison) | −0.02 (0.01) | −0.53 (0.05) |

**Reading.**

- **With shared noise, the gap falls from −0.26 to −0.04 SE.** That is the
  setting that reproduced the real-data gap, and the improvement is what
  removing the shape error predicted (−0.20 of −0.26).
- **Under the V1 settings, the per-voxel fit errs the other way (+0.09 SE).**
  All of it is estimation: with about 100 volumes per half, the per-echo and
  shared AR coefficients are hard to tell apart when they are equal, and the
  grid choice is noisy. A rank-2 fit does not help; it adds parameters without
  fixing the identification.
- **Pooling the AR coefficients is the best balance:** +0.04 (V1) and −0.06
  (shared), against the sieve's best pair of −0.06 and −0.26. Unlike the pooled
  sieve, it does not collapse when the shared amplitude varies over voxels,
  because ψ and B stay per voxel; only the dynamics are pooled.
- **The per-realization estimate costs little variance.** Its SD over
  realizations is 0.50 (shared) to 0.58 (V1) of D's, but it moves with D, so
  subtracting it widens the spread of D by only 1.5% relative to subtracting
  the oracle.

**Caveats.**

- **The simulator is in the model's class.** Both settings are exactly
  diagonal-plus-rank-1 with AR(1) parts, so these results bound only the
  estimation error. Real residuals have longer memory and possibly more than
  one shared factor; the real-data shift checks are the test that matters.
- **The SE side is not addressed.** These are bias estimates only. The SE still
  comes from the hybrid bootstrap; driving the bootstrap draws from the fitted
  model, so that bias and SE come from one noise model, is the next step.
- **Grid and lag choices are untested.** The lag cutoff (5) and the AR grid were
  fixed, not tuned; the V1 estimation error may depend on them.

**Next.** Port the pooled rank-1 variant into the calibration code as an
alternative to the sieve's bias term, and run the real-data shift checks with
it. If it holds there, build the bootstrap draws from the same fitted model.

### Factor model on the real-data shift null (2026-12-01): worse than the hybrid

`shift_exact.py --factor --skip-exact` on the three DIVA runs of the hybrid
check (stride 2), 20 shifts each, rank 1 with per-voxel (fd1) or pooled
(fd1_pool) AR coefficients. Exact means and SEs come from the hybrid run
(`--skip-exact`); a 2-shift smoke run on Buttercup recomputed the exact means
and matched them to 4e-15. Mean exact − estimate over components, in units of
the hybrid's bootstrap SE (in parentheses, the fraction of components with a
negative difference):

| Run (dof per half) | Weights | Hybrid | fd1 | fd1, pooled |
|---|---|---|---|---|
| Bubbles ses-03 EIRT (99) | cross-fitted | −0.30 (0.81) | −0.53 (0.98) | −1.04 (1.00) |
| | fixed | −0.37 (0.94) | −0.71 (1.00) | −1.04 (1.00) |
| Bubbles ses-01 arithmetic (99) | cross-fitted | −0.25 (0.85) | −0.35 (0.98) | −0.51 (1.00) |
| | fixed | −0.29 (0.98) | −0.52 (1.00) | −0.48 (1.00) |
| Buttercup ses-04 SORPF (60) | cross-fitted | −0.20 (0.95) | −0.29 (1.00) | −0.12 (0.89) |
| | fixed | −0.14 (0.92) | −0.36 (1.00) | −0.15 (1.00) |

The SD of the pooled estimate across shifts is 0.11–0.34 SE, so the Monte
Carlo error of each 20-shift mean is under 0.08 SE; the differences between
columns are larger than that.

**Reading.**

- **The factor model overstates the bias more than the hybrid does**, on every
  run but Buttercup, and on almost every component. Per-voxel fits are 0.1–0.35
  SE worse than the hybrid; pooled fits up to 0.7 SE worse.
- **Pooling fails on real data as the pooled sieve did.** In the simulator the
  pooled variant was best, because every voxel had the same dynamics. Real
  voxels do not, and one AR pair for all of them misfits most.
- **The simulator result does not transfer.** There, the model removed the
  shape error because the simulated noise was in its class. Real residuals are
  not, or the null construction itself biases the comparison; this check cannot
  tell which. Two candidates, both shared with the sieve but possibly larger
  here:
  1. *Null construction.* The null is shifted full-run residuals, refit on each
     half, not stationary noise projected once. The fit inverts the half's
     projection as if the variance along the mixing matrix were still there,
     which for this null it is not. The earlier simulator test found this was
     not the sieve's problem, but it has not been run for the factor model.
  2. *Long memory.* AR(1) parts fit to lags 0–5 extrapolate the slow part of
     real noise; if its autocorrelation decays more slowly or more quickly than
     AR(1), q_c is off, most for slow shared noise.

**Next.** Before any further estimator work, separate the two: run the
factor model in the simulator on the rolled null (as in the null-construction
test), and measure its misfit on real residuals at lags beyond the fitted ones.
If the rolled null explains the gap, the comparison is at fault, not the
model. If the misfit does, the model needs longer-memory dynamics. Until then
the hybrid stays the bias correction.

### Why the factor model fails on real data (2026-12-01): neither the null nor long memory

Two diagnostics, as planned above.

**1. The factor model on the rolled null in the simulator.**
`null_construction.py --factor`: the same 10 datasets, seed and settings as the
earlier null-construction runs, with the factor model's bias computed on the
same 5 nulls per arm as the hybrid bootstrap (cross-fitted weights). The hybrid
columns reproduce the earlier runs (V1: −0.02 rolled, −0.12 fresh; shared T2\*
noise: −0.14 rolled). Exact − estimate in bootstrap-SE units, mean over
datasets (SE over datasets in parentheses):

| Setting | Null | Hybrid | fd1 | fd1, pooled |
|---|---|---|---|---|
| V1 | fresh | −0.12 (0.02) | +0.05 (0.02) | −0.02 (0.02) |
| | rolled | −0.02 (0.02) | +0.20 (0.02) | +0.11 (0.02) |
| Shared T2\* noise | fresh | −0.26 (0.01) | −0.10 (0.02) | −0.10 (0.02) |
| | rolled | −0.14 (0.02) | +0.06 (0.04) | +0.00 (0.03) |

- **The rolled null does not explain the real-data gap.** It moves the factor
  model's gap by +0.10 to +0.16 SE relative to fresh noise, in both settings:
  the opposite direction from the real gaps (−0.12 to −1.04). As for the
  hybrid, the rolled null is lenient, so the real-data shift checks, if
  anything, understate how far the factor model is off on new noise.
- **On noise in its class, the factor model beats the hybrid on both nulls**
  (shared noise, rolled: 0.00 pooled against −0.14). On real data it is worse.
  So real residuals are outside the model's class in a way that matters.

**2. Misfit on real residuals beyond the fitted lags.** `factor_misfit.py`:
the model (lags 0–5) is fit to each cross-fitting half of the unshifted
residuals of the three DIVA runs (stride 2), and its predicted residual
cross-covariances are compared with the sample ones at lags 0–40. Two sums over
voxels, relative to the sample lag-0 value: `atrace` = Σ_v w_v tr(A_v C_v(k)),
the combination D's bias is built from (w = the other half's ω, each
component's normalized, averaged over components), and `diag` = the total
autocovariance over echoes. Reference: 3 simulated datasets per oracle setting
(in the model's class). Observed − predicted, summed over each lag band, mean
over halves:

| Source | Variant | `atrace` 0–5 | `atrace` 6–20 | `atrace` 21–40 | `diag` 0–5 | `diag` 6–20 |
|---|---|---|---|---|---|---|
| Bubbles EIRT | fd1 / pooled | −0.07 / −0.15 | −0.05 / +0.01 | −0.03 / −0.04 | −0.02 / +0.05 | −0.00 / −0.03 |
| Bubbles arithmetic | fd1 / pooled | −0.10 / −0.06 | −0.03 / −0.02 | −0.00 / −0.02 | −0.02 / +0.04 | +0.02 / −0.03 |
| Buttercup SORPF | fd1 / pooled | −0.09 / −0.06 | +0.01 / −0.02 | +0.00 / −0.01 | −0.02 / +0.01 | +0.01 / −0.01 |
| Sim, V1 | fd1 / pooled | +0.08 / +0.03 | +0.06 / +0.02 | +0.00 / −0.03 | −0.04 / +0.01 | −0.03 / +0.01 |
| Sim, shared T2\* | fd1 / pooled | −0.02 / −0.02 | −0.04 / −0.06 | +0.05 / +0.04 | −0.03 / −0.00 | −0.01 / +0.00 |

- **No long-memory misfit.** Beyond lag 5, the real misfit (−0.05 to +0.01)
  is within the range the simulator shows from sampling error alone. This
  agrees with the earlier AR-misfit check of the sieve (lags 3–15).
- **The misfit is inside the fitted lags, in the bias-relevant combination.**
  The total autocovariance (`diag`) is fit about as well as in the simulator,
  but the model overpredicts `atrace` by 6–15% of lag 0 on every real run and
  variant. Overpredicting it overstates the bias, which is the direction of
  the real-data gap. In the simulator, the sign of this misfit matches the
  sign of the oracle gap in both settings (V1 positive, shared negative).
  Across runs it does not track the size of the gap closely; the worst case,
  pooled on Bubbles EIRT (−0.15), does go with the largest gap (−1.04).

**Reading.** The factor model fails on real data because diagonal-plus-rank-1
does not capture real noise's echo structure, and the least-squares fit, which
weights every echo entry equally, puts its error along A = P_S0 − P_T2, the
direction that sets D's bias. Not because of the null construction, and not
because of memory beyond lag 5. An earlier, unrelated echo-misfit study (of
component betas against the S0 + T2\* line, branch `misfit`) traced real
departures from a single-compartment echo model mostly to partial volume at
the mask edge; the same may hold for the noise.

**Next (candidates, not started).**

- Check whether the per-voxel `atrace` misfit concentrates at the mask edge
  (needs per-voxel output from `factor_misfit.py`).
- Fit the model so that the A direction is weighted (for example, add
  tr(A C(k)) as an explicit fit target), or with rank 2 on real data, and
  rerun the real-data shift check.
- Until one of these closes the real-data gap, the hybrid stays the bias
  correction.
