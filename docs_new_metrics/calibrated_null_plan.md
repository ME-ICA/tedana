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
