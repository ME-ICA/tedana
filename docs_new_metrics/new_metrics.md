# New TE-dependence metrics in the `improve-f-maps` branch

This document explains the new component-level metrics that this branch adds to
`tedana`. It is written for someone who has used `tedana` once or twice and knows
the basic idea of multi-echo fMRI, but who has not thought hard about the math
behind `kappa` and `rho`.

By the end you should understand:

- the signal model these metrics are built on,
- what each new column in the `desc-tedana_metrics.tsv` table means,
- how the new metrics differ from the classic `kappa` / `rho`, and
- how they actually behaved on a real dataset (including a caveat you should know
  about before trusting the permutation p-values).

All figures were generated from a real run on `ds006185`, subject `sub-20188`
(5 echoes at TE = 14.2, 38.9, 63.7, 88.4, 113.1 ms), classified with the new
`permutation` decision tree. The companion document
[`permutation_decision_tree.md`](permutation_decision_tree.md) explains that tree.

---

## 1. Background: why multi-echo, and what `kappa`/`rho` are doing

In a multi-echo acquisition the same slice is read out several times after a single
excitation, at increasing echo times (TE). The signal in a voxel decays with TE
according to a **monoexponential model**:

$$ S(TE) = S_0 \, e^{-TE / T_2^*} $$

- **S₀** ("S-zero") is the signal extrapolated back to TE = 0. It reflects proton
  density and receive sensitivity — basically *how much signal there is*. Changes
  in S₀ scale every echo by the same factor.
- **T₂\*** is the transverse relaxation time. It controls *how fast* the signal
  decays across echoes.

The BOLD effect is, to first order, a **T₂\* effect**: neuronal activity changes
local deoxyhemoglobin, which changes T₂\*. Many nuisance signals (motion-induced
inflow, some respiration effects, scanner instabilities) instead look like **S₀**
changes. So the central trick of multi-echo denoising is:

> A real BOLD signal should change the echoes in the *shape* that a T₂\* change
> produces; an S₀-like artifact changes them in a different shape.

Classic `tedana` quantifies this per ICA component with two numbers:

- **`kappa`** — a weighted measure of how strongly a component's echo-wise pattern
  follows a **T₂\*** model.
- **`rho`** — the same, but for an **S₀** model.

A component with high `kappa` and low `rho` is "BOLD-like" and tends to be accepted;
high `rho` / low `kappa` is "noise-like" and tends to be rejected. These are
**unbounded weighted F-statistics**, which makes them hard to interpret on an
absolute scale and forces the decision trees to compare each component against the
distribution of all the others (elbow-finding, etc.).

The new metrics in this branch try to do three things the classic metrics don't:

1. Use **physically correct basis functions** derived from each voxel's own T₂\* and
   S₀, instead of a single approximate basis.
2. Produce a **bounded, interpretable variance fraction** (`kappa_star`,
   `rho_star`) instead of an unbounded statistic.
3. Provide an actual **statistical test of spatial specificity** (`p_t2`, `p_s0`)
   via permutation, rather than relying on parametric F-distributions with the
   wrong degrees of freedom.

---

## 2. The signal model and its two "fingerprints"

Everything below comes from linearizing the monoexponential model. If S₀ and T₂\*
fluctuate by small amounts around their baseline, a first-order Taylor expansion
gives:

$$ \delta S(TE) \;\approx\; \underbrace{\frac{\partial S}{\partial S_0}}_{\phi_{S_0}} \, \delta S_0 \;+\; \underbrace{\frac{\partial S}{\partial T_2^*}}_{\phi_{T_2^*}} \, \delta T_2^* $$

with the two **basis functions**

$$ \phi_{S_0}(TE) = e^{-TE/T_2^*}, \qquad \phi_{T_2^*}(TE) = S_0\, e^{-TE/T_2^*}\,\frac{TE}{T_2^{*2}}. $$

These are the heart of all the new metrics. The key point is that an S₀ change and a
T₂\* change leave **different shapes** in the echo dimension:

![Signal model and basis functions](figures/fig1_basis_functions.png)

- **Panel A** shows the monoexponential decay and what happens to it when T₂\*
  increases by 8% (green, BOLD-like) versus when S₀ increases by 8% (purple).
- **Panel B** isolates the *change* each effect produces (ΔS vs TE). An S₀ change is
  largest at the **early** echoes and shrinks with TE; a T₂\* change is **zero at
  TE = 0**, peaks around TE ≈ T₂\*, and falls off again. These are the "fingerprints".
- **Panel C** is exactly the two basis functions $\phi_{S_0}$ and $\phi_{T_2^*}$,
  evaluated at this dataset's 5 echo times. The metrics ask: *which fingerprint does
  this component's echo profile look like?*

Because these bases are built from each voxel's own T₂\* and S₀, the test is
"local": it asks whether a component's echo pattern matches the T₂\* sensitivity
*at that specific voxel*, not just whether it has some generic TE-dependence.

---

## 3. `kappa_star` and `rho_star` — descriptive variance fractions

These come from `dependence.compute_te_variance`. For each component and each voxel:

**Step 1 — get the data.** The "echo-wise betas" `Y` are the unstandardized ICA
parameter estimates: how strongly this component loads onto each echo at this voxel.
There are `n_echoes` numbers per voxel per component.

**Step 2 — fit three nested ordinary-least-squares models** of `Y` onto the bases:

| Model | Predictors | Residual sum of squares |
|-------|-----------|--------------------------|
| Full | $\phi_{S_0}$ and $\phi_{T_2^*}$ | `SSE_full` |
| S0-only | $\phi_{S_0}$ | `SSE_s0only` |
| T2*-only | $\phi_{T_2^*}$ | `SSE_t2only` |

**Step 3 — compute Type III ("unique") sums of squares.** This is the variance each
basis explains *over and above* the other one — important because the two bases are
correlated, so you cannot just credit each one independently:

$$ \mathrm{SS}_{T_2^*} = \mathrm{SSE_{s0only}} - \mathrm{SSE_{full}}, \qquad \mathrm{SS}_{S_0} = \mathrm{SSE_{t2only}} - \mathrm{SSE_{full}}. $$

`SS_T2*` is "how much worse the fit gets if I drop the T₂\* basis" — i.e. the unique
T₂\* contribution.

**Step 4 — aggregate across voxels** using the component's spatial weights `w`
(the squared component loadings, so high-loading voxels count more). Crucially this
uses a **sum-of-sums**, not an average of per-voxel ratios:

$$ \kappa^* = \frac{\sum_v w_v\,\mathrm{SS}_{T_2^*,v}}{\sum_v w_v\,(\mathrm{SS}_{T_2^*,v} + \mathrm{SS}_{S_0,v})}, \qquad \rho^* = \frac{\sum_v w_v\,\mathrm{SS}_{S_0,v}}{\sum_v w_v\,(\mathrm{SS}_{T_2^*,v} + \mathrm{SS}_{S_0,v})}. $$

The figure below shows the whole pipeline at a single voxel:

![Variance decomposition at one voxel](figures/fig2_variance_decomposition.png)

### Interpretation

- `kappa_star` and `rho_star` are **fractions that sum to 1** (verified to within
  floating-point error on the real run). `kappa_star = 0.8` means 80% of this
  component's *explainable* echo-wise variance has the T₂\* fingerprint.
- `kappa_star ≈ 1`: predominantly T₂\*-driven → **consistent with** BOLD.
- `kappa_star ≈ 0`: predominantly S₀-driven → consistent with S₀ noise (respiration,
  cardiac, inflow).
- `kappa_star ≈ 0.5`: mixed.

> **Important caveat that the code docstring stresses:** a high `kappa_star` means
> the echo *shape* is T₂\*-like. It does **not** prove the component is neuronal
> BOLD. Motion-correlated susceptibility changes, for example, are also genuine
> T₂\* effects. T₂\*-alignment is *necessary but not sufficient* for BOLD.

### How is this different from classic `kappa`?

On the (correctly-run) data, `kappa_star` is **positively but only moderately
correlated** with classic `kappa` (Pearson r ≈ 0.73) — related, but far from
redundant:

![kappa_star distribution and vs classic kappa](figures/fig3_empirical_kappastar.png)

- **Panel A**: `kappa_star` spreads across most of the 0–1 range, and the accepted
  components (blue) sit clearly above the rejected ones (red), with the split near
  ~0.5–0.8.
- **Panel B**: components with very high `kappa` reliably have high `kappa_star`
  (top-right), but in the more crowded low-`kappa` region the two diverge — at a
  given classic `kappa` of ~7–15, `kappa_star` ranges from ~0.2 to ~0.8. So the new
  metric agrees with `kappa` on the obvious BOLD-like components but reorders the
  ambiguous middle, which is where it adds information. Classic `kappa` rewards
  *strong, globally TE-dependent* components and is unbounded (x-axis past 45);
  `kappa_star` measures the *composition* of the variance and is bounded to [0, 1].

> **Note on the earlier draft.** A previous version of this document reported these
> two metrics as "almost completely uncorrelated" (r ≈ −0.06). That number came from
> the *buggy* run (see §6) in which the T2\* validity thresholds filtered out every
> voxel, so `kappa_star` was computed from a near-empty/degenerate set. With the units
> bug fixed, the genuine relationship is the moderate positive correlation shown above.

---

## 4. `f_t2star` and `f_s0` — partial F-statistics (descriptive)

For each voxel the code also forms partial F-statistics for each basis:

$$ F = \frac{\mathrm{SS}/1}{\mathrm{SSE_{full}}/(n_e - 2)} $$

where `n_e` is the number of valid echoes at that voxel (so the denominator degrees
of freedom adapt to the adaptive mask). These are aggregated to the component level
as a **weighted average**.

The docstring is candid that this averaging is "statistically suboptimal" — averaging
F-statistics across voxels does not give you a meaningful component-level F. These
columns are provided mainly for diagnostics and continuity with the classic
F-statistic maps; **they are not used by the `permutation` decision tree** for
inference. Treat them as descriptive only.

> If you want a *valid* per-component statistic that compares T₂\* against S₀, the
> permutation contrast `p_s0_gt_t2` (§7) is the principled replacement for these
> averaged F-statistics.

---

## 5. `r2_full` — does the model even fit?

`kappa_star` tells you the *composition* of the explained variance, but not *how
much* variance is explained. A component could be 95% "T₂\*" of a tiny, badly-fit
signal. `r2_full` fills that gap. Per voxel it is the ordinary coefficient of
determination of the full two-basis model,

$$ R^2 = 1 - \frac{\mathrm{SSE_{full}}}{\mathrm{SST}}, \qquad \mathrm{SST} = \sum_e (Y_e - \bar{Y})^2, $$

averaged across voxels with the same spatial weights.

- `r2_full` near 1: the echo profile is well described by the monoexponential
  bases.
- `r2_full` near 0 (or negative before clipping): the component's echo-wise
  structure does **not** match the expected model — so any `kappa_star`/p-value for
  it is on shaky ground.

The `permutation` tree uses this directly: components with `r2_full < 0.2` are
rejected as **"Poor model fit"**, on the logic that if the model doesn't describe the
echoes, the T₂\*/S₀ decomposition is meaningless.

![r2_full vs kappa_star](figures/fig5_r2_full.png)

On the fixed run, `r2_full` had a **median of ~0.33** (range ≈ −0.07 to 0.53), and
only **2 of 133** components fell below the `0.2` "poor fit" threshold. In the figure,
the well-fitting, high-`kappa_star` components (upper right, blue) are exactly the
accepted ones, while rejected components (red) spread to lower `kappa_star` and fit
quality. A handful of components have `r2_full` near or below 0 — their echo profiles
genuinely don't match the monoexponential model, so their other metrics should be
treated with caution. (For comparison, the buggy run in §6 reported a median of 0.235
with 61/133 below 0.2 — another symptom of the degenerate, all-voxels-filtered state,
not a property of the data.)

---

## 6. `p_t2` and `p_s0` — permutation test of *spatial specificity*

This is the conceptually new contribution, from
`dependence.compute_te_variance_permutation`. The descriptive metrics above can be
fooled: a component could have a globally T₂\*-shaped echo profile without that shape
being **specifically aligned to the local T₂\* map**. Real BOLD should be aligned —
the echo response in each voxel should match *that voxel's* T₂\* sensitivity. That is
what these p-values test.

### The null hypothesis

> The component has echo-wise structure, but that structure is **not** specifically
> aligned with each voxel's *local* T₂\* (or S₀) sensitivity.

### How the permutation works

- The **test statistic** is the aggregated unique variance `SS_T2*` (for the T₂\*
  test) or `SS_S0` (for the S₀ test) from §3 — bigger means better alignment.
- To build the null, the code **shuffles which voxel's basis function is assigned to
  which voxel's data**, *within strata of voxels that share the same number of valid
  echoes*. For the T₂\* test it permutes only $\phi_{T_2^*}$ and keeps $\phi_{S_0}$
  local (and vice versa for the S₀ test), so each test isolates one effect.
- This preserves each component's total variance, the within-voxel echo correlations,
  and the marginal set of basis shapes, while breaking the **spatial alignment**
  between basis and voxel.
- 1000 permutations are run (parallelizable via `n_threads`). The p-value is the
  one-tailed tail probability with the standard +1 correction:

$$ p_{t2} = \frac{\#\{\,\mathrm{SS}_{T_2^*}^{\text{perm}} \ge \mathrm{SS}_{T_2^*}^{\text{obs}}\,\} + 1}{n_{\text{perm}} + 1}. $$

![Permutation logic and observed p-values](figures/fig4_permutation.png)

**Panel A** is the textbook picture: if the observed unique-variance statistic
(green line) sits far out in the right tail of the permuted null (grey), the p-value
is small and the alignment is "spatially specific".

### Interpretation

- **Low `p_t2`** → echo pattern is spatially aligned with local T₂\* → consistent
  with BOLD-like signal.
- **Low `p_s0`** → aligned with local S₀ → consistent with S₀-driven noise.
- **Both low** → mixed / ambiguous.
- **Both high** → non-specific echo structure (no local alignment to either).

Note `kappa_star_perm` / `rho_star_perm` are *also* returned by this function — they
are the same descriptive variance fractions as `kappa_star`/`rho_star` (on the real
run they match to ~7 decimal places, r = 1.000). The tree uses the `_perm` versions
simply because they come out of the same call as the p-values.

### A unit bug that made the p-values degenerate (now fixed)

**Panel B** above shows the `p_t2`/`p_s0` values from the *original* run, and they were
a warning sign. Every component had

- `p_t2 ∈ {0.498, 1.0}` and `p_s0 ∈ {0.4995, 1.0}` — only two discrete values each,
- and **not a single component reached `p < 0.05`.**

This is not a property of the data or the statistical idea — it was a **units bug** in
the metric code, found by isolating the cause rather than guessing:

- The basis functions need a voxel-wise T₂\* value. The metric's validity filter
  excluded voxels whose T₂\* fell outside `[t2s_min, t2s_max]`, whose **defaults were
  `5.0` and `500.0`** — i.e. **milliseconds** (a physiological 5–500 ms T₂\* range).
- But tedana works internally in **seconds** (TEs are converted to seconds per BIDS,
  and `fit_decay` returns T₂\* in seconds, ~0.05 s).
- So every voxel had T₂\* ≈ 0.05, which is **below `t2s_min = 5`**, and the filter
  **dropped them all**. With no voxels left, the permutation null collapses and the
  p-values degenerate to the `{≈0.5, 1.0}` pattern above.

The tell-tale clue was that `kappa_star` was still *valid and varying* while the
p-values were degenerate — which a "spatially homogeneous T₂\*" explanation cannot
produce, but an all-voxels-filtered explanation can (the descriptive fractions are
computed in a path that, in the run that produced these artifacts, still saw voxels).
The fix is to express the validity thresholds in the **same units as the input**
(seconds): `t2s_min = 0.005`, `t2s_max = 0.5`, with the docstrings corrected from
"milliseconds" to "seconds". Notably the decomposition *math* is already unit-invariant
(it depends only on the ratio `TE/T2*`); rescaling TE and T₂\* by ×1000 leaves
`kappa_star` unchanged to machine precision — so **only the validity thresholds were
wrong**, nothing about the statistics.

After the fix, **re-running the full tedana workflow on the same dataset** yields a
healthy, spread-out p-value distribution: **126 of 133** components reach `p_t2 < 0.05`
and **98 of 133** reach `p_s0 < 0.05` (versus *zero* before), across 17 distinct `p_t2`
values. The before/after is stark:

![p-values before vs after the fix](figures/fig4b_pvalues_fixed.png)

Most components land in the lower-left of the p_t2/p_s0 plane (Panel B of the previous
figure) — significant for **both** bases, i.e. "Mixed T2\*/S0" — while a cluster has
low `p_t2` but high `p_s0` (T2\*-specific, the BOLD-like accepts). The general lesson
still stands — **always sanity-check that some components achieve `p < 0.05`** before
trusting the tree's finer distinctions — but on this data the test now discriminates
cleanly.

---

## 7. `p_s0_gt_t2` — is a component significantly *more* S₀ than T₂\*?

`p_t2` and `p_s0` are two *separate* tests ("is T₂\* alignment better than chance?"
and "is S₀ alignment better than chance?"). A component can be significant on **both**
— that's the whole "Mixed T₂\*/S₀" group. Neither test answers the question you
actually need for noise rejection: *is this component aligned with S₀ more strongly
than with T₂\*?* `p_s0_gt_t2` is that direct, paired contrast.

### The statistic

Take the per-voxel unique variances from §3 and form their difference, aggregated with
the same spatial weights:

$$ D = \sum_v w_v\,(\mathrm{SS}_{S_0,v} - \mathrm{SS}_{T_2^*,v}). $$

`D > 0` means S₀ explains more than T₂\*. A pleasant simplification falls out: in
the difference `SS_S0 − SS_T2*` the shared full-model term **cancels**, so `D`
reduces to the difference of the two *single-basis* (marginal) fits — equivalently,
`D > 0 ⟺ rho_star > kappa_star`.

### The old null and why it failed

The original implementation turned `D` into a p-value by **shuffling both basis
functions together** — applying the same spatial permutation to `φ_S0` and `φ_T2*`
simultaneously, destroying local alignment while keeping the within-voxel basis pairing
intact. The intent was to absorb any baseline asymmetry between the two basis shapes.
In practice this null carried a large **basis-shape bias**: `φ_S0` (a monotonic decay)
generically captures structured echo signal better than `φ_T2*` (a TE-weighted bump
that peaks near TE ≈ T₂\* and falls off again), so the permuted statistic drifted
systematically *positive* even when the true `D` was negative (i.e. even for
T₂\*-dominant components). The one-sided right-tail test was therefore partially
decoupled from the sign of `D`.

The consequence on the example dataset: **34 of the 53 components flagged as
"S₀-dominant" were actually T₂\*-dominant** (`kappa_star > rho_star`), amounting to
**19.3% of the total variance wrongly removed** — including ICA_024 (`kappa_star =
0.715`) and ICA_072 (4.7% of variance). Meanwhile 6 genuinely S₀-dominant components,
including ICA_003, slipped through undetected.

### The fix: a zero-centered sign-flip null

The old null is replaced by a **Rademacher (sign-flip) null**: for each permutation,
draw `s_v ∈ {−1, +1}` i.i.d. uniformly at random per voxel, and recompute

$$ D^{\text{perm}} = \sum_v s_v\,\delta_v, \qquad \delta_v = w_v\,(f_{S_0,v} - f_{T_2^*,v}), $$

where `f = (φ·y)²/‖φ‖²` is the marginal single-basis fit at that voxel. Because `f`
is a squared projection, its expectation equals noise variance, so `δ_v` is zero-mean
under noise. The null distribution is therefore **centered at zero by construction**: a
component with `D < 0` (T₂\*-dominant) cannot yield a small p-value regardless of how
large the basis-shape difference is. The reported value is

$$ p_{\text{s0\_gt\_t2}} = \frac{\#\{\,D^{\text{perm}} \ge D\,\} + 1}{n_{\text{perm}} + 1}. $$

This is computed in the **same permutation pass** as `p_t2`/`p_s0`, so the
recalibrated statistic requires no additional computation.

### Result

The recalibrated metric flags **12 components** as significantly S₀-dominant
(`p_s0_gt_t2 < 0.05`), **all 12** with `rho_star > kappa_star`. Zero of the 34
formerly false-rejected T₂\*-dominant components are flagged.

![Recalibrated p_s0_gt_t2: every flagged component is S0-dominant](figures/fig7_psig_recalibrated.png)

### Interpretation

- **Low `p_s0_gt_t2`** → the component is significantly more S₀- than T₂\*-weighted →
  candidate for rejection as S₀-driven noise (respiration, cardiac, inflow).
- **High `p_s0_gt_t2`** → T₂\*-leaning, balanced, or mixed → **retained**.

A *mixed* component (significant on both bases but roughly balanced) lands near the
centre of the null, so it is **not** flagged — which is the intended behaviour when
mixtures of BOLD and non-BOLD signal should be kept.

**Tree use.** The `permutation` tree rejects on `p_s0_gt_t2 < 0.05` **AND**
`rho_star_perm > 0.6`. The second condition is an effect-size floor: it ensures that
balanced or mixed components survive the gate even if the test is nominally significant.
On the example run, this combined criterion rejects **4** clearly S₀-dominant
components. Note that ICA_003 (`rho_star = 0.543`) is not flagged here; it is caught
instead by the slice-banding and spike metrics described in §§9–10.

---

## 8. When TE-dependence metrics are not enough

The metrics above all ask some version of the same question: *does this component's
echo-wise pattern look like a T₂\* or S₀ effect?* For most noise sources that is
sufficient. But ICA_003 in the example dataset is instructive: by every TE-dependence
and spatial-specificity measure it looks like a legitimate mixed component —
`kappa_star = 0.457`, `rho_star = 0.543`, `p_t2 = 0.002` (real, spatially specific
T₂\* structure), `r2_full` well above 0.2. Yet it is noise: its weight map shows
periodic slice banding (a multiband leakage artifact), and its time series contains a
large transient spike.

The artifact signature lives entirely **outside** the echo-dependence model — in the
*spatial structure* of the weight map and the *temporal structure* of the mixing time
series. No TE-dependence or spatial-specificity statistic can isolate ICA_003 without
also rejecting genuine mixed-BOLD components that happen to have similar `kappa_star`
and `rho_star`. This motivates two new metrics, each orthogonal to the echo-model
family above.

---

## 9. `slice_banding` — spatial artifact score

### What it detects

Simultaneous-multislice (multiband) acquisitions can produce artifacts where ICA
components inherit the acquisition's slice-leakage pattern — the weight map shows
periodic banding aligned with the slice order. `slice_banding` scores how much of a
component's spatial weight map has this character.

### How it is computed

For each of the three spatial axes (x, y, z):

- **`bandR2`** — the fraction of the weight-map variance explained by the per-slice
  mean along that axis. A high value means the variance is organized into stripes
  (slice-banded), regardless of whether those stripes are smooth or alternating.
- **`bandMB`** — after removing the linear trend from the slice-profile signal, the
  fraction of power in the upper half of the spatial-frequency spectrum. High-frequency
  dominance separates multiband leakage (alternating or rapidly-cycling stripes) from
  smooth anatomical gradients that also score high on `bandR2`.

The per-axis statistic is `bandR2 × bandMB`, and `slice_banding` is the **maximum
over the three axes**. The product ensures both conditions — overall slice-structure
*and* high spatial frequency — must be present; neither alone is sufficient.

### Empirical range

Real signal scores approximately 0.001; slice-artifact components are roughly 100×
higher. On the example run the three human-labelled slice artifacts score ICA_117 =
0.175, ICA_003 = 0.138, and ICA_015 = 0.124.

**Reject gate:** `slice_banding > 0.10`

![slice_banding: artifacts ~100x above signal](figures/fig8_slice_banding.png)

---

## 10. `spike` — temporal kurtosis

### What it detects

A component dominated by an isolated transient event (motion spike, scanner glitch,
physiological outlier) will have a time series whose amplitude distribution has heavy
tails — high kurtosis. Smooth, oscillatory, or task-related signals stay close to
Gaussian.

### How it is computed

`spike` is the **Fisher (excess) temporal kurtosis** of the **linearly detrended**
mixing time series. Linear detrending removes slow drift that could otherwise inflate
kurtosis, while avoiding the more aggressive differencing or robust-baseline approaches
that would over-flag legitimate slow structure. No S₀ guard is applied — spike noise
can appear in T₂\*-leaning components as well as S₀-leaning ones.

### Empirical range

On the example run the 8 human-labelled spike-noise components score 19–205 (ICA_078 =
205, ICA_036 = 90, ICA_039 = 58, ICA_003 = 45, ICA_075 = 44, ICA_070 = 40,
ICA_056 = 35, ICA_009 = 19). The next-highest component scores 13.5; the median
component scores approximately 3. The distribution has a clear gap between 13.5 and 19.

**Reject gate:** `spike > 15`

![spike: clear gap between signal and noise](figures/fig9_spike.png)

---

## 11. Summary table of the new columns

| Column | Source function | Type | Range | Used by `permutation` tree? |
|--------|-----------------|------|-------|------------------------------|
| `kappa_star` | `compute_te_variance` | descriptive T₂\* variance fraction | [0, 1] | (minimal tree) |
| `rho_star` | `compute_te_variance` | descriptive S₀ variance fraction | [0, 1] | (minimal tree) |
| `f_t2star` | `compute_te_variance` | weighted-avg partial F (T₂\*) | ≥ 0 | no (diagnostic) |
| `f_s0` | `compute_te_variance` | weighted-avg partial F (S₀) | ≥ 0 | no (diagnostic) |
| `r2_full` | `compute_te_variance` | full-model R² (fit quality) | ≤ 1 | **yes** (`< 0.2` → reject) |
| `kappa_star_perm` | `compute_te_variance_permutation` | T₂\* variance fraction (same as `kappa_star`) | [0, 1] | **yes** (tagging) |
| `rho_star_perm` | `compute_te_variance_permutation` | S₀ variance fraction | [0, 1] | **yes** (effect-size floor in S₀ gate: `> 0.6`) |
| `p_t2` | `compute_te_variance_permutation` | permutation p, T₂\* spatial specificity | (0, 1] | **yes** (`< 0.05`, tagging) |
| `p_s0` | `compute_te_variance_permutation` | permutation p, S₀ spatial specificity | (0, 1] | **yes** (`< 0.05`, tagging) |
| `p_s0_gt_t2` | `compute_te_variance_permutation` | permutation p, S₀ > T₂\* paired contrast (Rademacher null) | (0, 1] | **yes** (`< 0.05` AND `rho_star_perm > 0.6` → **reject**) |
| `slice_banding` | spatial artifact screening | max(bandR2 × bandMB) over axes | [0, 1] | **yes** (`> 0.10` → **reject**) |
| `spike` | temporal artifact screening | Fisher excess kurtosis of detrended time series | [0, ∞) | **yes** (`> 15` → **reject**) |

`kappa_star` / `rho_star` are computed quickly (no permutations). The five `*_perm` /
`p_t2` / `p_s0` / `p_s0_gt_t2` columns all come out of a single
`compute_te_variance_permutation` call (one 1000-permutation loop computes all three
null distributions), which is why `tedana` now threads `n_threads` all the way down
into the metric calculation. The `permutation` tree rejects on four gates: the
`p_s0_gt_t2 < 0.05 AND rho_star_perm > 0.6` pair for S₀-dominance, `r2_full < 0.2`
for poor model fit, `slice_banding > 0.10` for spatial artifacts, and `spike > 15` for
transient temporal artifacts. The remaining echo-model columns (`kappa_star_perm`,
`p_t2`, `p_s0`) drive the descriptive accept-side tags.

## 12. Plumbing changes that make these possible

A few supporting changes were needed and are worth noting:

- **`map echo betas`** (the unstandardized per-echo ICA betas, `Y` in §3) is now
  computed whenever any of the new metrics is requested — previously it was only
  produced in `verbose` mode. The new metrics depend on it.
- **The T₂\* map is passed into the metric calculation.** The bases in §2 need
  voxel-wise T₂\*, so `generate_metrics` (and `tedpca`) now receive `t2smap`.
  Volume-wise (4D) maps are supported and averaged over time. No S₀ map is needed:
  within a voxel, S₀ only rescales φ_T₂\*, and rescaling a regressor doesn't change
  any of the fitted sums of squares, so φ_T₂\* is computed without it.
- The classic `minimal` decision tree now also lists `kappa_star` and `rho_star` as
  necessary metrics, so they are available there too.

---

### One-paragraph takeaway

This branch reframes TE-dependence from an unbounded, global, parametric F-statistic
(`kappa`/`rho`) into a **bounded variance decomposition** built on physically correct,
voxel-local basis functions (`kappa_star`/`rho_star`), plus a **model-fit check**
(`r2_full`), **permutation tests of spatial specificity** (`p_t2`/`p_s0`), a
**paired S₀-vs-T₂\* contrast** (`p_s0_gt_t2`) for noise rejection, and two new
**orthogonal artifact metrics** (`slice_banding`, `spike`) that detect noise signatures
entirely outside the echo-dependence model. The descriptive fractions are well-behaved
and carry information related to but distinct from classic `kappa` (r ≈ 0.73). The
permutation p-values initially looked degenerate on the example dataset, but that turned
out to be a **units bug** — millisecond-scale T₂\* validity thresholds rejecting
tedana's seconds-scale T₂\* values — not a flaw in the statistics. With the thresholds
corrected to seconds and the workflow re-run, the permutation test discriminates cleanly
(126/133 components at `p_t2 < 0.05`). The `p_s0_gt_t2` statistic was also
recalibrated: the original spatial-permutation null carried a basis-shape bias that
produced 34 false rejections; the replacement Rademacher sign-flip null is zero-centered
by construction and flags exactly **12** genuinely S₀-dominant components with **zero**
false rejections. The `permutation` tree rejects on four gates — S₀-dominance (with an
effect-size floor `rho_star_perm > 0.6`), poor model fit, slice banding, and transient
spike — retaining **115** of 133 components and **68.0%** of the variance. The standing
caution is unchanged: always confirm some components reach `p < 0.05` before relying on
the tree's finer T₂\*/S₀ distinctions.
