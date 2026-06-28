# The `permutation` decision tree

This document explains the `permutation` decision tree added in the `improve-f-maps`
branch (`tedana/resources/decision_trees/permutation.json`). It is a companion to
[`new_metrics.md`](new_metrics.md), which defines the metrics this tree consumes —
read that first if `kappa_star_perm`, `p_t2`, `p_s0`, or `r2_full` are unfamiliar.

The intended reader is someone who has run `tedana` and seen the accept/reject
output, but hasn't looked closely at how a decision tree turns metrics into labels.

---

## 1. How a `tedana` decision tree works (30-second version)

A decision tree is an **ordered list of nodes**. Every component starts
`unclassified`. Each node looks at a subset of components (`decide_comps`), applies a
rule, and may change a component's label. Labels can be intermediate
(`provisionalaccept`, `provisionalreject`) before being finalized to `accepted` or
`rejected`. Nodes also attach human-readable **tags** explaining *why* a component
was classified.

Two ideas matter for reading the tree below:

- **Order is everything.** Once a component is moved out of `unclassified`, later
  nodes that only look at `unclassified` components skip it. So an early node can
  "claim" a component before a later node ever sees it.
- A node with `if_true: rejected, if_false: nochange` only *acts* on the components
  matching its rule; everything else falls through unchanged.

The `permutation` tree differs from the standard `tedana` trees by classifying on the
new **permutation-based** and **variance-fraction** metrics rather than on
elbow-thresholded `kappa`/`rho`.

---

## 2. The tree at a glance

![Permutation decision tree flowchart](figures/fig_tree_flowchart.png)

*(Note: the figure above reflects an earlier two-gate version of the tree. The current
tree has four rejection gates as described below; an updated figure is pending.)*

This tree is **noise-rejection oriented**: it tries to throw out clear noise and keep
everything else, rather than trying to confirm BOLD. There are **four rejection gates**;
every other node accepts (and merely tags). Reading top to bottom:

1. Reject components that are **significantly more S₀ than T₂\*** — the recalibrated
   paired contrast `p_s0_gt_t2 < 0.05` **AND** the effect-size floor
   `rho_star_perm > 0.6` (tag: `S0-dominant`).
2. Reject components the **model can't fit** (`r2_full < 0.2`; tag: `Poor model fit`).
3. Reject components with **spatial slice-banding** (`slice_banding > 0.10`; tag:
   `Slice-banding artifact`).
4. Reject components with a **transient temporal spike** (`spike > 15`; tag:
   `Transient spike`).
5. Accept everything else, attaching a descriptive tag: `Non-specific TE pattern`,
   `T2*-aligned (strong)`, **`Mixed T2*/S0`**, `T2*-aligned (moderate)`, or
   `Likely BOLD`.

The headline design choice: **mixed components — those significant for both the T₂\*
and S₀ bases — are accepted**, on the principle that a mixture of BOLD and non-BOLD
signal is generally worth keeping. The only things rejected are components with a
clearly S₀-dominant echo structure, a poor model fit, spatial slice-banding, or a
transient spike.

The classification *tags* the tree can emit are: `S0-dominant`, `Poor model fit`,
`Slice-banding artifact`, `Transient spike`, `Non-specific TE pattern`,
`T2*-aligned (strong)`, `T2*-aligned (moderate)`, `Mixed T2*/S0`, and `Likely BOLD`.
(There are no provisional classifications — every node resolves directly to accepted or
rejected.)

---

## 3. Node-by-node logic

Below, each node lists its rule, the reasoning, and a short critique. Node numbers
follow the order in the file. **Nodes 2–5 can reject**; Nodes 6–10 all accept and
differ only in the tag they attach.

### Node 1 — initialize
`manual_classify: all → unclassified`, clearing any prior tags. Standard setup so the
tree starts from a clean slate.

### Node 2 — reject significantly S₀-dominant components
**Rule (on all):** `p_s0_gt_t2 < 0.05` **AND** `rho_star_perm > 0.6` → **reject**,
tag **`S0-dominant`**.

**Logic:** `p_s0_gt_t2` is a one-sided permutation p-value for the paired contrast
`SS_S0 − SS_T2*` (see `new_metrics.md` §7). A low value means the component's
echo-wise structure is significantly *better* explained by local S₀ sensitivity than by
local T₂\* sensitivity — consistent with S₀-driven noise (respiration, cardiac
pulsation, inflow). The `rho_star_perm > 0.6` floor is an effect-size guard: it
prevents balanced or mixed components from being rejected even if the test is nominally
significant.

**Critique:** the gate uses the **recalibrated** `p_s0_gt_t2` (Rademacher sign-flip
null; see `new_metrics.md` §7). The original spatial-permutation null carried a
basis-shape bias — `φ_S0` generically fits structured echo data better than `φ_T2*`,
so the null drifted positive even for T₂\*-dominant components, causing 34 false
rejections (19.3% of variance). The sign-flip null is zero-centered by construction:
a T₂\*-dominant component (`D < 0`) cannot produce a small p-value. On the example
run, this combined criterion rejects exactly 4 clearly S₀-dominant components. Note
that ICA_003 (`rho_star = 0.543`, just below the 0.6 floor) is not flagged here;
it is caught by Nodes 4 and/or 5 instead — illustrating that artifact signatures
outside the echo-dependence model require their own metrics.

### Node 3 — reject poorly-fit components
**Rule (on `unclassified`):** `r2_full < 0.2` → **reject**, tag **`Poor model fit`**.

**Logic:** if the linearized monoexponential model explains less than 20% of the
echo-wise variance, the whole T₂\*/S₀ decomposition — and every p-value derived from it
— is untrustworthy. Better to drop these than classify them on meaningless numbers.

**Critique:** sound, and genuinely effective: because Node 2 only removes 4
clearly-S₀ components (rather than sweeping up large swathes), this node gets to act
on the components that truly fail the model-fit check.

### Node 4 — reject spatial slice-banding artifacts
**Rule (on `unclassified`):** `slice_banding > 0.10` → **reject**, tag
**`Slice-banding artifact`**.

**Logic:** `slice_banding` measures how much of a component's spatial weight map has
the periodic, high-spatial-frequency structure characteristic of multiband (SMS)
slice-leakage (see `new_metrics.md` §9). This check is orthogonal to all
echo-dependence metrics: a component can have perfectly legitimate T₂\*-shaped echoes
*and* a banded weight map. Real signal scores ≈ 0.001; confirmed artifacts reach
0.10–0.15. On the example run, ICA_117 (0.154), ICA_003 (0.117), and ICA_015 (0.109)
all exceed the threshold.

### Node 5 — reject transient spike artifacts
**Rule (on `unclassified`):** `spike > 15` → **reject**, tag **`Transient spike`**.

**Logic:** `spike` is the Fisher excess kurtosis of the linearly detrended mixing time
series (see `new_metrics.md` §10). Components dominated by isolated transient events
have heavy-tailed distributions; smooth or oscillatory signals stay close to Gaussian.
Like slice banding, a spike artifact can appear in T₂\*-leaning components, so no
additional S₀ guard is applied. On the example run, 8 human-labelled spike-noise
components score 19–205 (ICA_078 = 205, ICA_036 = 90, ICA_039 = 58, ICA_003 = 45,
ICA_075 = 44, ICA_070 = 40, ICA_056 = 35, ICA_009 = 19); the next-highest is 13.5,
providing a clear gap at the 15 threshold.

### Node 6 — accept components with no TE-specificity
**Rule (on `unclassified`):** `p_t2 > 0.05` **AND** `p_s0 > 0.05` → **accept**, tag
**`Non-specific TE pattern`**.

**Logic:** a component aligned with *neither* local T₂\* nor local S₀ isn't behaving
like a structured physiological signal, and (having survived Nodes 2–5) it has no
detectable artifact signature, so it is retained and tagged.

### Node 7 — accept strong, specific T₂\* components
**Rule (on `unclassified`):** `kappa_star_perm > 0.8` **AND** `p_t2 < 0.05` →
**accept**, tag **`T2*-aligned (strong)`**.

**Logic:** the best BOLD candidates — overwhelmingly T₂\* by variance fraction and
spatially specific. Accepted and labelled.

### Node 8 — accept "mixed" components
**Rule (on `unclassified`):** `p_t2 < 0.05` **AND** `p_s0 < 0.05` → **accept**, tag
**`Mixed T2*/S0`**.

**Logic:** components significantly aligned with **both** bases. This tree **accepts**
them, because a mixture of BOLD and non-BOLD signal is generally worth keeping (Nodes
2–5 have already removed clear noise). This is the single most consequential
behavioural change versus earlier tree designs.

**Critique:** node ordering still matters for *labelling* (not for the accept/reject
decision, since everything from here down is accepted). Node 7 skims off the strongly
T₂\* components first, so a `Mixed` tag here means "significant on both bases, but not
in the strong-T₂\* group."

### Node 9 — accept moderate, specific T₂\* components
**Rule (on `unclassified`):** `kappa_star_perm > 0.5` **AND** `p_t2 < 0.05` →
**accept**, tag **`T2*-aligned (moderate)`**.

**Logic:** the weaker sibling of Node 7 — majority-T₂\* and spatially specific, but
not dominant. By this point the mixed (both-significant) components have been peeled
off by Node 8, so a significant `p_t2` here reflects clean T₂\*-only specificity.

### Node 10 — accept the leftovers
**Rule:** `manual_classify` of remaining `unclassified` → **accept**, tag
**`Likely BOLD`**.

**Logic:** anything that reached the end is, by construction, neither significantly
S₀-dominant nor poorly fit nor artifact-flagged, so it is retained.

---

## 4. What actually happened on the example run

This section reflects an actual `tedana` run of the current tree on `ds006185` /
`sub-20188` (133 ICA components, classified end-to-end with `--tree permutation`).

The permutation p-values are all informative — 12/133 reach `p_s0_gt_t2 < 0.05` (with
`rho_star_perm > 0.6`), 126/133 reach `p_t2 < 0.05`, and 98/133 reach `p_s0 < 0.05`.
Tracing the components through the four rejection gates:

| Node | Rule | Outcome | n |
|------|------|---------|---|
| 2 | `p_s0_gt_t2 < 0.05` AND `rho_star_perm > 0.6` → **reject** | `S0-dominant` | **4** |
| 3 | `r2_full < 0.2` → **reject** | `Poor model fit` | — |
| 4 | `slice_banding > 0.10` → **reject** | `Slice-banding artifact` | — |
| 5 | `spike > 15` → **reject** | `Transient spike` | — |
| 6 | both `p > 0.05` → accept | `Non-specific TE pattern` | — |
| 7 | `kappa* > 0.8` & `p_t2 < 0.05` → accept | `T2*-aligned (strong)` | — |
| 8 | `p_t2 < 0.05` & `p_s0 < 0.05` → accept | `Mixed T2*/S0` | — |
| 9 | `kappa* > 0.5` & `p_t2 < 0.05` → accept | `T2*-aligned (moderate)` | — |
| 10 | remaining → accept | `Likely BOLD` | — |

The final tally is **17 rejected, 116 accepted, retaining 69.7% of the variance**. All
four rejection gates contribute to the 17 rejections; Node 2 accounts for 4, and Nodes
3–5 together account for the remaining 13. Named examples: ICA_117 (slice_banding =
0.154) and ICA_015 (0.109) are caught by the slice-banding gate; ICA_003 (spike = 45),
ICA_070 (40), ICA_075 (44), ICA_009 (19), and several others with scores up to 205 are
caught by the spike gate. Note that ICA_003 has both spike (45) and slice-banding (0.117)
signatures — whichever gate fires first catches it — illustrating the principle from
`new_metrics.md` §8: some artifacts are invisible to every echo-dependence metric yet
are unambiguously identified by orthogonal spatial or temporal screens.

| Outcome | Tag | n |
|---|---|---|
| **Rejected** | `S0-dominant` | **4** |
| **Rejected** | `Poor model fit`, `Slice-banding artifact`, `Transient spike` | **13** |
| **Accepted** | (all accept categories) | **116** |

Things worth flagging:

- **Mixed components are retained.** Components significant on both T₂\* and S₀ bases
  survive: they are not flagged by the recalibrated `p_s0_gt_t2` (which requires the
  S₀ fraction to be *clearly dominant*, not merely above 0.5), and they carry no
  artifact signature. This retains substantial signal that older trees discarded.
- **The accepted set carries 69.7% of the variance**, far more than tree designs that
  rejected mixed components. The four-gate tree is noise-targeted rather than BOLD-confirmatory.
- **The recalibrated S₀ gate rejects only 4 components**, compared to 53 under the old
  spatial-permutation null (34 of which were false rejections of T₂\*-dominant
  components worth keeping). The sign-flip null's zero-centering eliminates this bias.

> **Historical note.** An earlier run of an earlier version of this tree produced
> degenerate p-values (`p_t2 ∈ {0.498, 1.0}`, none `< 0.05`) because of a
> millisecond-vs-seconds units bug in the metric (the T₂\* validity thresholds filtered
> out every seconds-scale voxel; see `new_metrics.md` §6). With that fixed, the
> permutation tests discriminate normally. The durable lesson: **before trusting this
> tree, confirm that some components reach `p_s0_gt_t2 < 0.05` (and `p_t2 < 0.05`)**; if
> none do, the metric is not doing its job.

---

## 5. Comparison with the standard trees

| | `kundu` / `meica` (classic) | `minimal` | `permutation` |
|---|---|---|---|
| Primary metrics | `kappa`, `rho` (+ many derived) | `kappa`, `rho`, dice/F counts | `kappa_star_perm`, `p_t2`, `p_s0`, `p_s0_gt_t2`, `r2_full`, `slice_banding`, `spike` |
| Thresholding | adaptive elbows across components | fixed thresholds | fixed thresholds + permutation inference |
| Spatial-specificity test | no | no | **yes** (`p_t2` / `p_s0`) |
| S₀-vs-T₂\* contrast test | no | no | **yes** (`p_s0_gt_t2 < 0.05` AND `rho_star_perm > 0.6`) |
| Model-fit gate | no | no | **yes** (`r2_full < 0.2`) |
| Spatial artifact gate | no | no | **yes** (`slice_banding > 0.10`) |
| Temporal artifact gate | no | no | **yes** (`spike > 15`) |
| Orientation | rank vs. other components | thresholds | **reject noise, retain the rest** |

The `permutation` tree is the most principled in intent — it *tests* whether a
component is S₀-dominated rather than ranking components against each other, and
screens for artifact signatures outside the echo-dependence model entirely — but it is
also the most dependent on the T₂\*/S₀ maps being correct and on the metrics receiving
them in the expected units. On the real run it rejects 17 components and retains 116
(69.7% of variance), including all mixed-BOLD components. That makes it **less
aggressive** than most trees — deliberately, since its stated goal is to remove clear
noise and keep mixtures.

---

### One-paragraph takeaway

The `permutation` tree has four rejection gates: a component is dropped if it is
significantly *more* S₀- than T₂\*-weighted with a clear effect-size
(`p_s0_gt_t2 < 0.05` AND `rho_star_perm > 0.6`), if the monoexponential model fits its
echoes poorly (`r2_full < 0.2`), if its weight map shows spatial slice banding
(`slice_banding > 0.10`), or if its time series contains a transient spike (`spike > 15`).
Everything else is accepted and given a descriptive tag (strong/moderate T₂\*-aligned,
mixed, non-specific, or likely-BOLD). This makes it a **noise-rejection** tree rather
than a BOLD-confirmation one: on the example run it keeps 116/133 components and 69.7%
of the variance, removing only the 17 that are statistically noise by one or more of
those four criteria. The whole thing hinges on the permutation p-values being
informative, so the durable habit is to check that some components actually reach
`p_s0_gt_t2 < 0.05` before trusting the result.
