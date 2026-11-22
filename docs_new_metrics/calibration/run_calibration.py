"""Calibration report for the current and proposed TE-dependence tests.

Usage::

    python run_calibration.py OUTPUT_DIR [--n-datasets N] [--n-boot N] [--seed S]

The proposed tests are conditional on the mixing matrix, the weights, and the T2*
map (see ``sim.bootstrap_tests``), so their target is the *conditional truth*: the
estimand evaluated on the true betas with the observed weights. The primary
calibration measure is the coverage of that truth by the 95% interval. Rejection
rates are also reported:

- Q1, two-sided test of D = 0. In null conditions the true contrast is exactly zero
  with the true-beta weights, so the conditional truth is close to, but not exactly,
  zero.
- Q2, one-sided test of Delta > 0, counted only among components whose conditional
  truth is Delta <= 0 (false positives), or > 0 (power).

Every rate is given with a 95% Clopper-Pearson interval. Components from the same
simulated dataset share a T2* map and noise, so these intervals are somewhat too
narrow.
"""

import argparse
import logging
import os.path as op
from dataclasses import replace

import numpy as np
import pandas as pd
import sim
from scipy import stats

from tedana.metrics import dependence

Z = {0.05: stats.norm.isf(0.025), 0.01: stats.norm.isf(0.005)}
Z1 = {0.05: stats.norm.isf(0.05), 0.01: stats.norm.isf(0.01)}

BASE = sim.Condition(name="white")
NOISY = dict(spatial_sigma=1.5, echo_sd_growth=1.5, echo_corr=0.3)
CONDITIONS = [
    BASE,
    replace(BASE, name="smooth", spatial_sigma=1.5),
    replace(BASE, name="smooth+echo", **NOISY),
    replace(BASE, name="smooth+echo+AR0.4", temporal_ar=0.4, **NOISY),
    replace(BASE, name="3 echoes", n_echos=3, **NOISY),
    replace(BASE, name="short scan (T=100)", n_vols=100, **NOISY),
    replace(BASE, name="tissue confound", tissue=True, q2_profile="shared_tissue", **NOISY),
    replace(BASE, name="power", q2_profile="local", q1_null=False, **NOISY),
    replace(
        BASE,
        name="power, tissue map",
        tissue=True,
        q2_profile="local",
        q1_null=False,
        **NOISY,
    ),
]


def rate_ci(hits):
    """Return 'rate [lo, hi]' with a 95% Clopper-Pearson interval."""
    hits = np.asarray(hits, dtype=bool)
    n, k = len(hits), int(hits.sum())
    if n == 0:
        return "n/a"

    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}] (n={n})"


def run_condition(cond, n_datasets, n_boot, rng):
    """Return a DataFrame with one row per simulated component."""
    rows = []
    for _ in range(n_datasets):
        ds = sim.simulate(cond, rng)
        tes, mask, t2s_map = ds["tes"], ds["mask"], ds["t2s_map"]
        controls = {
            "smooth": sim.control_map(t2s_map, mask),
            "tissue": sim.control_map(t2s_map, mask, ds["tissue_labels"]),
        }
        res = sim.bootstrap_tests(ds["data"], ds["mixing"], t2s_map, controls, tes, rng, n_boot)
        truth = sim.conditional_truth(ds["betas"], res["weights"], t2s_map, controls, tes)

        # Current implementation and the surrogate-map baseline, on the same inputs.
        betas, _, _, _ = sim.fit_full_model(ds["data"], ds["mixing"])
        n_vox = betas.shape[0]
        _, _, p_t2, p_s0, p_s0_gt_t2 = dependence.compute_te_variance_permutation(
            echowise_pes=betas,
            tes=tes,
            t2s_hat=t2s_map,
            adaptive_mask=np.full(n_vox, len(tes)),
            spatial_weights=res["weights"],
            n_perm=n_boot,
            n_threads=1,
            seed=int(rng.integers(1e9)),
        )
        p_surr = sim.surrogate_test(betas, res["weights"], t2s_map, mask, tes, rng, n_boot)

        for c in range(betas.shape[2]):
            row = {
                "cur_p_s0_gt_t2": p_s0_gt_t2[c],
                "cur_p_t2": p_t2[c],
                "cur_p_s0": p_s0[c],
                "surr_p": p_surr[c],
                "d": res["d"][c],
                "d_se": res["d_se"][c],
                "d_lo": res["d_lo"][c],
                "d_hi": res["d_hi"][c],
                "d_analytic": res["d_analytic"][c],
                "d_true": truth["d"][c],
                "frac_t2": res["frac_t2"][c],
                "frac_se": res["frac_se"][c],
                "frac_true": truth["frac_t2"][c],
            }
            for name in controls:
                row[f"delta_{name}"] = res[f"delta_{name}"][c]
                row[f"delta_{name}_se"] = res[f"delta_{name}_se"][c]
                row[f"delta_{name}_true"] = truth[f"delta_{name}"][c]

            rows.append(row)

    return pd.DataFrame(rows)


def summarize(name, df):
    """Return one summary row (strings with intervals)."""
    out = {"condition": name}
    err = df["d"] - df["d_true"]
    out["Q1 coverage, normal (target .95)"] = rate_ci(np.abs(err) <= Z[0.05] * df["d_se"])
    out["Q1 coverage, basic bootstrap"] = rate_ci(
        (df["d_lo"] <= df["d_true"]) & (df["d_true"] <= df["d_hi"])
    )
    out["Q1 coverage, analytic same-time correction"] = rate_ci(
        np.abs(df["d_analytic"] - df["d_true"]) <= Z[0.05] * df["d_se"]
    )
    for alpha in (0.05, 0.01):
        out[f"Q1 proposed reject D=0, a={alpha}"] = rate_ci(
            np.abs(df["d"] / df["d_se"]) > Z[alpha]
        )
        out[f"Q1 current p_s0_gt_t2 <= {alpha}"] = rate_ci(df["cur_p_s0_gt_t2"] <= alpha)

    defined = df["frac_t2"].notna()
    out["Q1 Shapley fraction defined"] = rate_ci(defined)
    sub = df[defined]
    out["Q1 Shapley fraction coverage"] = rate_ci(
        np.abs(sub["frac_t2"] - sub["frac_true"]) <= Z[0.05] * sub["frac_se"]
    )

    for control in ("smooth", "tissue"):
        est, se = df[f"delta_{control}"], df[f"delta_{control}_se"]
        true = df[f"delta_{control}_true"]
        out[f"Q2 {control} control, coverage"] = rate_ci(np.abs(est - true) <= Z[0.05] * se)
        for alpha in (0.05, 0.01):
            reject = est / se > Z1[alpha]
            out[f"Q2 {control} control, FP (true<=0), a={alpha}"] = rate_ci(reject[true <= 0])
            out[f"Q2 {control} control, power (true>0), a={alpha}"] = rate_ci(reject[true > 0])

    for alpha in (0.05, 0.01):
        out[f"Q2 current p_t2 <= {alpha}"] = rate_ci(df["cur_p_t2"] <= alpha)
        out[f"Q2 current p_s0 <= {alpha}"] = rate_ci(df["cur_p_s0"] <= alpha)
        out[f"Q2 Fourier surrogate <= {alpha}"] = rate_ci(df["surr_p"] <= alpha)

    return out


def main():
    """Run every condition and write the summary and per-component tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir")
    parser.add_argument("--n-datasets", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    summaries, details = [], []
    for cond in CONDITIONS:
        print(f"Running {cond.name} ...", flush=True)
        df = run_condition(cond, args.n_datasets, args.n_boot, rng)
        df.insert(0, "condition", cond.name)
        details.append(df)
        summaries.append(summarize(cond.name, df))

    summary = pd.DataFrame(summaries).set_index("condition").T
    pd.concat(details).to_csv(op.join(args.out_dir, "calibration_details.tsv"), sep="\t")
    summary.to_csv(op.join(args.out_dir, "calibration_summary.tsv"), sep="\t")
    for cond in summary.columns:
        print(f"\n== {cond}")
        print(summary[cond].to_string())


if __name__ == "__main__":
    main()
