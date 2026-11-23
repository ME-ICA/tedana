"""Calibration report for the current and proposed TE-dependence tests.

Usage::

    python run_calibration.py OUTPUT_DIR [--n-datasets N] [--n-boot N] [--seed S]
        [--resample {block,wild,sieve,sieve_pc}] [--ar-order P] [--ar-pool]
        [--studentized] [--conditions NAME ...]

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
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import sim
from scipy import stats

from tedana.metrics import dependence

Z = {0.05: stats.norm.isf(0.025), 0.01: stats.norm.isf(0.005)}
Z1 = {0.05: stats.norm.isf(0.05), 0.01: stats.norm.isf(0.01)}
T_INDEX = {level: i for i, level in enumerate(sim.T_LEVELS)}

BASE = sim.Condition(name="white")
NOISY = dict(spatial_sigma=1.5, echo_sd_growth=1.5, echo_corr=0.3)
CONDITIONS = [
    BASE,
    replace(BASE, name="smooth", spatial_sigma=1.5),
    replace(BASE, name="smooth+echo", **NOISY),
    replace(BASE, name="smooth+echo+AR0.4", temporal_ar=0.4, **NOISY),
    replace(BASE, name="smooth+echo+AR0.7", temporal_ar=0.7, **NOISY),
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
    # Q2 boundary nulls: every component's true gain is exactly 0 (against the
    # smooth control map, or the tissue control map when ``tissue``), so the
    # one-sided rejection rate over all components is the test's size.
    replace(BASE, name="Q2 boundary", q2_profile="boundary", q1_null=False, **NOISY),
    replace(
        BASE,
        name="Q2 boundary, AR0.4",
        q2_profile="boundary",
        q1_null=False,
        temporal_ar=0.4,
        **NOISY,
    ),
    replace(
        BASE,
        name="Q2 boundary, T=100",
        q2_profile="boundary",
        q1_null=False,
        n_vols=100,
        **NOISY,
    ),
    replace(
        BASE,
        name="Q2 boundary, tissue map",
        q2_profile="boundary",
        q1_null=False,
        tissue=True,
        **NOISY,
    ),
]

# Zero-signal nulls: every true beta is zero, as in the real-data residual null.
CONDITIONS += [
    replace(BASE, name="zero signal", zero_signal=True, temporal_ar=0.4, **NOISY),
    replace(
        BASE,
        name="zero signal, T=100",
        zero_signal=True,
        temporal_ar=0.4,
        n_vols=100,
        **NOISY,
    ),
]

# Echo schedules and run lengths of the real-data validation sets. The default
# schedule (``sim.TES``) is PAFIN's.
SCHEDULES = {
    "DIVA": dict(n_echos=4, tes=(0.0118, 0.0280, 0.0443, 0.0605), n_vols=300),
    "motor": dict(n_echos=5, tes=(0.0108, 0.0280, 0.0453, 0.0625, 0.0797), n_vols=210),
}
for _label, _sched in SCHEDULES.items():
    CONDITIONS += [
        replace(BASE, name=f"{_label} TEs, null", temporal_ar=0.4, **NOISY, **_sched),
        replace(
            BASE,
            name=f"{_label} TEs, Q2 boundary",
            q2_profile="boundary",
            q1_null=False,
            temporal_ar=0.4,
            **NOISY,
            **_sched,
        ),
        replace(
            BASE,
            name=f"{_label} TEs, power",
            q2_profile="local",
            q1_null=False,
            temporal_ar=0.4,
            **NOISY,
            **_sched,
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


def run_condition(cond, n_datasets, n_boot, rng, **boot_kw):
    """Return a DataFrame with one row per simulated component.

    ``boot_kw`` is passed to ``sim.bootstrap_tests``.
    """
    rows = []
    for i_ds in range(n_datasets):
        ds = sim.simulate(cond, rng)
        tes, mask, t2s_map = ds["tes"], ds["mask"], ds["t2s_map"]
        controls = {
            "smooth": sim.control_map(t2s_map, mask),
            "tissue": sim.control_map(t2s_map, mask, ds["tissue_labels"]),
        }
        res = sim.bootstrap_tests(
            ds["data"],
            ds["mixing"],
            t2s_map,
            controls,
            tes,
            rng,
            n_boot,
            **boot_kw,
        )
        truth = sim.conditional_truth(ds["betas"], res["weights"], t2s_map, controls, tes)
        studentized = "d_se_t" in res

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
                "d_se_raw": res["d_se_raw"][c],
                "d_lo": res["d_lo"][c],
                "d_hi": res["d_hi"][c],
                "d_analytic": res["d_analytic"][c],
                "d_true": truth["d"][c],
                "frac_t2": res["frac_t2"][c],
                "frac_se": res["frac_se"][c],
                "frac_true": truth["frac_t2"][c],
            }
            if studentized:
                row["d_se_t"] = res["d_se_t"][c]
                for level in (0.005, 0.025, 0.975, 0.995):
                    row[f"d_t{level}"] = res["d_t_q"][T_INDEX[level], c]

            for name in controls:
                key = f"delta_{name}"
                row[key] = res[key][c]
                row[f"{key}_se"] = res[f"{key}_se"][c]
                row[f"{key}_se_raw"] = res[f"{key}_se_raw"][c]
                row[f"{key}_true"] = truth[key][c]
                if studentized:
                    row[f"{key}_se_t"] = res[f"{key}_se_t"][c]
                    for level in (0.95, 0.99):
                        row[f"{key}_t{level}"] = res[f"{key}_t_q"][T_INDEX[level], c]

            rows.append(row)

        if (i_ds + 1) % 10 == 0:
            print(f"  {i_ds + 1}/{n_datasets} datasets", flush=True)

    return pd.DataFrame(rows)


def summarize(name, df):
    """Return one summary row (strings with intervals)."""
    out = {"condition": name}
    err = df["d"] - df["d_true"]
    out["Q1 SD of z (target 1)"] = f"{np.std(err / df['d_se']):.3f}"
    out["Q1 SD of z, raw SE"] = f"{np.std(err / df['d_se_raw']):.3f}"
    out["Q1 mean of z"] = f"{np.mean(err / df['d_se']):+.3f}"
    out["Q1 coverage, normal (target .95)"] = rate_ci(np.abs(err) <= Z[0.05] * df["d_se"])
    out["Q1 coverage, basic bootstrap"] = rate_ci(
        (df["d_lo"] <= df["d_true"]) & (df["d_true"] <= df["d_hi"])
    )
    out["Q1 coverage, analytic same-time correction"] = rate_ci(
        np.abs(df["d_analytic"] - df["d_true"]) <= Z[0.05] * df["d_se"]
    )
    studentized = "d_se_t" in df
    if studentized:
        t_err = (df["d"] - df["d_true"]) / df["d_se_t"]
        out["Q1 coverage, studentized"] = rate_ci(
            (df["d_t0.025"] <= t_err) & (t_err <= df["d_t0.975"])
        )
        t_obs = df["d"] / df["d_se_t"]
        for alpha, lo, hi in ((0.05, "d_t0.025", "d_t0.975"), (0.01, "d_t0.005", "d_t0.995")):
            out[f"Q1 studentized reject D=0, a={alpha}"] = rate_ci(
                (t_obs < df[lo]) | (t_obs > df[hi])
            )

    for alpha in (0.05, 0.01):
        out[f"Q1 raw-SE reject D=0, a={alpha}"] = rate_ci(
            np.abs(df["d"] / df["d_se_raw"]) > Z[alpha]
        )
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
        se_raw = df[f"delta_{control}_se_raw"]
        out[f"Q2 {control} control, SD of z"] = f"{np.std((est - true) / se):.3f}"
        out[f"Q2 {control} control, SD of z, raw SE"] = f"{np.std((est - true) / se_raw):.3f}"
        out[f"Q2 {control} control, coverage"] = rate_ci(np.abs(est - true) <= Z[0.05] * se)
        for alpha in (0.05, 0.01):
            reject = est / se > Z1[alpha]
            out[f"Q2 {control} control, reject (all), a={alpha}"] = rate_ci(reject)
            out[f"Q2 {control} control, raw-SE reject (all), a={alpha}"] = rate_ci(
                est / se_raw > Z1[alpha]
            )
            if studentized:
                t_obs = est / df[f"delta_{control}_se_t"]
                reject_t = t_obs > df[f"delta_{control}_t{1 - alpha:.2f}"]
                out[f"Q2 {control} control, studentized reject (all), a={alpha}"] = rate_ci(
                    reject_t
                )
                out[f"Q2 {control} control, studentized FP (true<=0), a={alpha}"] = rate_ci(
                    reject_t[true <= 0]
                )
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
    parser.add_argument(
        "--resample",
        default="sieve_pc",
        choices=["block", "wild", "sieve", "sieve_pc"],
    )
    parser.add_argument("--ar-order", type=int, default=2)
    parser.add_argument(
        "--ar-pool",
        action="store_true",
        help="Pool AR coefficients over voxels within each echo (sieve_pc only).",
    )
    parser.add_argument(
        "--studentized",
        action="store_true",
        help="Also report studentized (bootstrap-t) coverage and rejection rates.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Names of the conditions to run (default: all).",
    )
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    conditions = CONDITIONS
    if args.conditions is not None:
        conditions = [c for c in CONDITIONS if c.name in args.conditions]

    summaries, details = [], []
    for cond in conditions:
        print(f"Running {cond.name} ...", flush=True)
        t0 = time.perf_counter()
        df = run_condition(
            cond,
            args.n_datasets,
            args.n_boot,
            rng,
            resample=args.resample,
            ar_order=args.ar_order,
            ar_pool=args.ar_pool,
            studentized=args.studentized,
        )
        print(f"  done in {time.perf_counter() - t0:.0f} s", flush=True)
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
