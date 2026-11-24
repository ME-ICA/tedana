"""V1: simulator calibration of the cross-fitted, kappa/rho-form Q1 contrast.

Usage::

    python run_v1.py OUTPUT_DIR [--n-boot N] [--seed S] [--target-comps K]
        [--conditions NAME ...] [--summarize-only] [--diagnostic] [--ar-pool]

Each condition is simulated with ``sim.simulate``, and Q1 is tested with
``sim.bootstrap_tests`` using the kappa/rho-form weights (``sim.omega_weights``),
cross-fitting with a 5-volume gap, and the AR-sieve wild bootstrap. The target
is the conditional truth: the estimands on the true betas with the observed
(cross-fitted) weights. See "Design: a calibrated, normalized Q1" in
``docs_new_metrics/calibrated_null_plan.md`` for the pass criteria:

- coverage of the conditional truth by the 95% normal interval >= 0.93 for
  D_omega, and by the Fieller interval for delta among gated components;
- SD of z = (estimate - truth) / SE between 0.9 and 1.1;
- power reported per effect size (``q1_ratio``), >= 0.8 at the largest.

The dof sweep (residual dof per half 10-100, at AR 0.4 and 0.7) sets d_min, the
smallest swept dof at which coverage and SD(z) pass at both AR levels.

Intervals are 95% percentile intervals from a bootstrap over simulated datasets
(components in a dataset share noise and a T2* map).
"""

import argparse
import logging
import math
import os.path as op
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import sim
from scipy import stats

Z95 = stats.norm.isf(0.025)
NOISY = dict(spatial_sigma=1.5, echo_sd_growth=1.5, echo_corr=0.3)
# Avoid condition names that pandas reads back as missing (e.g., "null").
BASE = sim.Condition(name="Q1 null", temporal_ar=0.4, **NOISY)
DIVA_TES = (0.0118, 0.0280, 0.0443, 0.0605)

CONDITIONS = [
    BASE,
    replace(BASE, name="Q1 null, AR0.7", temporal_ar=0.7),
    replace(BASE, name="Q1 null, 3 echoes", n_echos=3),
    replace(BASE, name="Q1 null, 4 echoes", n_echos=4, tes=DIVA_TES),
    replace(BASE, name="Q1 null, T=100", n_vols=100),
    replace(BASE, name="mixed profiles", q2_profile="boundary", q1_null=False),
    replace(BASE, name="zero signal", zero_signal=True),
]
CONDITIONS += [replace(BASE, name=f"power, ratio {r}", q1_ratio=r) for r in (1.25, 1.5, 2.0, 3.0)]
CONDITIONS += [
    replace(BASE, name="power, ratio 2.0, 3 echoes", n_echos=3, q1_ratio=2.0),
    replace(BASE, name="power, ratio 2.0, T=100", n_vols=100, q1_ratio=2.0),
]
# dof sweep: 250 volumes, a 5-volume gap, halves of 123 and 122 volumes, so the
# residual dof per half is 122 - C.
for _dof in (10, 20, 40, 60, 100):
    for _ar in (0.4, 0.7):
        CONDITIONS.append(
            replace(
                BASE,
                name=f"dof {_dof}, AR{_ar}",
                n_vols=250,
                n_comps=122 - _dof,
                temporal_ar=_ar,
            )
        )

# Diagnostic (``--diagnostic``): does the SE shortfall with many components come
# from the omega weights or from the bootstrap? Each condition is (Condition,
# weights), with weights "omega" (the proposed test), "current" (the current
# Q1's echo-mean-squared weights, from each half's betas), or "oracle" (the
# echo-mean-squared weights of the true betas, fixed and noise-free).
DIAGNOSTIC = []
for _kind in ("current", "oracle"):
    for _dof in (10, 20, 40, 60, 100):
        DIAGNOSTIC.append(
            (
                replace(
                    BASE,
                    name=f"dof {_dof}, AR0.4, {_kind}",
                    n_vols=250,
                    n_comps=122 - _dof,
                ),
                _kind,
            )
        )

# Component sweep at 60 dof per half: T = 2 (60 + C) + 5.
for _kind in ("omega", "current", "oracle"):
    for _c in (10, 30, 60, 100):
        _cond = replace(
            BASE,
            name=f"C {_c}, dof 60, {_kind}",
            n_vols=2 * (60 + _c) + 5,
            n_comps=_c,
        )
        DIAGNOSTIC.append((_cond, _kind))


def make_weight_fn(kind, betas_true):
    """Return the ``weight_fn`` for ``sim.bootstrap_tests``."""
    if kind == "omega":
        return sim.omega_weights

    if kind == "current":
        return None

    if kind == "oracle":
        oracle = sim.weights_from_betas(betas_true)

        def weight_fn(*_):  # noqa: U101
            return oracle

        return weight_fn

    raise ValueError(f"Unknown weights: {kind}")


def run_condition(cond, n_datasets, n_boot, rng, weights="omega", ar_pool=False):
    """Return one row per simulated component."""
    rows = []
    for i_ds in range(n_datasets):
        ds = sim.simulate(cond, rng)
        tes, t2s_map = ds["tes"], ds["t2s_map"]
        res = sim.bootstrap_tests(
            ds["data"],
            ds["mixing"],
            t2s_map,
            {},
            tes,
            rng,
            n_boot,
            weight_fn=make_weight_fn(weights, ds["betas"]),
            gap=5,
            comp_chunk=20,
            ar_pool=ar_pool,
        )
        truth = sim.conditional_truth(ds["betas"], res["weights"], t2s_map, {}, tes)
        for c in range(ds["mixing"].shape[1]):
            rows.append(
                {
                    "dataset": i_ds,
                    "component": c,
                    "dof": res["dof"][c],
                    "d": res["d"][c],
                    "d_se": res["d_se"][c],
                    "d_se_raw": res["d_se_raw"][c],
                    "d_true": truth["d"][c],
                    "m": res["m"][c],
                    "m_se": res["m_se"][c],
                    "m_true": truth["m"][c],
                    "dm_cov": res["dm_cov"][c],
                    "gate": bool(res["delta_gate"][c]),
                    "delta": res["delta"][c],
                    "delta_lo": res["delta_lo"][c],
                    "delta_hi": res["delta_hi"][c],
                    "delta_true": -truth["d"][c] / truth["m"][c],
                }
            )

        print(f"  {i_ds + 1}/{n_datasets} datasets", flush=True)

    return pd.DataFrame(rows)


def cluster_ci(df, fn, rng, n_boot=1000):
    """``fn(df)`` with a 95% percentile interval from resampling datasets."""
    groups = [g for _, g in df.groupby("dataset")]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in pick])))

    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return fn(df), lo, hi


def covers_d(x):
    """Coverage of the conditional truth of D by the 95% normal interval."""
    return np.mean(np.abs(x["d"] - x["d_true"]) <= Z95 * x["d_se"])


def covers_delta(x):
    """Coverage of the conditional truth of delta by the Fieller interval."""
    return np.mean((x["delta_lo"] <= x["delta_true"]) & (x["delta_true"] <= x["delta_hi"]))


def summarize(df, rng):
    """One row per condition, with pass flags."""
    out = []
    for name, g in df.groupby("condition", sort=False):
        z = (g["d"] - g["d_true"]) / g["d_se"]
        cov_d = cluster_ci(g, covers_d, rng)
        gated = g[g["gate"]]
        cov_delta = (np.nan, np.nan, np.nan)
        if len(gated):
            cov_delta = cluster_ci(gated, covers_delta, rng)

        sd_z = float(np.std(z))
        row = {
            "condition": name,
            "datasets": g["dataset"].nunique(),
            "components": len(g),
            "dof": int(g["dof"].iloc[0]),
            "SD(z)": sd_z,
            "SD(z), raw SE": float(np.std((g["d"] - g["d_true"]) / g["d_se_raw"])),
            "mean(z)": float(np.mean(z)),
            "D coverage": cov_d[0],
            "D coverage lo": cov_d[1],
            "D coverage hi": cov_d[2],
            "gated": float(g["gate"].mean()),
            "delta coverage | gate": cov_delta[0],
            "delta coverage lo": cov_delta[1],
            "delta coverage hi": cov_delta[2],
            "reject D=0, a=.05": float(np.mean(np.abs(g["d"] / g["d_se"]) > Z95)),
            "median delta_true": float(np.median(g["delta_true"])),
        }
        row["pass"] = bool(
            cov_d[0] >= 0.93 and 0.9 <= sd_z <= 1.1 and (not len(gated) or cov_delta[0] >= 0.93)
        )
        out.append(row)

    return pd.DataFrame(out)


def main():
    """Run the V1 conditions and write per-component and summary tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir")
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-comps",
        type=int,
        default=300,
        help="Components per condition; datasets = max(5, ceil(target / C)).",
    )
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Run the weights-versus-bootstrap diagnostic conditions instead.",
    )
    parser.add_argument(
        "--ar-pool",
        action="store_true",
        help="Pool the bootstrap's AR coefficients within each echo.",
    )
    args = parser.parse_args()

    prefix = ("v1diag" if args.diagnostic else "v1") + ("pool" if args.ar_pool else "")
    details_path = op.join(args.out_dir, f"{prefix}_details.tsv")
    if not args.summarize_only:
        logging.disable(logging.WARNING)
        rng = np.random.default_rng(args.seed)
        conditions = DIAGNOSTIC if args.diagnostic else [(c, "omega") for c in CONDITIONS]
        if args.conditions is not None:
            conditions = [c for c in conditions if c[0].name in args.conditions]

        details = []
        for cond, weights in conditions:
            n_ds = max(5, math.ceil(args.target_comps / cond.n_comps))
            print(f"Running {cond.name} ({n_ds} datasets) ...", flush=True)
            t0 = time.perf_counter()
            df = run_condition(
                cond,
                n_ds,
                args.n_boot,
                rng,
                weights=weights,
                ar_pool=args.ar_pool,
            )
            print(f"  done in {time.perf_counter() - t0:.0f} s", flush=True)
            df.insert(0, "condition", cond.name)
            df.insert(1, "weights", weights)
            details.append(df)
            # Write as we go, so a long run can be summarized before it ends.
            pd.concat(details).to_csv(details_path, sep="\t", index=False)

    df = pd.read_csv(details_path, sep="\t")
    summary = summarize(df, np.random.default_rng(1))
    summary.to_csv(op.join(args.out_dir, f"{prefix}_summary.tsv"), sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
