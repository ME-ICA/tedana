"""V2: real-data null for the cross-fitted, kappa/rho-form Q1 contrast.

Usage::

    python run_v2.py SPECS_JSON OUT_DIR [--n-shifts K] [--stride S] [--seed N]
        [--n-boot B] [--comp-chunk C] [--runs NAME ...] [--d-min D]
        [--no-ar-pool | --hybrid] [--summarize-only]

For each run in ``SPECS_JSON`` (see ``real_null.py``), the full-model residuals
are circularly shifted in time, jointly for all voxels and echoes, so every true
beta is zero and the true D is zero for any weights. Each null dataset is tested
twice with ``sim.bootstrap_tests`` (cross-fitting with a 5-volume gap, the
AR-sieve wild bootstrap with AR coefficients pooled within each echo; with
``--hybrid``, the bias correction comes from per-voxel AR fits instead):

- ``omega``: the proposed kappa/rho-form weights (``sim.omega_weights``);
- ``current``: the current Q1's weights, for the effective-rank comparison.

Pass (``calibrated_null_plan.md``, V2): rejection of D = 0 at alpha = 0.05 is
<= 0.05, with a 95% interval from resampling runs, in every required stratum
(3, 4 and 5 echoes; short scans, about 100 volumes per half, and full scans).
Components with fewer than ``--d-min`` residual dof per half are not estimable;
the fraction not estimable is reported, and the pass rule uses the estimable
ones. A stratum with fewer than two estimable runs has no run-cluster interval
and is not assessable. The verdict is FAIL if any required stratum fails, NOT
ASSESSABLE if none fails but any is missing or not assessable, and PASS only
if all pass.
The noise effective rank 2 E[q]^2 / Var q of the full-model SSR and of M is
reported for both weightings.
"""

import argparse
import json
import logging
import os.path as op
import time

import numpy as np
import pandas as pd
import real_null
import sim
from scipy import stats

Z95 = stats.norm.isf(0.025)
KINDS = ("omega", "current")
# Strata that must each pass (calibrated_null_plan.md, validation table).
REQUIRED = ("3 echoes", "4 echoes", "5 echoes", "short scans", "full scans")


def run_one(spec, args, rng):
    """Return one row per (shift, weights, component)."""
    t0 = time.perf_counter()
    data, t2s, _, tes, mixing = real_null.load_run(spec, args.stride)
    n_vox, n_echo, n_t = data.shape
    n_comp = mixing.shape[1]
    print(
        f"{spec['name']}: {n_vox} voxels, {n_echo} echoes, {n_t} volumes, "
        f"{n_comp} components (loaded in {time.perf_counter() - t0:.0f} s)",
        flush=True,
    )
    resid = sim.fit_full_model(data, mixing)[2]
    del data

    rows = []
    shifts = rng.choice(np.arange(1, n_t), size=args.n_shifts, replace=False)
    for i_shift, shift in enumerate(shifts):
        null = np.roll(resid, int(shift), axis=2)
        for kind in KINDS:
            t0 = time.perf_counter()
            res = sim.bootstrap_tests(
                null,
                mixing,
                t2s,
                {},
                tes,
                rng,
                args.n_boot,
                weight_fn=sim.omega_weights if kind == "omega" else None,
                gap=5,
                comp_chunk=args.comp_chunk,
                ar_pool="hybrid" if args.hybrid else not args.no_ar_pool,
            )
            for c in range(n_comp):
                rows.append(
                    {
                        "run": spec["name"],
                        "dataset": spec["dataset"],
                        "n_echos": n_echo,
                        "n_vols": n_t,
                        "n_comps": n_comp,
                        "shift": int(shift),
                        "weights": kind,
                        "component": c,
                        "dof": res["dof"][c],
                        "d": res["d"][c],
                        "d_se": res["d_se"][c],
                        "d_se_raw": res["d_se_raw"][c],
                        "m": res["m"][c],
                        "m_se": res["m_se"][c],
                        "gate": bool(res["delta_gate"][c]),
                        "delta": res["delta"][c],
                        "delta_lo": res["delta_lo"][c],
                        "delta_hi": res["delta_hi"][c],
                        "full_neff": res["full_neff"][c],
                        "m_neff": res["m_neff"][c],
                    }
                )

            print(
                f"  shift {i_shift + 1}/{len(shifts)} ({shift}), {kind}: "
                f"{time.perf_counter() - t0:.0f} s",
                flush=True,
            )

    return rows


def cluster_ci(df, fn, rng, n_boot=1000):
    """``fn(df)`` with a 95% percentile interval from resampling runs."""
    groups = [g for _, g in df.groupby("run")]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in pick])))

    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return fn(df), lo, hi


def reject(x):
    """Rejection rate of D = 0 at alpha = 0.05."""
    return np.mean(np.abs(x["d"] / x["d_se"]) > Z95)


def covers_zero(x):
    """Fraction of gated components whose Fieller interval contains delta = 0."""
    return np.mean((x["delta_lo"] <= 0) & (0 <= x["delta_hi"]))


def summarize(df, d_min, rng):
    """One row per (weights, stratum)."""
    df = df.copy()
    df["scan"] = np.where((df["n_vols"] - 5) // 2 <= 110, "short", "full")
    strata = [("all", df)]
    strata += [(f"{e} echoes", g) for e, g in df.groupby("n_echos")]
    strata += [(f"{s} scans", g) for s, g in df.groupby("scan")]
    strata += [(f"dataset {s}", g) for s, g in df.groupby("dataset")]
    out = []
    for kind in KINDS:
        for name, g in strata:
            g = g[g["weights"] == kind]
            est = g[g["dof"] >= d_min]
            z = est["d"] / est["d_se"]
            row = {
                "weights": kind,
                "stratum": name,
                "runs": g["run"].nunique(),
                "components": len(g),
                "not estimable": float(np.mean(g["dof"] < d_min)),
                "estimable runs": est["run"].nunique(),
                "median full n_eff": float(g["full_neff"].median()),
                "median M n_eff": float(g["m_neff"].median()),
                "all: reject": float(reject(g)),
                "all: SD(z)": float(np.std(g["d"] / g["d_se"])),
            }
            rej = (np.nan, np.nan, np.nan)
            if est["run"].nunique() > 1:
                rej = cluster_ci(est, reject, rng)
            elif len(est):
                rej = (reject(est), np.nan, np.nan)

            gated = est[est["gate"]]
            row.update(
                {
                    "reject": rej[0],
                    "reject lo": rej[1],
                    "reject hi": rej[2],
                    "SD(z)": float(np.std(z)) if len(est) else np.nan,
                    "mean(z)": float(np.mean(z)) if len(est) else np.nan,
                    "gated": float(est["gate"].mean()) if len(est) else np.nan,
                    "delta covers 0 | gate": float(covers_zero(gated)) if len(gated) else np.nan,
                }
            )
            # A stratum needs at least two estimable runs for a run-cluster
            # interval; with fewer it is not assessable (None), not a pass.
            row["pass"] = bool(rej[0] <= 0.05) if est["run"].nunique() > 1 else None
            out.append(row)

    return pd.DataFrame(out)


def verdict(summary):
    """Return the V2 verdict per weighting: every required stratum must pass."""
    lines = []
    for kind, g in summary.groupby("weights", sort=False):
        by_name = dict(zip(g["stratum"], g["pass"]))
        missing = [s for s in REQUIRED if s not in by_name]
        unassessable = [s for s in REQUIRED if s in by_name and by_name[s] is None]
        failed = [s for s in REQUIRED if by_name.get(s) is False]
        if failed:
            status = "FAIL"
        elif missing or unassessable:
            status = "NOT ASSESSABLE"
        else:
            status = "PASS"

        lines.append(
            f"{kind}: {status}; failed {failed or 'none'}; not assessable "
            f"{unassessable or 'none'}; missing {missing or 'none'}"
        )

    return lines


def main():
    """Run the V2 null for every requested run and write details and a summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_dir")
    parser.add_argument("--n-shifts", type=int, default=3)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--comp-chunk", type=int, default=10)
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--d-min", type=int, default=60)
    ar_group = parser.add_mutually_exclusive_group()
    ar_group.add_argument("--no-ar-pool", action="store_true")
    ar_group.add_argument("--hybrid", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    prefix = "v2_hybrid" if args.hybrid else ("v2_pervoxel" if args.no_ar_pool else "v2")
    details_path = op.join(args.out_dir, f"{prefix}_details.tsv")
    if not args.summarize_only:
        logging.disable(logging.WARNING)
        rng = np.random.default_rng(args.seed)
        with open(args.specs) as fobj:
            specs = json.load(fobj)

        if args.runs is not None:
            specs = [s for s in specs if s["name"] in args.runs]

        rows = []
        for spec in specs:
            rows.extend(run_one(spec, args, rng))
            # Write as we go, so a long run can be summarized before it ends.
            pd.DataFrame(rows).to_csv(details_path, sep="\t", index=False)

    df = pd.read_csv(details_path, sep="\t")
    summary = summarize(df, args.d_min, np.random.default_rng(1))
    summary.to_csv(op.join(args.out_dir, f"{prefix}_summary.tsv"), sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))

    print()
    for line in verdict(summary):
        print(line)


if __name__ == "__main__":
    main()
