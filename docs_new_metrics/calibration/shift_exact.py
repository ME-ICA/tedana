"""Exact shift-null mean of D versus the bootstrap's bias estimate.

Usage::

    python shift_exact.py SPECS_JSON OUT_TSV --runs NAME ... [--boot-shifts K]
        [--stride S] [--n-boot B] [--seed N] [--ar-order P]
        [--no-ar-pool | --hybrid]

On the circular-shift null of ``run_v2.py`` every true beta is zero, so the true
D is zero and the bias of the uncorrected (observed) D is its mean over the null.
Averaging over all ``n_t - 1`` nonzero circular shifts (the shifts V2 samples)
gives that mean exactly. The bootstrap bias-corrects D with
``mean(draws) - observed``, which estimates the mean of the noise-only quadratic
form. If the bootstrap's noise model is right, the two agree. Their difference,
in units of the SE, approximates the mean z that V2 sees, but is not the same
quantity: it is a ratio of means over different shifts, not a mean of ratios.

Two weightings, both applied across the 5-volume-gap halves:

- ``crossfit``: omega from each half of the shifted null, applied to the other
  half (as in V2);
- ``fixed``: omega from the run's original data (signal plus noise), the same
  for every shift and both halves. These weights do not depend on the shift or
  on either half, but they are not independent of the noise: the original data
  contain the same residuals, unshifted.

If only the cross-fitted weights disagree with the bootstrap, dependence between
the halves is the cause. If the fixed ones do too, it is not; the bootstrap's
noise model and the null construction remain, and this check cannot separate
them.
"""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import real_null
import sim

GAP = 5


def halves(n_t):
    """Return the two cross-fitting segments, as in ``sim.bootstrap_tests``."""
    half = n_t // 2
    lo, hi = half - GAP // 2, half + GAP - GAP // 2
    return slice(0, lo), slice(hi, n_t)


def observed_d(null, mixing, t2s, tes, ops, w_fixed=None):
    """Uncorrected cross-fitted D: the mean of the two segments' D."""
    first, second = halves(null.shape[2])
    b_first = sim.fit_full_model(null[:, :, first], mixing[first])[0]
    b_second = sim.fit_full_model(null[:, :, second], mixing[second])[0]
    if w_fixed is None:
        w_first = sim.omega_weights(null[:, :, first], mixing[first], t2s, tes)
        w_second = sim.omega_weights(null[:, :, second], mixing[second], t2s, tes)
    else:
        w_first = w_second = w_fixed

    d_second = sim.all_estimands(b_second, w_first, ops, {})["d"]
    d_first = sim.all_estimands(b_first, w_second, ops, {})["d"]
    return (d_first + d_second) / 2


def run_one(spec, args, rng):
    """Return one row per (weighting, component)."""
    t0 = time.perf_counter()
    data, t2s, _, tes, mixing = real_null.load_run(spec, args.stride)
    n_t, n_c = mixing.shape
    w_fixed = sim.omega_weights(data, mixing, t2s, tes)
    resid = sim.fit_full_model(data, mixing)[2]
    del data
    ops = sim.projection_ops(*sim.bases(t2s, tes))
    print(f"{spec['name']}: loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    t0 = time.perf_counter()
    exact = {"crossfit": [], "fixed": []}
    # Shifts 1..n_t-1, as V2 samples: shift 0 is the unshifted residual, which
    # is exactly orthogonal to the full mixing matrix and so is atypical.
    for shift in range(1, n_t):
        null = np.roll(resid, shift, axis=2)
        exact["crossfit"].append(observed_d(null, mixing, t2s, tes, ops))
        exact["fixed"].append(observed_d(null, mixing, t2s, tes, ops, w_fixed))

    exact = {key: np.array(val) for key, val in exact.items()}  # (n_t, C)
    print(f"  all {n_t - 1} nonzero shifts in {time.perf_counter() - t0:.0f} s", flush=True)

    boot_shifts = np.linspace(0, n_t, args.boot_shifts, endpoint=False).astype(int) + 1
    boot = {key: {"bias": [], "se": []} for key in exact}
    for shift in boot_shifts:
        null = np.roll(resid, int(shift), axis=2)
        for key in exact:
            t0 = time.perf_counter()

            def fixed_fn(*_):  # noqa: U101
                return w_fixed

            res = sim.bootstrap_tests(
                null,
                mixing,
                t2s,
                {},
                tes,
                rng,
                args.n_boot,
                weight_fn=sim.omega_weights if key == "crossfit" else fixed_fn,
                gap=GAP,
                comp_chunk=10,
                ar_order=args.ar_order,
                ar_pool="hybrid" if args.hybrid else not args.no_ar_pool,
            )
            obs = exact[key][shift - 1]  # row i is shift i + 1
            boot[key]["bias"].append(obs - res["d"])
            boot[key]["se"].append(res["d_se"])
            elapsed = time.perf_counter() - t0
            print(f"  bootstrap, shift {shift}, {key}: {elapsed:.0f} s", flush=True)

    rows = []
    for key in exact:
        bias = np.array(boot[key]["bias"])
        se = np.mean(boot[key]["se"], axis=0)
        mean_exact = exact[key].mean(axis=0)
        for c in range(n_c):
            rows.append(
                {
                    "run": spec["name"],
                    "weights": key,
                    "component": c,
                    "dof": min(halves(n_t)[0].stop, n_t - halves(n_t)[1].start) - n_c,
                    "se": se[c],
                    "exact_mean": mean_exact[c],
                    "exact_sd": exact[key][:, c].std(),
                    "boot_bias": bias[:, c].mean(),
                    "boot_bias_sd": bias[:, c].std(ddof=1),
                }
            )

    return rows


def main():
    """Run the check for each requested run and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_tsv")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--boot-shifts", type=int, default=5)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ar-order", type=int, default=2)
    ar_group = parser.add_mutually_exclusive_group()
    ar_group.add_argument("--no-ar-pool", action="store_true")
    ar_group.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    with open(args.specs) as fobj:
        specs = [s for s in json.load(fobj) if s["name"] in args.runs]

    rows = []
    for spec in specs:
        rows.extend(run_one(spec, args, rng))
        df = pd.DataFrame(rows)
        df.to_csv(args.out_tsv, sep="\t", index=False)

    for (run, key), g in df.groupby(["run", "weights"], sort=False):
        print(
            f"{run[:40]:40s} {key:8s} dof {g['dof'].iloc[0]:3d}: "
            f"exact mean / SE {np.median(g['exact_mean'] / g['se']):+.3f}, "
            f"bootstrap bias / SE {np.median(g['boot_bias'] / g['se']):+.3f}, "
            f"difference / SE {np.median((g['exact_mean'] - g['boot_bias']) / g['se']):+.3f}, "
            f"exact SD / SE {np.median(g['exact_sd'] / g['se']):.3f}"
        )


if __name__ == "__main__":
    main()
