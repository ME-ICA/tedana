"""Simulator test of the V2 null construction (rolled residuals versus fresh noise).

Usage::

    python null_construction.py OUT_TSV [--n-datasets N] [--n-exact K]
        [--boot-reps R] [--n-boot B] [--seed S] [--temporal-ar A]
        [--echo-corr R] [--echo-sd-growth G] [--physio-frac F]
        [--physio-spread S] [--physio-ar A] [--physio-profile {t2s,s0}]
        [--voxel-sd-spread S] [--echo-rotate {same,other}] [--factor [--fd-lag L]]

V2 tests the bootstrap on the full-model residuals of real data, circularly
shifted in time. That noise is not fresh stationary noise: it was projected off
all C components before it was shifted. On real data, the exact shift-null
check (``shift_exact.py``) finds that the bootstrap's bias correction misses
the exact bias of D by about -0.3 SE, and cannot tell whether the bootstrap or
the null construction is responsible.

Here the noise model is known. For each simulated dataset (signal plus AR
noise, with the dimensions of the worst V2 run: 4 DIVA echoes, 300 volumes,
48 components, so 99 dof per half), the same cross-fitted omega test with the
hybrid bootstrap is run on two nulls, both with every true beta zero:

- ``rolled``: the dataset's full-model residuals, circularly shifted, as in
  V2. The exact bias is the mean of the uncorrected D over all nonzero shifts.
- ``fresh``: new noise from the dataset's own noise model (same scale). The
  exact bias is the mean of the uncorrected D over ``--n-exact`` independent
  realizations, so it has Monte Carlo error.

Each arm reports exact - bootstrap bias in units of the bootstrap SE, as in
``shift_exact.py``. If the rolled arm shows a negative gap that the fresh arm
does not, the gap on real data is (at least partly) the null construction's.

``--factor`` adds the low-rank-plus-diagonal model's bias (``factor_noise``,
as in ``shift_exact.py --factor``) on the same nulls, so the same question can
be asked of it.
"""

import argparse
import logging
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import shift_exact
import sim
from run_v1 import BASE, DIVA_TES

COND = replace(
    BASE,
    name="Bubbles-like",
    n_echos=4,
    tes=DIVA_TES,
    n_vols=300,
    n_comps=48,
)


def bootstrap(null, ds, rng, n_boot, echo_rotate=False):
    """Run the hybrid cross-fitted omega test on one null dataset."""
    return sim.bootstrap_tests(
        null,
        ds["mixing"],
        ds["t2s_map"],
        {},
        ds["tes"],
        rng,
        n_boot,
        weight_fn=sim.omega_weights,
        gap=shift_exact.GAP,
        comp_chunk=10,
        ar_pool="hybrid",
        echo_rotate=echo_rotate,
    )


def run_dataset(i_ds, args, rng):
    """Return one row per (arm, component) for one simulated dataset."""
    cond = replace(
        COND,
        temporal_ar=args.temporal_ar,
        echo_corr=args.echo_corr,
        echo_sd_growth=args.echo_sd_growth,
        physio_frac=args.physio_frac,
        physio_spread=args.physio_spread,
        physio_ar=args.physio_ar,
        physio_profile=args.physio_profile,
        voxel_sd_spread=args.voxel_sd_spread,
    )
    ds = sim.simulate(cond, rng)
    mixing, t2s, tes = ds["mixing"], ds["t2s_map"], ds["tes"]
    n_t, n_c = mixing.shape
    ops = sim.projection_ops(*sim.bases(t2s, tes))
    scale = np.abs(ds["betas"]).mean() / cond.snr
    resid = sim.fit_full_model(ds["data"], mixing)[2]

    def fresh_noise():
        return scale * sim.make_noise(cond, rng, ds["mask"], t2s, tes, fields=ds["noise_fields"])

    if args.factor:
        aop = ops["s0"] - ops["t2"]
        tables = shift_exact.factor_tables(mixing, args.fd_lag)

    rows = []
    for arm in ("rolled", "fresh"):
        t0 = time.perf_counter()
        if arm == "rolled":
            exact = [
                shift_exact.observed_d(np.roll(resid, s, axis=2), mixing, t2s, tes, ops)
                for s in range(1, n_t)
            ]
            shifts = np.linspace(0, n_t, args.boot_reps, endpoint=False).astype(int) + 1
            nulls = [np.roll(resid, int(s), axis=2) for s in shifts]
        else:
            exact = [
                shift_exact.observed_d(fresh_noise(), mixing, t2s, tes, ops)
                for _ in range(args.n_exact)
            ]
            nulls = [fresh_noise() for _ in range(args.boot_reps)]

        exact = np.array(exact)
        bias, se = [], []
        fd = {name: [] for name in shift_exact.FD_VARIANTS} if args.factor else {}
        for null in nulls:
            res = bootstrap(null, ds, rng, args.n_boot, echo_rotate=args.echo_rotate)
            obs = shift_exact.observed_d(null, mixing, t2s, tes, ops)
            bias.append(obs - res["d"])
            se.append(res["d_se"])
            if args.factor:
                # Draws no random numbers, so the bootstrap columns match a run without it.
                out = shift_exact.factor_bias(null, mixing, t2s, tes, aop, tables, args.fd_lag)
                for name in fd:
                    fd[name].append(out["crossfit"][name])

        bias, se = np.array(bias), np.mean(se, axis=0)
        fd = {name: np.array(val) for name, val in fd.items()}
        for c in range(n_c):
            row = {
                "dataset": i_ds,
                "arm": arm,
                "component": c,
                "se": se[c],
                "exact_mean": exact[:, c].mean(),
                "exact_mean_mcse": exact[:, c].std(ddof=1) / np.sqrt(len(exact)),
                "exact_sd": exact[:, c].std(ddof=1),
                "boot_bias": bias[:, c].mean(),
                "boot_bias_sd": bias[:, c].std(ddof=1),
            }
            for name, val in fd.items():
                row[f"{name}_bias"] = val[:, c].mean()
                row[f"{name}_bias_sd"] = val[:, c].std(ddof=1)

            rows.append(row)

        elapsed = time.perf_counter() - t0
        print(f"dataset {i_ds}, {arm}: {elapsed:.0f} s", flush=True)

    return rows


def report(df):
    """Print per-dataset and overall gaps, in SE units."""
    df = df.assign(
        exact_z=df["exact_mean"] / df["se"],
        boot_z=df["boot_bias"] / df["se"],
        gap_z=(df["exact_mean"] - df["boot_bias"]) / df["se"],
        sd_ratio=df["exact_sd"] / df["se"],
    )
    fd_names = [name for name in shift_exact.FD_VARIANTS if f"{name}_bias" in df]
    for name in fd_names:
        df[f"{name}_gap_z"] = (df["exact_mean"] - df[f"{name}_bias"]) / df["se"]

    cols = ["exact_z", "boot_z", "gap_z", "sd_ratio"] + [f"{n}_gap_z" for n in fd_names]
    per = df.groupby(["arm", "dataset"])[cols].mean()
    print(per.round(3).to_string())
    for arm, g in per.groupby(level="arm"):
        gap = g["gap_z"]
        print(
            f"{arm:6s}: gap mean {gap.mean():+.3f} (SE over datasets "
            f"{gap.std(ddof=1) / np.sqrt(len(gap)):.3f}), exact {g['exact_z'].mean():+.3f}, "
            f"bootstrap {g['boot_z'].mean():+.3f}, exact SD / SE {g['sd_ratio'].mean():.3f}"
        )
        for name in fd_names:
            gap = g[f"{name}_gap_z"]
            print(
                f"{arm:6s}: exact - {name} {gap.mean():+.3f} "
                f"(SE over datasets {gap.std(ddof=1) / np.sqrt(len(gap)):.3f})"
            )


def main():
    """Run both arms on each simulated dataset and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_tsv")
    parser.add_argument("--n-datasets", type=int, default=6)
    parser.add_argument("--n-exact", type=int, default=299)
    parser.add_argument("--boot-reps", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    # Noise settings; the defaults are BASE's (V1). Real V2 residuals are
    # closer to --temporal-ar 0.15 --echo-corr 0.2 --echo-sd-growth -0.2.
    parser.add_argument("--temporal-ar", type=float, default=COND.temporal_ar)
    parser.add_argument("--echo-corr", type=float, default=COND.echo_corr)
    parser.add_argument("--echo-sd-growth", type=float, default=COND.echo_sd_growth)
    # Shared (physiological) noise and voxel-dependent noise scale (sim.Condition).
    parser.add_argument("--physio-frac", type=float, default=COND.physio_frac)
    parser.add_argument("--physio-spread", type=float, default=COND.physio_spread)
    parser.add_argument("--physio-ar", type=float, default=COND.physio_ar)
    parser.add_argument("--physio-profile", choices=("t2s", "s0"), default=COND.physio_profile)
    parser.add_argument("--voxel-sd-spread", type=float, default=COND.voxel_sd_spread)
    parser.add_argument(
        "--echo-rotate",
        choices=("same", "other"),
        default=False,
        help=(
            "Fit and draw the sieve's AR noise in each voxel's echo eigenbasis, from "
            "the segment's own residuals or from the other half's."
        ),
    )
    parser.add_argument(
        "--factor",
        action="store_true",
        help=(
            "Also compute the low-rank-plus-diagonal model's bias (shift_exact.FD_VARIANTS, "
            "cross-fitted weights) on the same nulls as the bootstrap."
        ),
    )
    parser.add_argument("--fd-lag", type=int, default=5)
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i_ds in range(args.n_datasets):
        rows.extend(run_dataset(i_ds, args, rng))
        df = pd.DataFrame(rows)
        df.to_csv(args.out_tsv, sep="\t", index=False)

    report(df)


if __name__ == "__main__":
    main()
