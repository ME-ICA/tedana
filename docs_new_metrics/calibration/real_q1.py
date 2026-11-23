"""Q1 and Q2 on the real components of real runs (no shifting, no planted signal).

Usage::

    python real_q1.py SPECS_JSON OUT_TSV [--stride S] [--seed N] [--comp-chunk C]
        [--n-boot B] [--runs NAME ...] [--weight-mode {data,crossfit,split}]

``SPECS_JSON`` has the same format as for ``real_null.py``. For each run, this
script runs ``sim.bootstrap_tests`` once on the data with the run's mixing matrix
and writes one row per component: the bias-corrected Q1 contrast ``d`` (S0 minus
T2*, so negative is T2*-like), its SE and z, the Shapley T2* fraction
``frac_t2``, and the Q2 gain against the smoothed control map with its SE and z.
"""

import argparse
import json
import logging
import os.path as op
import time

import numpy as np
import pandas as pd
import sim
from real_null import load_run
from scipy import stats


def run_one(spec, args, rng):
    """Return one row per component."""
    t0 = time.perf_counter()
    data, t2s, control, tes, mixing = load_run(spec, args.stride)
    res = sim.bootstrap_tests(
        data,
        mixing,
        t2s,
        {"smooth": control},
        tes,
        rng,
        n_boot=args.n_boot,
        comp_chunk=args.comp_chunk,
        weight_mode=args.weight_mode,
    )
    z1 = res["d"] / res["d_se"]
    z2 = res["delta_smooth"] / res["delta_smooth_se"]
    rows = [
        {
            "run": spec["name"],
            "dataset": spec["dataset"],
            "component": c,
            "d": res["d"][c],
            "d_se": res["d_se"][c],
            "q1_z": z1[c],
            "q1_p": 2 * stats.norm.sf(abs(z1[c])),
            "frac_t2": res["frac_t2"][c],
            "delta": res["delta_smooth"][c],
            "delta_se": res["delta_smooth_se"][c],
            "q2_z": z2[c],
            "q2_p": stats.norm.sf(z2[c]),
        }
        for c in range(mixing.shape[1])
    ]
    print(
        f"{spec['name']}: {data.shape[0]} voxels, {mixing.shape[1]} components, "
        f"{time.perf_counter() - t0:.0f} s",
        flush=True,
    )
    return rows


def main():
    """Run every requested run and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_tsv")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--comp-chunk", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument(
        "--weight-mode",
        default="crossfit",
        choices=["data", "crossfit", "split"],
        help="How the spatial weights are obtained (see sim.bootstrap_tests).",
    )
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    with open(args.specs) as fobj:
        specs = json.load(fobj)

    if args.runs is not None:
        specs = [s for s in specs if s["name"] in args.runs]

    rows = []
    for spec in specs:
        rows.extend(run_one(spec, args, rng))
        pd.DataFrame(rows).to_csv(args.out_tsv, sep="\t", index=False)

    print(f"\nWrote {len(rows)} rows to {op.abspath(args.out_tsv)}")


if __name__ == "__main__":
    main()
