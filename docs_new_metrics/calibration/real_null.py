"""Real-data null for the proposed TE-dependence tests.

Usage::

    python real_null.py SPECS_JSON OUT_TSV [--n-shifts K] [--stride S] [--seed N]
        [--comp-chunk C] [--n-boot B] [--runs NAME ...] [--no-current]
        [--weight-mode {data,crossfit,split}]

For each run in ``SPECS_JSON`` (a list of objects with ``name``, ``dataset``,
``echo_files``, ``mask``, ``t2s``, ``mixing``, and optionally ``dummy_scans``),
this script:

1. Loads the per-echo data in the mask and demeans every voxel-echo series.
2. Fits every echo on the run's ICA mixing matrix (the full model) and keeps the
   residuals.
3. Builds null datasets by circularly shifting the residuals in time, jointly
   for all voxels and echoes. This keeps their spatial, echo, and temporal
   correlation, and every true beta is exactly zero, so the true Q1 contrast and
   the true Q2 gain are both zero.
4. Runs ``sim.bootstrap_tests`` on each null dataset with the run's mixing matrix,
   and records z-scores and p-values for every component. When requested, it also
   runs the current ``compute_te_variance_permutation``. The ``q*_z``/``q*_p``
   columns use the corrected SE (``*_se``); the ``q*_zraw``/``q*_praw`` columns
   use the plain SD of the draws (``*_se_raw``; see ``sim.bootstrap_tests``).

To keep memory and run time manageable, voxels are subsampled on a regular grid
(every ``stride``-th voxel along each axis). The T2* control map is computed on
the full mask before subsampling.

Echo times come from the per-echo JSON sidecars.
"""

import argparse
import json
import logging
import os.path as op
import time

import nibabel as nb
import numpy as np
import pandas as pd
import sim
from scipy import stats

from tedana.metrics import dependence


def load_run(spec, stride):
    """Return data (V, E, T), T2* (V,), control T2* (V,), TEs (s), and the mixing matrix."""
    mask = np.asarray(nb.load(spec["mask"]).dataobj) > 0
    t2s_vol = np.asarray(nb.load(spec["t2s"]).dataobj, dtype=float)
    if np.nanmedian(t2s_vol[mask]) > 1:  # milliseconds
        t2s_vol = t2s_vol / 1000

    dummy = int(spec.get("dummy_scans", 0))
    echoes, tes = [], []
    for f in spec["echo_files"]:
        img = nb.load(f)
        echoes.append(np.asarray(img.dataobj, dtype=np.float32)[mask][:, dummy:])
        with open(f.replace(".nii.gz", ".json")) as fobj:
            tes.append(float(json.load(fobj)["EchoTime"]))

    data = np.stack(echoes, axis=1)  # V, E, T
    tes = np.array(tes)

    # Keep voxels with a usable T2* and positive signal at every echo.
    t2s = t2s_vol[mask]
    good = np.isfinite(t2s) & (t2s > 0.005) & (t2s < 0.5) & np.all(data.mean(axis=2) > 0, axis=1)
    good_mask = np.zeros(mask.shape, dtype=bool)
    good_mask[mask] = good
    data, t2s = data[good], t2s[good]
    control = sim.control_map(t2s, good_mask)

    # Regular-grid subsample.
    coords = np.argwhere(good_mask)
    keep = np.all(coords % stride == 0, axis=1)
    data, t2s, control = data[keep], t2s[keep], control[keep]

    mixing = pd.read_csv(spec["mixing"], sep="\t").to_numpy(dtype=float)
    if mixing.shape[0] != data.shape[2]:
        raise ValueError(
            f"{spec['name']}: mixing has {mixing.shape[0]} rows, data have "
            f"{data.shape[2]} volumes after {dummy} dummy scans."
        )

    data = data - data.mean(axis=2, keepdims=True)
    mixing = mixing - mixing.mean(axis=0)
    return data.astype(float), t2s, control, tes, mixing


def run_null(spec, args, rng):
    """Return one row per (shift, component)."""
    t0 = time.perf_counter()
    data, t2s, control, tes, mixing = load_run(spec, args.stride)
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
        t0 = time.perf_counter()
        null = np.roll(resid, int(shift), axis=2)
        res = sim.bootstrap_tests(
            null,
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
        z1r = res["d"] / res["d_se_raw"]
        z2r = res["delta_smooth"] / res["delta_smooth_se_raw"]
        cur = {}
        if not args.no_current:
            betas = sim.fit_full_model(null, mixing)[0]
            _, _, p_t2, p_s0, p_s0_gt_t2 = dependence.compute_te_variance_permutation(
                echowise_pes=betas,
                tes=tes,
                t2s_hat=t2s,
                adaptive_mask=np.full(n_vox, n_echo),
                spatial_weights=res["weights"],
                n_perm=args.n_boot,
                n_threads=1,
                seed=int(rng.integers(1e9)),
            )
            cur = {"cur_p_t2": p_t2, "cur_p_s0": p_s0, "cur_p_s0_gt_t2": p_s0_gt_t2}

        for c in range(n_comp):
            row = {
                "run": spec["name"],
                "dataset": spec["dataset"],
                "shift": int(shift),
                "component": c,
                "q1_z": z1[c],
                "q1_p": 2 * stats.norm.sf(abs(z1[c])),
                "q2_z": z2[c],
                "q2_p": stats.norm.sf(z2[c]),
                "q1_zraw": z1r[c],
                "q1_praw": 2 * stats.norm.sf(abs(z1r[c])),
                "q2_zraw": z2r[c],
                "q2_praw": stats.norm.sf(z2r[c]),
            }
            row.update({key: val[c] for key, val in cur.items()})
            rows.append(row)

        print(
            f"  shift {i_shift + 1}/{len(shifts)} ({shift}) in {time.perf_counter() - t0:.0f} s",
            flush=True,
        )

    return rows


def main():
    """Run the null for every requested run and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_tsv")
    parser.add_argument("--n-shifts", type=int, default=10)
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
    parser.add_argument(
        "--no-current",
        action="store_true",
        help="Skip the current compute_te_variance_permutation.",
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
        rows.extend(run_null(spec, args, rng))
        pd.DataFrame(rows).to_csv(args.out_tsv, sep="\t", index=False)

    df = pd.DataFrame(rows)
    print(f"\nWrote {len(df)} rows to {op.abspath(args.out_tsv)}")


if __name__ == "__main__":
    main()
