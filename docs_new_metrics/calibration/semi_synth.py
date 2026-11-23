"""Semi-synthetic calibration: real noise plus planted components with known truth.

Usage::

    python semi_synth.py SPECS_JSON OUT_TSV [--n-shifts K] [--stride S] [--seed N]
        [--comp-chunk C] [--n-boot B] [--runs NAME ...] [--levels L ...]
        [--conditions NAME ...] [--no-current] [--weight-mode {data,crossfit,split}]

The real-data null (``real_null.py``) has no signal, and the simulator's noise has a
much higher effective rank than real noise. This script tests calibration with
signal at real-data noise structure. For each run in ``SPECS_JSON`` (same format as
for ``real_null.py``):

1. Load the data, fit the full model on the run's ICA mixing matrix, and keep the
   residuals and each component's echo-averaged beta map (its amplitude map).
2. For each circular shift of the residuals (the noise), and for each condition and
   signal level, plant new betas for every component on the real mixing matrix:

   - ``q1_null``: echo profiles from the local T2* map, with the S0 and T2*
     amplitudes balanced so that the true Q1 contrast D is exactly 0 with the
     true-beta weights. Q2's true gain is then positive (power).
   - ``q2_boundary``: a mixture of profiles from the local and the control T2* maps
     whose true Q2 gain is exactly 0 (the Q2 size). Q1's contrast is not 0.

   The planted amplitude maps are the run's own component maps, with 30%
   independent voxelwise jitter for the S0 and T2* parts, rescaled so that each
   component's echo-averaged planted map has the same norm as the real one, times
   the signal level. The weights therefore concentrate where the real ones do.
3. Run ``sim.bootstrap_tests`` on noise + planted signal, and compare the
   estimates with the conditional truth (``sim.conditional_truth``: the estimands
   on the planted betas with the observed weights), as ``run_calibration.py`` does.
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
from scipy import optimize

from tedana.metrics import dependence


def plant_component(amp, t2s, control, tes, rng, condition):
    """Return planted betas (V, E) for one component with an exact null."""
    phi_s0, phi_t2 = sim.bases(t2s, tes)
    phi_s0_c, phi_t2_c = sim.bases(control, tes)
    p_local = sim.projection_ops(phi_s0, phi_t2)["full"]
    p_control = sim.projection_ops(phi_s0_c, phi_t2_c)["full"]
    n_vox = len(amp)
    for _ in range(100):
        a_s0 = amp * (1 + 0.3 * rng.standard_normal(n_vox))
        a_t2 = amp * (1 + 0.3 * rng.standard_normal(n_vox))

        def contrast(scale, a_s0=a_s0, a_t2=a_t2):
            b = a_s0[:, None] * phi_s0 + scale * a_t2[:, None] * phi_t2
            return sim.true_contrast(b, phi_s0, phi_t2)

        if condition == "q1_null":
            if np.sign(contrast(1e-3)) == np.sign(contrast(1e3)):
                continue

            scale = optimize.brentq(contrast, 1e-3, 1e3)
            return a_s0[:, None] * phi_s0 + scale * a_t2[:, None] * phi_t2

        scale = rng.uniform(0.2, 3.0)
        b = a_s0[:, None] * phi_s0 + scale * a_t2[:, None] * phi_t2
        b_c = a_s0[:, None] * phi_s0_c + scale * a_t2[:, None] * phi_t2_c

        def gain(frac, b=b, b_c=b_c):
            return sim.true_gain((1 - frac) * b + frac * b_c, p_local, p_control)

        if np.sign(gain(0.0)) == np.sign(gain(1.0)):
            continue

        frac = optimize.brentq(gain, 0.0, 1.0)
        return (1 - frac) * b + frac * b_c

    raise RuntimeError(f"Could not plant a component for {condition}.")


def plant(amps, t2s, control, tes, rng, condition, level):
    """Return planted betas (V, E, C), scaled to the real amplitude maps times ``level``."""
    betas = np.stack(
        [
            plant_component(amps[:, c], t2s, control, tes, rng, condition)
            for c in range(amps.shape[1])
        ],
        axis=2,
    )
    # The true D and Delta scale as the fourth power of a uniform rescaling of a
    # component's betas, so the rescaling keeps their exact zeros.
    scale = np.linalg.norm(amps, axis=0) / np.linalg.norm(betas.mean(axis=1), axis=0)
    return betas * (level * scale)[None, None, :]


def run_semi(spec, args, rng):
    """Return one row per (shift, condition, level, component)."""
    t0 = time.perf_counter()
    data, t2s, control, tes, mixing = load_run(spec, args.stride)
    n_vox, n_echo, n_t = data.shape
    n_comp = mixing.shape[1]
    print(
        f"{spec['name']}: {n_vox} voxels, {n_echo} echoes, {n_t} volumes, "
        f"{n_comp} components (loaded in {time.perf_counter() - t0:.0f} s)",
        flush=True,
    )
    betas_real, _, resid, _ = sim.fit_full_model(data, mixing)
    amps = betas_real.mean(axis=1)  # V, C
    del data, betas_real

    rows = []
    shifts = rng.choice(np.arange(1, n_t), size=args.n_shifts, replace=False)
    for i_shift, shift in enumerate(shifts):
        noise = np.roll(resid, int(shift), axis=2)
        for condition in args.conditions:
            for level in args.levels:
                t0 = time.perf_counter()
                betas = plant(amps, t2s, control, tes, rng, condition, level)
                data = noise + betas @ mixing.T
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
                truth = sim.conditional_truth(
                    betas,
                    res["weights"],
                    t2s,
                    {"smooth": control},
                    tes,
                )
                cur = {}
                if not args.no_current:
                    fitted = sim.fit_full_model(data, mixing)[0]
                    _, _, p_t2, p_s0, p_s0_gt_t2 = dependence.compute_te_variance_permutation(
                        echowise_pes=fitted,
                        tes=tes,
                        t2s_hat=t2s,
                        adaptive_mask=np.full(n_vox, n_echo),
                        spatial_weights=res["weights"],
                        n_perm=args.n_boot,
                        n_threads=1,
                        seed=int(rng.integers(1e9)),
                    )
                    cur = {"cur_p_t2": p_t2, "cur_p_s0": p_s0, "cur_p_s0_gt_t2": p_s0_gt_t2}

                del data
                for c in range(n_comp):
                    row = {
                        "run": spec["name"],
                        "dataset": spec["dataset"],
                        "shift": int(shift),
                        "condition": condition,
                        "level": level,
                        "component": c,
                        "d": res["d"][c],
                        "d_se": res["d_se"][c],
                        "d_se_raw": res["d_se_raw"][c],
                        "d_true": truth["d"][c],
                        "delta": res["delta_smooth"][c],
                        "delta_se": res["delta_smooth_se"][c],
                        "delta_se_raw": res["delta_smooth_se_raw"][c],
                        "delta_true": truth["delta_smooth"][c],
                    }
                    row.update({key: val[c] for key, val in cur.items()})
                    rows.append(row)

                print(
                    f"  shift {i_shift + 1}/{len(shifts)} ({shift}), {condition}, "
                    f"level {level}: {time.perf_counter() - t0:.0f} s",
                    flush=True,
                )

    return rows


def main():
    """Run every requested run and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_tsv")
    parser.add_argument("--n-shifts", type=int, default=2)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--comp-chunk", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--levels", nargs="+", type=float, default=[1.0, 0.3])
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["q1_null", "q2_boundary"],
        choices=["q1_null", "q2_boundary"],
    )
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
        rows.extend(run_semi(spec, args, rng))
        pd.DataFrame(rows).to_csv(args.out_tsv, sep="\t", index=False)

    print(f"\nWrote {len(rows)} rows to {op.abspath(args.out_tsv)}")


if __name__ == "__main__":
    main()
