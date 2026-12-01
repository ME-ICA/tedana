"""Long-lag misfit of the factor noise model on real residuals.

Usage::

    python factor_misfit.py SPECS_JSON OUT_TSV --runs NAME ... [--stride S]
        [--fd-lag L] [--max-lag K] [--n-sim N] [--seed S]

The factor model (``factor_noise``, rank 1, per-voxel and pooled AR
coefficients) is fit to each half's residual echo cross-covariances at lags
0..``--fd-lag``, as in ``shift_exact.py --factor``. Its prediction of the
expected residual cross-covariances is then extended to lags up to
``--max-lag`` through ``residual_lag_operator`` and compared with the sample
cross-covariances there. Lags beyond the fit show what the AR(1) parts miss.

Two summaries per voxel and lag k, each summed over voxels:

- ``atrace``: w_v tr(A_v C_v(k)), with A = P_S0 - P_T2 and w_v the other half's
  omega weights (each component's normalized to sum 1, then averaged over
  components). This is the combination the bias of D is built from.
- ``diag``: sum_e C_v,ee(k), the total residual autocovariance.

Both are reported relative to the sample value at lag 0. The halves are the
cross-fitting halves of the unshifted run, so this is real noise as the model
sees it, without the circular-shift null. Simulated datasets in the model's
class (``--n-sim`` per oracle-check setting, Bubbles-like dimensions) give the
misfit expected from sampling error alone.
"""

import argparse
import json
import logging
from dataclasses import replace

import factor_noise
import numpy as np
import pandas as pd
import real_null
import shift_exact
import sim
from null_construction import COND
from oracle_check import SETTINGS


def half_misfit(data, mixing, t2s, tes, args):
    """Return rows of (half, variant, quantity, lag, observed, predicted)."""
    n_t = data.shape[2]
    ops = sim.projection_ops(*sim.bases(t2s, tes))
    aop = ops["s0"] - ops["t2"]
    a_diag = np.einsum("vee->ve", aop)
    segs = shift_exact.halves(n_t)
    w = {}
    for seg in segs:
        om = sim.omega_weights(data[:, :, seg], mixing[seg], t2s, tes)
        w[seg.start] = np.mean(om / om.sum(axis=0, keepdims=True), axis=1)

    other = {segs[0].start: w[segs[1].start], segs[1].start: w[segs[0].start]}
    rows = []
    for i_half, seg in enumerate(segs):
        resid = sim.fit_full_model(data[:, :, seg], mixing[seg])[2]
        cov = factor_noise.sample_crosscov(resid, args.max_lag)  # V, E, E, K+1
        h_fit = factor_noise.lag_table(mixing[seg], args.fd_lag)
        h_all = factor_noise.lag_table(mixing[seg], args.max_lag)
        wv = other[seg.start]
        obs = {
            "atrace": np.einsum("v,vef,vfek->k", wv, aop, cov),
            "diag": np.einsum("veek->k", cov),
        }
        cov_fit = cov[..., : args.fd_lag + 1]
        for name, pool in shift_exact.FD_VARIANTS.items():
            psi, i_e, b, j_f = factor_noise.fit_factor(cov_fit, h_fit, pool=pool)
            idio = psi[..., None] * h_all[i_e]  # V, E, K+1
            shared = h_all[j_f]  # V, K+1
            pred = {
                "atrace": np.einsum("v,vek->k", wv, a_diag[..., None] * idio)
                + np.einsum("v,vef,vfe,vk->k", wv, aop, b, shared),
                "diag": idio.sum(axis=(0, 1)) + np.einsum("vee,vk->k", b, shared),
            }
            for qty in obs:
                for k in range(args.max_lag + 1):
                    rows.append(
                        {
                            "half": i_half,
                            "variant": name,
                            "quantity": qty,
                            "lag": k,
                            "observed": obs[qty][k] / abs(obs[qty][0]),
                            "predicted": pred[qty][k] / abs(obs[qty][0]),
                        }
                    )

    return rows


def report(df, fd_lag):
    """Print the summed misfit (observed - predicted) by lag band, averaged over halves."""
    bands = {
        f"0-{fd_lag}": (0, fd_lag),
        f"{fd_lag + 1}-20": (fd_lag + 1, 20),
        f"21-{df['lag'].max()}": (21, df["lag"].max()),
    }
    df = df.assign(misfit=df["observed"] - df["predicted"])
    out = []
    for label, (lo, hi) in bands.items():
        sub = df[(df["lag"] >= lo) & (df["lag"] <= hi)]
        keys = ["source", "variant", "quantity", "half"]
        band = sub.groupby(keys)[["misfit", "observed"]].sum().groupby(keys[:-1]).mean()
        out.append(band.rename(columns=lambda c: f"{c} {label}"))

    print(pd.concat(out, axis=1).round(3).to_string())


def main():
    """Fit each run's halves and the simulated references; write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs")
    parser.add_argument("out_tsv")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fd-lag", type=int, default=5)
    parser.add_argument("--max-lag", type=int, default=40)
    parser.add_argument("--n-sim", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    with open(args.specs) as fobj:
        specs = [s for s in json.load(fobj) if s["name"] in args.runs]

    rows = []
    for spec in specs:
        data, t2s, _, tes, mixing = real_null.load_run(spec, args.stride)
        for row in half_misfit(data, mixing, t2s, tes, args):
            rows.append({"source": spec["name"][:40], **row})

        print(f"{spec['name']}: done", flush=True)

    rng = np.random.default_rng(args.seed)
    for setting, kw in SETTINGS.items():
        cond = replace(COND, **kw)
        for i_ds in range(args.n_sim):
            ds = sim.simulate(cond, rng)
            for row in half_misfit(ds["data"], ds["mixing"], ds["t2s_map"], ds["tes"], args):
                rows.append({"source": f"sim {setting}", "dataset": i_ds, **row})

        print(f"sim {setting}: done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_tsv, sep="\t", index=False)
    # Simulated datasets count as extra halves of one source.
    report(df.assign(half=df["half"] + 2 * df.get("dataset", 0).fillna(0)), args.fd_lag)


if __name__ == "__main__":
    main()
