"""Oracle check of the sieve's bias correction, in the simulator.

On fresh noise with every beta zero, the bias of the uncorrected cross-fitted D
is E[D]. With weights from the other half (independent of this half's noise,
up to the 5-volume gap), E[D_half] = sum_v w_v tr(A_v Cov(b_v)), and Cov(b_v)
follows from the known noise model. Compare, in units of the SD of D over
realizations and of the pooled-AR bootstrap SE (the hybrid's SE):

- exact: mean observed D over realizations (Monte Carlo);
- oracle: the true expectation, with each realization's own weights;
- pop_sieve: the sieve as implemented with every sample moment replaced by
  its expectation (``pop_sieve_proj_half``);
- pop_yw: an earlier, wrong version of that limit (Yule-Walker on the true
  noise autocorrelation, ignoring the projection and leverage steps);
- sieve_pv, sieve_pool, sieve_rot: the sieve's expected bias (exact over the
  signs) from per-voxel, pooled, and echo-rotated ("other" half) AR fits.

- pop_fd1, fd1, fd2, fd1_pool: the low-rank-plus-diagonal noise model
  (``factor_noise``) fit to the expected (pop_) or sample projected-residual
  cross-covariances, rank 1 or 2, per voxel or with pooled AR coefficients;
  its bias follows from the trace formula. Computed on every realization.

exact - oracle checks the oracle; oracle - pop_sieve is the model-shape error;
pop_sieve - sieve_pv is the estimation error of per-voxel fits.
"""

import argparse
import logging
import time
from dataclasses import replace

import factor_noise
import numpy as np
import pandas as pd
import shift_exact
import sim
from null_construction import COND
from scipy.linalg import toeplitz
from scipy.ndimage import gaussian_filter1d

SETTINGS = {
    "v1": {},
    "shared_t2s": dict(
        temporal_ar=0.05,
        echo_corr=0.0,
        echo_sd_growth=-0.25,
        voxel_sd_spread=0.55,
        physio_frac=0.3,
        physio_spread=1.0,
        physio_ar=0.3,
        physio_profile="t2s",
    ),
}


class EyeSigns:
    """Stand-in rng: one draw per time point, each with a single +1 sign.

    The sieve's noise betas are linear in the signs, so the sum of the noise-only
    quadratic forms over these draws is their expectation over Rademacher signs.
    """

    def choice(self, values, size):  # noqa: U100
        """Return the identity: draw t flips only time point t."""
        n_draws, n_t = size
        assert n_draws == n_t
        return np.eye(n_t)


def spatial_var(shape, sigma, mask):
    """Per-voxel variance of smoothed unit white noise, normalized to mean 1."""
    var = np.ones(shape)
    for axis, n in enumerate(shape):
        kern = gaussian_filter1d(np.eye(n), sigma, axis=0)
        v_axis = np.sum(kern**2, axis=1)
        idx = [None] * len(shape)
        idx[axis] = slice(None)
        var = var * v_axis[tuple(idx)]

    var = var[mask]
    return var / var.mean()


def noise_parts(cond, ds, scale):
    """Echo covariance of the two noise parts at each voxel: (A, rho_a), (B, rho_b)."""
    mask, t2s, tes, fields = ds["mask"], ds["t2s_map"], ds["tes"], ds["noise_fields"]
    n_e = cond.n_echos
    g = spatial_var(cond.shape, cond.spatial_sigma, mask) if cond.spatial_sigma > 0 else 1.0
    vsd = fields["voxel_sd"] if fields["voxel_sd"] is not None else np.ones(mask.sum())
    sd = 1 + cond.echo_sd_growth * np.linspace(0, 1, n_e)
    corr = np.full((n_e, n_e), cond.echo_corr)
    np.fill_diagonal(corr, 1.0)
    m = sd[:, None] * corr * sd[None, :]
    a = (scale**2 * vsd**2 * g)[:, None, None] * m[None]
    b = np.zeros_like(a)
    if cond.physio_frac > 0:
        profile = np.exp(-tes[None, :] / t2s[:, None])
        if cond.physio_profile == "t2s":
            profile = tes[None, :] * profile

        profile /= np.linalg.norm(profile, axis=1, keepdims=True)
        amp = fields["physio_amp"] * np.sqrt(cond.physio_frac * np.sum(sd**2))
        b = (scale**2 * vsd**2 * amp**2)[:, None, None] * np.einsum(
            "ve,vf->vef",
            profile,
            profile,
        )

    return (a, cond.temporal_ar), (b, cond.physio_ar)


def cov_at_lag(parts, lag):
    """Echo cross-covariance (V, E, E) at a time lag."""
    return sum(mat * rho ** abs(lag) for mat, rho in parts)


def oracle_half(parts, design, weights, aop):
    """Return the true E[D] for one half: sum_v w_v sum_parts tr(A_v Mat_v) q_c(rho)."""
    n_t = design.shape[0]
    out = 0.0
    for mat, rho in parts:
        r = toeplitz(rho ** np.arange(n_t))
        q = np.einsum("tc,ts,sc->c", design, r, design)
        tr = np.einsum("vef,vfe->v", aop, mat)
        out = out + np.sum(weights * tr[:, None], axis=0) * q

    return out


def pop_sieve_half(parts, design, weights, aop, order=2, comp_chunk=12):
    """E[D] under the per-echo AR(2) sieve fit to the true autocorrelations."""
    n_v, n_e = parts[0][0].shape[:2]
    gam = [cov_at_lag(parts, k) for k in range(order + 1)]
    diag = np.stack([np.einsum("vee->ve", gm) for gm in gam], axis=-1)  # V, E, 3
    rho1, rho2 = diag[..., 1] / diag[..., 0], diag[..., 2] / diag[..., 0]
    phi2 = (rho2 - rho1**2) / (1 - rho1**2)
    phi1 = rho1 * (1 - phi2)
    phi = np.stack([phi1, phi2], axis=-1)  # V, E, 2
    coef = np.concatenate([np.ones((n_v, n_e, 1)), -phi], axis=-1)  # a_e: 1, -phi1, -phi2
    sigma_u = np.zeros((n_v, n_e, n_e))
    for j in range(order + 1):
        for k in range(order + 1):
            sigma_u += coef[:, :, None, j] * coef[:, None, :, k] * gam[abs(k - j)]

    n_t = design.shape[0]
    ones = np.ones((n_v, n_e, n_t))
    out = np.zeros(design.shape[1])
    for c0 in range(0, design.shape[1], comp_chunk):
        cs = slice(c0, c0 + comp_chunk)
        g = sim.sieve_noise_betas(ones, phi, ones[..., :order], design[:, cs], np.eye(n_t))
        x1 = np.einsum("tvec,tvfc->vefc", g[order:], g[order:], optimize=True)
        x0 = np.einsum("tvec,tvfc->vefc", g[:order], g[:order], optimize=True)
        e_q = np.einsum("vef,vefc->vc", aop * sigma_u, x1) + np.einsum(
            "vef,vefc->vc",
            aop * gam[0],
            x0,
        )
        out[cs] = np.sum(weights[:, cs] * e_q, axis=0)

    return out


def pop_sieve_proj_half(parts, mixing_seg, weights, aop, comp_chunk=12):
    """E[D] under the sieve as implemented, with each sample moment replaced by its mean.

    Follows ``segment_bootstrap`` (sieve_pc, AR(2), leverage adjustment): the AR
    coefficients are the grid fit of ``fit_ar_projected`` to the expected
    projected-residual autocorrelations (all true lags pass through
    ``residual_lag_operator``); the innovations are the AR-filtered,
    leverage-adjusted residuals, rescaled to the fitted innovation variance; the
    start values are the first two adjusted residuals, rescaled to gamma0. Every
    product of residuals is replaced by its expectation, and each rescaling by a
    ratio of expectations. What is left out is the sampling error of those
    moments (and the non-linearity it passes through), i.e. estimation.
    """
    order = 2
    n_t, n_c = mixing_seg.shape
    n_v, n_e = parts[0][0].shape[:2]
    design = mixing_seg @ np.linalg.inv(mixing_seg.T @ mixing_seg)
    q = np.eye(n_t) - mixing_seg @ np.linalg.pinv(mixing_seg)
    lev = np.einsum("tc,tc->t", mixing_seg, design)
    dsc = 1 / np.sqrt(1 - lev)
    # E[radj_e radj_f'] = sum_parts Mat[e, f] * Madj_part (T x T).
    madj = [
        dsc[:, None] * (q @ toeplitz(rho ** np.arange(n_t)) @ q) * dsc[None, :] for _, rho in parts
    ]
    mats = [mat for mat, _ in parts]

    # AR fit: expected residual autocovariances at lags 0..2, then the grid match.
    a_op = sim.residual_lag_operator(mixing_seg, order)
    diag_mats = [np.einsum("vee->ve", mat) for mat in mats]
    ec = sum(
        dm[..., None] * (a_op @ (rho ** np.arange(n_t)))[None, None, :]
        for dm, (_, rho) in zip(diag_mats, parts)
    )  # V, E, 3
    obs_ratio = (ec[..., 1:] / ec[..., :1]).reshape(-1, order)
    grid = sim.ar_grid(order)
    rho_g = sim.ar_acf(grid, n_t)
    pred = rho_g @ a_op.T
    pred_ratio = pred[:, 1:] / pred[:, :1]
    best = np.empty(len(obs_ratio), dtype=int)
    for s0 in range(0, len(obs_ratio), 500):
        dist = np.sum((obs_ratio[s0 : s0 + 500, None, :] - pred_ratio[None]) ** 2, axis=2)
        best[s0 : s0 + 500] = np.argmin(dist, axis=1)

    phi = grid[best].reshape(n_v, n_e, order)
    gamma0 = ec[..., 0] / pred[best, 0].reshape(n_v, n_e)
    sigma2 = gamma0 * (1 - np.sum(grid[best] * rho_g[best, 1 : order + 1], axis=1)).reshape(
        n_v,
        n_e,
    )

    # Expected innovation products, t >= 2: sum_{j,l} a_ej a_fl E[radj_e,t-j radj_f,t-l].
    coef = np.concatenate([np.ones((n_v, n_e, 1)), -phi], axis=-1)  # V, E, 3
    ts = np.arange(order, n_t)
    u = np.zeros((n_v, n_e, n_e, n_t))
    for mat, ma in zip(mats, madj):
        s = np.stack(
            [np.stack([ma[ts - j, ts - k] for k in range(order + 1)]) for j in range(order + 1)]
        )  # 3, 3, T - 2
        u[..., order:] += mat[..., None] * np.einsum("vej,vfl,jlt->veft", coef, coef, s)
        u[..., :order] += mat[..., None] * np.diag(ma)[None, None, None, :order]

    innov_var = np.einsum("veet->vet", u[..., order:]).mean(axis=-1)  # V, E
    radj_var = sum(dm[..., None] * np.diag(ma)[None, None, :] for dm, ma in zip(diag_mats, madj))
    k = np.sqrt(sigma2 / innov_var)
    k0 = np.sqrt(gamma0 / radj_var.mean(axis=-1))
    u[..., order:] *= (k[:, :, None] * k[:, None, :])[..., None]
    u[..., :order] *= (k0[:, :, None] * k0[:, None, :])[..., None]

    ones = np.ones((n_v, n_e, n_t))
    out = np.zeros(n_c)
    for c0 in range(0, n_c, comp_chunk):
        cs = slice(c0, c0 + comp_chunk)
        g = sim.sieve_noise_betas(ones, phi, ones[..., :order], design[:, cs], np.eye(n_t))
        e_nb = np.einsum("veft,tvec,tvfc->vefc", u, g, g, optimize=True)
        e_q = np.einsum("vef,vefc->vc", aop, e_nb)
        out[cs] = np.sum(weights[:, cs] * e_q, axis=0)

    return out


def sieve_half(null_seg, mixing_seg, weights, ops, pool, rot=False):
    """Return the sieve's expected noise-only D for one half (exact over the signs)."""
    n_t = null_seg.shape[2]
    res = sim.segment_bootstrap(
        null_seg,
        mixing_seg,
        weights,
        ops,
        {},
        EyeSigns(),
        n_t,
        2,
        False,
        resample="sieve_pc",
        ar_order=2,
        leverage_adjust=True,
        ar_pool=pool,
        comp_chunk=12,
        echo_rotate=rot,
    )
    return res[4]["d"].sum(axis=0)


def hybrid_se(null, mixing, t2s, tes, rng, n_boot):
    """Return the hybrid's SE, which comes from the pooled-AR draws."""
    res = sim.bootstrap_tests(
        null,
        mixing,
        t2s,
        {},
        tes,
        rng,
        n_boot,
        weight_fn=sim.omega_weights,
        gap=shift_exact.GAP,
        comp_chunk=10,
        ar_pool=True,
    )
    return res["d_se"]


# Low-rank-plus-diagonal model variants: key -> (rank, pool, population fit).
FD_VARIANTS = {
    "pop_fd1": (1, False, True),
    "fd1": (1, False, False),
    "fd2": (2, False, False),
    "fd1_pool": (1, True, False),
}


def run_dataset(i_ds, name, cond, args, rng):
    """Run every estimator on one simulated dataset; return one row per component."""
    ds = sim.simulate(cond, rng)
    mixing, t2s, tes = ds["mixing"], ds["t2s_map"], ds["tes"]
    n_t, n_c = mixing.shape
    ops = sim.projection_ops(*sim.bases(t2s, tes))
    aop = ops["s0"] - ops["t2"]
    scale = np.abs(ds["betas"]).mean() / cond.snr
    parts = noise_parts(cond, ds, scale)
    first, second = shift_exact.halves(n_t)
    designs = {
        s.start: sim.fit_full_model(np.zeros((1, 1, s.stop - s.start)), mixing[s])[3]
        for s in (first, second)
    }

    sieve_keys = ["pop_yw", "pop_sieve", "sieve_pv", "sieve_pool", "sieve_rot"]
    keys = ["exact", "oracle"] + list(FD_VARIANTS) + ([] if args.skip_sieve else sieve_keys)
    vals = {k: [] for k in keys}
    boot_se = []
    lag = args.fd_lag
    fd_h = {s.start: factor_noise.lag_table(mixing[s], lag) for s in (first, second)}
    fd_q = {s.start: factor_noise.q_table(designs[s.start]) for s in (first, second)}
    fd_cpop = {
        s.start: factor_noise.expected_crosscov(parts, mixing[s], lag) for s in (first, second)
    }
    t0 = time.perf_counter()
    for i_r in range(args.n_real):
        null = scale * sim.make_noise(cond, rng, ds["mask"], t2s, tes, fields=ds["noise_fields"])
        w = {
            s.start: sim.omega_weights(null[:, :, s], mixing[s], t2s, tes) for s in (first, second)
        }
        pairs = [(second, w[first.start]), (first, w[second.start])]
        vals["exact"].append(shift_exact.observed_d(null, mixing, t2s, tes, ops))
        vals["oracle"].append(
            np.mean([oracle_half(parts, designs[s.start], wt, aop) for s, wt in pairs], axis=0)
        )
        cfd = {
            s.start: factor_noise.sample_crosscov(
                sim.fit_full_model(null[:, :, s], mixing[s])[2], lag
            )
            for s in (first, second)
        }
        for key, (rank, pool, pop) in FD_VARIANTS.items():
            src = fd_cpop if pop else cfd
            vals[key].append(
                np.mean(
                    [
                        factor_noise.factor_bias_half(
                            src[s.start],
                            fd_h[s.start],
                            fd_q[s.start],
                            wt,
                            aop,
                            rank=rank,
                            pool=pool,
                        )
                        for s, wt in pairs
                    ],
                    axis=0,
                )
            )

        if i_r >= args.n_sieve:
            continue

        if args.skip_sieve:
            boot_se.append(hybrid_se(null, mixing, t2s, tes, rng, args.n_boot))
            continue

        vals["pop_yw"].append(
            np.mean([pop_sieve_half(parts, designs[s.start], wt, aop) for s, wt in pairs], 0)
        )
        vals["pop_sieve"].append(
            np.mean([pop_sieve_proj_half(parts, mixing[s], wt, aop) for s, wt in pairs], 0)
        )
        for key, pool in (("sieve_pv", False), ("sieve_pool", True)):
            vals[key].append(
                np.mean(
                    [sieve_half(null[:, :, s], mixing[s], wt, ops, pool) for s, wt in pairs],
                    axis=0,
                )
            )

        basis = {
            s.start: sim.echo_eigenbasis(sim.fit_full_model(null[:, :, s], mixing[s])[2])
            for s in (first, second)
        }
        other = {second.start: basis[first.start], first.start: basis[second.start]}
        vals["sieve_rot"].append(
            np.mean(
                [
                    sieve_half(null[:, :, s], mixing[s], wt, ops, False, other[s.start])
                    for s, wt in pairs
                ],
                axis=0,
            )
        )
        boot_se.append(hybrid_se(null, mixing, t2s, tes, rng, args.n_boot))

    vals = {k: np.array(v) for k, v in vals.items()}
    sd = vals["exact"].std(axis=0, ddof=1)
    se = np.mean(boot_se, axis=0)
    n_s = args.n_sieve
    rows = []
    for c in range(n_c):
        row = {"setting": name, "dataset": i_ds, "component": c, "exact_sd": sd[c], "se": se[c]}
        for k in keys:
            row[f"{k}_mean"] = vals[k][:, c].mean()

        # Paired with the same realizations (and weights) as the sieve runs.
        row["oracle_sub_mean"] = vals["oracle"][:n_s, c].mean()
        # Spread of the model's bias estimate over realizations, and of the
        # corrected D (observed - estimate), against the SD of D itself.
        row["fd1_sd"] = vals["fd1"][:, c].std(ddof=1)
        row["dcorr_fd1_sd"] = (vals["exact"][:, c] - vals["fd1"][:, c]).std(ddof=1)
        row["dcorr_oracle_sd"] = (vals["exact"][:, c] - vals["oracle"][:, c]).std(ddof=1)
        rows.append(row)

    print(f"{name} dataset {i_ds}: {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


DIFFS = {
    "exact - oracle": ("exact", "oracle"),
    "oracle - pop_sieve (model shape)": ("oracle_sub", "pop_sieve"),
    "pop_sieve - sieve_pv (estimation)": ("pop_sieve", "sieve_pv"),
    "oracle - sieve_pv (total)": ("oracle_sub", "sieve_pv"),
    "oracle - sieve_pool": ("oracle_sub", "sieve_pool"),
    "oracle - sieve_rot": ("oracle_sub", "sieve_rot"),
    "pop_yw - pop_sieve": ("pop_yw", "pop_sieve"),
    "oracle - pop_fd1 (model shape)": ("oracle", "pop_fd1"),
    "pop_fd1 - fd1 (estimation)": ("pop_fd1", "fd1"),
    "oracle - fd1 (total)": ("oracle", "fd1"),
    "oracle - fd2": ("oracle", "fd2"),
    "oracle - fd1_pool": ("oracle", "fd1_pool"),
}


def report(df):
    """Print the differences in SD and bootstrap-SE units, by setting."""
    diffs = {k: v for k, v in DIFFS.items() if all(f"{x}_mean" in df for x in v)}
    for unit, col in (("SD of D over realizations", "exact_sd"), ("bootstrap SE", "se")):
        print(f"===== units: {unit}")
        zdf = df[["setting", "dataset"]].copy()
        for label, (a, b) in diffs.items():
            zdf[label] = (df[f"{a}_mean"] - df[f"{b}_mean"]) / df[col]

        per = zdf.groupby(["setting", "dataset"]).mean()
        for name, g in per.groupby(level="setting"):
            print(f"--- {name} (mean over datasets; SE over datasets in parentheses)")
            for label in diffs:
                d = g[label]
                print(f"  {label:36s} {d.mean():+.3f} ({d.std(ddof=1) / np.sqrt(len(d)):.3f})")

    by = df["setting"]
    print(
        "mean SD / SE by setting:",
        (df["exact_sd"] / df["se"]).groupby(by).mean().round(3).to_dict(),
    )
    print(
        "SD of fd1's estimate / SD of D:",
        (df["fd1_sd"] / df["exact_sd"]).groupby(by).mean().round(3).to_dict(),
    )
    print(
        "SD of D - fd1 / SD of D - oracle:",
        (df["dcorr_fd1_sd"] / df["dcorr_oracle_sd"]).groupby(by).mean().round(3).to_dict(),
    )


def main():
    """Run the oracle check and write one TSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_tsv")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--n-datasets", type=int, default=6)
    parser.add_argument("--n-real", type=int, default=100)
    parser.add_argument("--n-sieve", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fd-lag", type=int, default=5)
    parser.add_argument(
        "--skip-sieve",
        action="store_true",
        help=(
            "Skip the sieve variants (they draw no random numbers, so the datasets, "
            "realizations and bootstrap SEs match a full run with the same seed)."
        ),
    )
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rng = np.random.default_rng(args.seed)
    rows = []
    for name in args.settings:
        cond = replace(COND, **SETTINGS[name])
        for i_ds in range(args.n_datasets):
            rows.extend(run_dataset(i_ds, name, cond, args, rng))
            df = pd.DataFrame(rows)
            df.to_csv(args.out_tsv, sep="\t", index=False)

    report(df)


if __name__ == "__main__":
    main()
