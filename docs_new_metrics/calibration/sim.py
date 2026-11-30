"""Simulated multi-echo data and candidate tests for null calibration.

This module backs ``run_calibration.py``. It simulates multi-echo data in the time
domain with known component echo profiles, then evaluates:

- Q1: is a component's echo profile more S0-like or more T2*-like? The estimand is
  the weighted contrast D = sum_v w_v (SSR_S0,v - SSR_T2*,v) of single-basis
  explained sums of squares, plus the Shapley (LMG) T2* share of the full model's
  explained sum of squares.
- Q2: does the local T2* map explain the echo profiles better than a control map
  that keeps only broad spatial and tissue structure? The estimand is the weighted
  gain Delta = sum_v w_v (SSR_full(local) - SSR_full(control)).

All proposed tests are *conditional*: the mixing matrix, the spatial weights, and the
T2* map are held fixed. Bias and standard errors come from one moving-block bootstrap
of the full-model residuals over time, which keeps the residuals' spatial, echo, and
temporal correlation. The bootstrap also evaluates two baselines: the analytic
same-time bias correction, and (for Q2) surrogate T2* maps.

See ``docs_new_metrics/calibrated_null_plan.md`` for the reasoning.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy.ndimage import gaussian_filter

from tedana.metrics import dependence

TES = np.array([0.0142, 0.03893, 0.06366, 0.08839, 0.11312])


@dataclass
class Condition:
    """One simulation condition."""

    name: str
    shape: tuple = (16, 16, 10)
    n_echos: int = 5
    n_vols: int = 200
    n_comps: int = 10
    spatial_sigma: float = 0.0  # smoothing of the noise, in voxels
    echo_sd_growth: float = 0.0  # noise SD at the last echo is (1 + growth) x the first
    echo_corr: float = 0.0  # correlation of noise across echoes
    temporal_ar: float = 0.0  # AR(1) coefficient of the noise
    # Shared ("physiological") noise, added to the noise above (the "thermal"
    # part): one AR(1) series per voxel, the same at every echo up to an echo
    # profile. ``physio_frac`` is its variance (summed over echoes) relative to
    # the thermal variance, at a voxel of median amplitude; ``physio_spread`` is
    # the log SD of that amplitude over voxels (a smooth field).
    physio_frac: float = 0.0
    physio_spread: float = 0.0
    physio_ar: float = 0.0
    physio_profile: str = "t2s"  # "t2s" (TE exp(-TE / T2*)) or "s0" (exp(-TE / T2*))
    voxel_sd_spread: float = 0.0  # log SD over voxels of a noise scale (a smooth field)
    tissue: bool = False  # T2* map has tissue classes (e.g., gray matter, white matter, CSF)
    # "independent", "shared_tissue", "local", or "boundary". "boundary" mixes
    # profiles from the local map and from the control map (tissue-aware if
    # ``tissue``) so that each component's true Q2 gain is exactly 0.
    q2_profile: str = "independent"
    q1_null: bool = True  # if True, each component's true S0-vs-T2* contrast is exactly 0
    # With ``q1_null``, multiply the null-crossing T2* scale by this: 1 is the exact
    # null; > 1 makes every component more T2*-like by a controlled amount.
    q1_ratio: float = 1.0
    snr: float = 1.0
    # If True, every true beta is zero (the noise level is kept), as in the
    # real-data residual null.
    zero_signal: bool = False
    # Echo times in seconds; if None, the first ``n_echos`` of ``TES`` (PAFIN's).
    tes: tuple = None


def smooth_field(rng, shape, sigma):
    """Return a zero-mean, unit-variance Gaussian random field."""
    field = rng.standard_normal(shape)
    if sigma > 0:
        field = gaussian_filter(field, sigma)

    return (field - field.mean()) / field.std()


def make_mask(shape):
    """Return an ellipsoidal brain-like mask."""
    grid = np.indices(shape).astype(float)
    center = (np.array(shape) - 1) / 2
    radius = np.array(shape) / 2.2
    dist = sum(((grid[i] - center[i]) / radius[i]) ** 2 for i in range(3))
    return dist <= 1


def make_t2s_map(rng, shape, mask, tissue, tissue_labels=None):
    """Return a T2* map in seconds, with optional tissue classes."""
    base = 0.045 + 0.008 * smooth_field(rng, shape, 2.0)
    if tissue:
        if tissue_labels is None:
            tissue_labels = np.digitize(smooth_field(rng, shape, 3.0), [-0.6, 0.9])

        base = base + np.array([0.0, -0.008, 0.035])[tissue_labels]

    return np.clip(base, 0.015, 0.2)[mask], tissue_labels


def bases(t2s, tes):
    """Return normalized S0 and T2* basis functions, each (n_voxels, n_echos)."""
    phi_s0 = np.exp(-tes[None, :] / t2s[:, None])
    phi_t2 = phi_s0 * tes[None, :] / t2s[:, None] ** 2
    phi_s0 = phi_s0 / np.linalg.norm(phi_s0, axis=1, keepdims=True)
    phi_t2 = phi_t2 / np.linalg.norm(phi_t2, axis=1, keepdims=True)
    return phi_s0, phi_t2


def true_contrast(betas, phi_s0, phi_t2):
    """Return the weighted S0-vs-T2* contrast D for noiseless betas (n_voxels, n_echos)."""
    weights = betas.mean(axis=1) ** 2
    f_s0 = np.sum(phi_s0 * betas, axis=1) ** 2
    f_t2 = np.sum(phi_t2 * betas, axis=1) ** 2
    return np.sum(weights * (f_s0 - f_t2))


def true_gain(betas, p_local, p_control):
    """Return the weighted Q2 gain Delta for noiseless betas (n_voxels, n_echos).

    ``p_local`` and ``p_control`` are the full-model projections (V, E, E) of the
    local and control T2* maps.
    """
    weights = betas.mean(axis=1) ** 2
    ssr_local = np.einsum("ve,vef,vf->v", betas, p_local, betas)
    ssr_control = np.einsum("ve,vef,vf->v", betas, p_control, betas)
    return np.sum(weights * (ssr_local - ssr_control))


def simulate(cond, rng):
    """Simulate one dataset.

    Returns
    -------
    dict
        ``data`` (V, E, T), ``mixing`` (T, C), ``betas`` (V, E, C) true betas,
        ``t2s_map`` (V,), ``mask`` (X, Y, Z) bool, ``tes`` (E,), and
        ``d_true`` (C,) true contrasts.
    """
    tes = TES[: cond.n_echos] if cond.tes is None else np.asarray(cond.tes, dtype=float)
    if len(tes) != cond.n_echos:
        raise ValueError(f"{cond.name}: {len(tes)} echo times for n_echos={cond.n_echos}.")

    mask = make_mask(cond.shape)
    n_vox = int(mask.sum())
    t2s_map, labels = make_t2s_map(rng, cond.shape, mask, cond.tissue)

    # T2* field that generates the echo profiles.
    if cond.q2_profile == "boundary":
        if cond.q1_null:
            raise ValueError("q2_profile='boundary' requires q1_null=False.")

        t2s_control = control_map(t2s_map, mask, labels[mask] if cond.tissue else None)
        phi_s0_c, phi_t2_c = bases(t2s_control, tes)
        p_local = projection_ops(*bases(t2s_map, tes))["full"]
        p_control = projection_ops(phi_s0_c, phi_t2_c)["full"]
        t2s_profile = t2s_map
    elif cond.q2_profile == "local":
        t2s_profile = t2s_map
    elif cond.q2_profile == "shared_tissue":
        t2s_profile, _ = make_t2s_map(rng, cond.shape, mask, True, tissue_labels=labels)
    else:
        t2s_profile, _ = make_t2s_map(rng, cond.shape, mask, cond.tissue)

    phi_s0, phi_t2 = bases(t2s_profile, tes)
    # The tests estimate the contrast with the T2* map's bases, so the true contrast
    # (and the exact Q1 null) is defined with those bases.
    phi_s0_map, phi_t2_map = bases(t2s_map, tes)

    betas = np.zeros((n_vox, cond.n_echos, cond.n_comps))
    d_true = np.zeros(cond.n_comps)
    for i_comp in range(cond.n_comps):
        for _ in range(100):
            # Spatially concentrated component amplitude maps.
            amp = np.exp(1.5 * smooth_field(rng, cond.shape, 2.0))[mask]
            amp_s0 = amp * (1 + 0.3 * smooth_field(rng, cond.shape, 2.0)[mask])
            amp_t2 = amp * (1 + 0.3 * smooth_field(rng, cond.shape, 2.0)[mask])

            def contrast(scale, amp_s0=amp_s0, amp_t2=amp_t2):
                b = amp_s0[:, None] * phi_s0 + scale * amp_t2[:, None] * phi_t2
                return true_contrast(b, phi_s0_map, phi_t2_map)

            if not cond.q1_null:
                scale = rng.uniform(0.2, 3.0)
                break

            # With mismatched profile and map T2*, some amplitude draws have no exact
            # null crossing; redraw those.
            if np.sign(contrast(1e-3)) != np.sign(contrast(1e3)):
                scale = cond.q1_ratio * optimize.brentq(contrast, 1e-3, 1e3)
                break
        else:
            raise RuntimeError("Could not draw a component with an exact Q1 null.")

        b = amp_s0[:, None] * phi_s0 + scale * amp_t2[:, None] * phi_t2
        if cond.q2_profile == "boundary":
            # b lies in the local map's span (gain >= 0) and b_c in the control map's
            # (gain <= 0), so some mixture of the two has a gain of exactly 0.
            b_c = amp_s0[:, None] * phi_s0_c + scale * amp_t2[:, None] * phi_t2_c

            def gain(frac, b=b, b_c=b_c):
                return true_gain((1 - frac) * b + frac * b_c, p_local, p_control)

            frac = optimize.brentq(gain, 0.0, 1.0)
            b = (1 - frac) * b + frac * b_c

        betas[:, :, i_comp] = b
        d_true[i_comp] = true_contrast(b, phi_s0_map, phi_t2_map)

    # Component time courses: smooth, standardized, mildly correlated with each other.
    mixing = np.stack(
        [gaussian_filter(rng.standard_normal(cond.n_vols), 1.0) for _ in range(cond.n_comps)],
        axis=1,
    )
    mixing = (mixing - mixing.mean(0)) / mixing.std(0)

    fields = noise_fields(cond, rng, mask)
    noise = make_noise(cond, rng, mask, t2s_map, tes, fields=fields)
    scale = np.abs(betas).mean() / cond.snr
    if cond.zero_signal:
        betas[:] = 0.0
        d_true[:] = 0.0

    data = np.einsum("vec,tc->vet", betas, mixing) + scale * noise
    return {
        "data": data,
        "mixing": mixing,
        "betas": betas,
        "t2s_map": t2s_map,
        "mask": mask,
        "tissue_labels": None if labels is None else labels[mask],
        "tes": tes,
        "d_true": d_true,
        "noise_fields": fields,
    }


def noise_fields(cond, rng, mask):
    """Draw the voxel-dependent parts of the noise model: they belong to a dataset.

    Returns a dict with ``physio_amp`` (V,), the shared noise's amplitude at each
    voxel (relative to the median voxel), and ``voxel_sd`` (V,), a noise scale;
    each is None when its setting is off.
    """
    fields = {"physio_amp": None, "voxel_sd": None}
    if cond.physio_frac > 0:
        field = smooth_field(rng, cond.shape, 2.0)[mask]
        fields["physio_amp"] = np.exp(cond.physio_spread * field)

    if cond.voxel_sd_spread > 0:
        field = smooth_field(rng, cond.shape, 2.0)[mask]
        fields["voxel_sd"] = np.exp(cond.voxel_sd_spread * field)

    return fields


def make_noise(cond, rng, mask, t2s_map=None, tes=None, fields=None):
    """Return noise (V, E, T) with spatial, echo, and temporal structure.

    ``t2s_map`` (V,) and ``tes`` (E,), in seconds, are needed only for the shared
    noise's echo profile (``cond.physio_frac > 0``). ``fields`` (from
    ``noise_fields``) fixes the voxel-dependent parts, so that repeated calls are
    new realizations of one dataset's noise; if None, they are drawn anew.
    """
    if fields is None:
        fields = noise_fields(cond, rng, mask)

    n_e, n_t = cond.n_echos, cond.n_vols
    white = rng.standard_normal((*cond.shape, n_e, n_t))

    if cond.temporal_ar > 0:
        for t in range(1, n_t):
            white[..., t] = (
                cond.temporal_ar * white[..., t - 1]
                + np.sqrt(1 - cond.temporal_ar**2) * white[..., t]
            )

    if cond.spatial_sigma > 0:
        for e in range(n_e):
            for t in range(n_t):
                white[..., e, t] = gaussian_filter(white[..., e, t], cond.spatial_sigma)

    noise = white[mask]  # V, E, T
    noise = noise / noise.std()

    corr = np.full((n_e, n_e), cond.echo_corr)
    np.fill_diagonal(corr, 1.0)
    noise = np.einsum("ef,vft->vet", np.linalg.cholesky(corr), noise)
    sd = 1 + cond.echo_sd_growth * np.linspace(0, 1, n_e)
    noise = noise * sd[None, :, None]

    if cond.physio_frac > 0:
        if t2s_map is None or tes is None:
            raise ValueError("Shared noise needs t2s_map and tes.")

        n_v = noise.shape[0]
        shared = rng.standard_normal((n_v, n_t))
        for t in range(1, n_t):
            shared[:, t] = (
                cond.physio_ar * shared[:, t - 1] + np.sqrt(1 - cond.physio_ar**2) * shared[:, t]
            )

        tes = np.asarray(tes, dtype=float)
        profile = np.exp(-tes[None, :] / t2s_map[:, None])
        if cond.physio_profile == "t2s":
            profile = tes[None, :] * profile
        elif cond.physio_profile != "s0":
            raise ValueError(f"Unknown physio_profile {cond.physio_profile!r}.")

        profile /= np.linalg.norm(profile, axis=1, keepdims=True)
        amp = fields["physio_amp"] * np.sqrt(cond.physio_frac * np.sum(sd**2))
        noise = noise + amp[:, None, None] * profile[:, :, None] * shared[:, None, :]

    if cond.voxel_sd_spread > 0:
        noise = noise * fields["voxel_sd"][:, None, None]

    return noise


# ---------------------------------------------------------------------------
# Estimation pieces
# ---------------------------------------------------------------------------


def fit_full_model(data, mixing):
    """Fit every echo on the full mixing matrix, as tedana does.

    Returns
    -------
    betas : (V, E, C)
    fitted : (V, E, T)
    resid : (V, E, T)
    design : (T, C)
        ``M (M'M)^-1``, so that ``betas = data @ design``.
    """
    design = mixing @ np.linalg.inv(mixing.T @ mixing)
    betas = np.einsum("vet,tc->vec", data, design)
    fitted = np.einsum("vec,tc->vet", betas, mixing)
    return betas, fitted, data - fitted, design


def weights_from_betas(betas):
    """Data-derived weights, mimicking tedana's ``map weight ** 2``."""
    return betas.mean(axis=1) ** 2


def omega_weights(data, mixing, t2s_map, tes, kind="kr"):
    """Voxel weights of the kappa/rho-form contrast, from one segment's data alone.

    ``w`` is tedana's map weight squared: ``calculate_weights`` of the optimally
    combined data (T2*-weighted echo average with ``t2s_map``) on the mixing
    matrix. With single-basis fits of the echo betas ``b`` on the T2* map's bases,
    ``SSE_k = ||b||^2 - SSR_k``, floored at ``||b||^2 (E - 1) / (500 + E - 1)``
    (tedana's F cap of 500).

    - ``kind="kr"``: ``omega = (E - 1) w ||b||^2 / (SSE_T2 SSE_S0)``, so that
      ``sum omega (SSR_T2 - SSR_S0) / sum w`` is kappa - rho with uncapped F.
    - ``kind="c"``: ``omega = w / ||b||^2`` (scale-free).

    Returns
    -------
    (V, C) array
    """
    data = data - data.mean(axis=2, keepdims=True)
    mixing = mixing - mixing.mean(axis=0)
    n_echo = len(tes)
    w_oc = tes[None, :] * np.exp(-tes[None, :] / t2s_map[:, None])
    w_oc = w_oc / w_oc.sum(axis=1, keepdims=True)
    optcom = np.einsum("ve,vet->vt", w_oc, data)
    w = dependence.calculate_weights(data_optcom=optcom, mixing=mixing) ** 2
    betas = fit_full_model(data, mixing)[0]
    alpha = np.sum(betas**2, axis=1)
    if kind == "c":
        return w / alpha

    if kind != "kr":
        raise ValueError(f"Unknown kind: {kind}")

    ops = projection_ops(*bases(t2s_map, tes))
    ssr0 = np.einsum("vec,vef,vfc->vc", betas, ops["s0"], betas, optimize=True)
    ssr2 = np.einsum("vec,vef,vfc->vc", betas, ops["t2"], betas, optimize=True)
    floor = alpha * (n_echo - 1) / (500 + n_echo - 1)
    sse0 = np.maximum(alpha - ssr0, floor)
    sse2 = np.maximum(alpha - ssr2, floor)
    return (n_echo - 1) * w * alpha / (sse2 * sse0)


def fieller(num, den, v_num, v_den, cov, z):
    """Fieller interval for ``num / den``, elementwise.

    Returns (lo, hi), NaN where the interval is unbounded (``den`` is not
    significantly nonzero at ``z``).
    """
    a = den**2 - z**2 * v_den
    b = num * den - z**2 * cov
    c = num**2 - z**2 * v_num
    disc = b**2 - a * c
    ok = (a > 0) & (disc >= 0)
    root = np.sqrt(np.where(ok, disc, 0.0))
    a_safe = np.where(ok, a, 1.0)
    lo = np.where(ok, (b - root) / a_safe, np.nan)
    hi = np.where(ok, (b + root) / a_safe, np.nan)
    return lo, hi


def projection_ops(phi_s0, phi_t2):
    """Projection matrices (V, E, E) for the S0-only, T2*-only, and full models.

    Projections do not depend on the scale of the bases, so the estimands are
    invariant to how the bases are scaled.
    """
    p_s0 = np.einsum("ve,vf->vef", phi_s0, phi_s0) / np.sum(phi_s0**2, axis=1)[:, None, None]
    p_t2 = np.einsum("ve,vf->vef", phi_t2, phi_t2) / np.sum(phi_t2**2, axis=1)[:, None, None]
    x = np.stack([phi_s0, phi_t2], axis=2)  # V, E, 2
    xtx_inv = np.linalg.inv(np.einsum("vei,vej->vij", x, x))
    p_full = np.einsum("vei,vij,vfj->vef", x, xtx_inv, x)
    return {"s0": p_s0, "t2": p_t2, "full": p_full}


def control_map(t2s_map, mask, tissue_labels=None, sigma=3.0):
    """Return a control T2* map with only broad spatial (and tissue) structure.

    The map is smoothed by normalized convolution within the mask. If tissue labels
    are given, each tissue class is smoothed separately, so tissue boundaries and
    tissue means are kept and only finer local variation is removed.
    """
    groups = np.zeros(len(t2s_map), dtype=int) if tissue_labels is None else tissue_labels
    out = np.empty_like(t2s_map)
    for group in np.unique(groups):
        in_group = groups == group
        sel = np.zeros(mask.shape, dtype=bool)
        sel[mask] = in_group
        vol = np.zeros(mask.shape)
        vol[sel] = t2s_map[in_group]
        num = gaussian_filter(vol, sigma)
        den = gaussian_filter(sel.astype(float), sigma)
        out[in_group] = num[sel] / den[sel]

    return out


def weighted_ssr(betas, weights, ops):
    """Weighted explained sums of squares per component, for each model in ``ops``.

    ``betas`` is (V, E, C), or (B, V, E, C) for B draws at once.
    """
    return {
        key: np.sum(
            weights * np.einsum("...vec,vef,...vfc->...vc", betas, proj, betas, optimize=True),
            axis=-2,
        )
        for key, proj in ops.items()
    }


def estimands(ssr, ssr_controls):
    """Map weighted SSRs to the Q1 and Q2 estimands (all per component)."""
    out = {
        "d": ssr["s0"] - ssr["t2"],
        # Denominator of the normalized contrast delta = -d / m.
        "m": ssr["s0"] + ssr["t2"],
        # Two-predictor Shapley (LMG) contribution of the T2* basis.
        "share_t2": 0.5 * (ssr["t2"] + ssr["full"] - ssr["s0"]),
        "full": ssr["full"],
    }
    for name, ssr_c in ssr_controls.items():
        out[f"delta_{name}"] = ssr["full"] - ssr_c["full"]

    return out


def all_estimands(betas, weights, ops, ops_controls):
    """Compute every estimand for one set of betas."""
    ssr_controls = {name: weighted_ssr(betas, weights, o) for name, o in ops_controls.items()}
    return estimands(weighted_ssr(betas, weights, ops), ssr_controls)


def conditional_truth(betas_true, weights, t2s_map, controls, tes):
    """Estimands evaluated on the true betas with the observed weights."""
    ops = projection_ops(*bases(t2s_map, tes))
    ops_controls = {name: projection_ops(*bases(c, tes)) for name, c in controls.items()}
    out = all_estimands(betas_true, weights, ops, ops_controls)
    out["frac_t2"] = out["share_t2"] / out["full"]
    return out


def block_indices(rng, n_t, block, circular=False):
    """Return resampled time indices for one block-bootstrap draw.

    Moving blocks start anywhere a full block fits, so the first and last
    ``block - 1`` time points are drawn less often than the rest. Circular blocks
    wrap around the end, so every time point is drawn equally often.
    """
    n_blocks = int(np.ceil(n_t / block))
    if circular:
        starts = rng.integers(0, n_t, n_blocks)
        return ((starts[:, None] + np.arange(block)[None, :]) % n_t).ravel()[:n_t]

    starts = rng.integers(0, n_t - block + 1, n_blocks)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_t]


def analytic_bias(resid, design, weights, ops):
    """Same-time analytic bias of the weighted SSRs, for comparison with the bootstrap.

    ``E[b' P b] - beta' P beta = tr(P Sigma_v) [(M'M)^-1]_cc`` when residuals are
    temporally white. ``design' design = (M'M)^-1``.
    """
    n_t = resid.shape[2]
    n_c = design.shape[1]
    cov = np.einsum("vet,vft->vef", resid, resid) / (n_t - n_c)
    inv_diag = np.sum(design**2, axis=0)
    return {
        key: np.sum(
            weights * np.einsum("vef,vfe->v", proj, cov)[:, None] * inv_diag[None, :],
            axis=0,
        )
        for key, proj in ops.items()
    }


def wild_signs(rng, n_t, block):
    """Rademacher signs, one per block of ``block`` consecutive time points.

    Sharing a sign within a block keeps the residuals' short-range temporal
    autocorrelation (a dependent wild bootstrap). ``block=1`` is the ordinary
    wild bootstrap. The block grid starts at a random offset in each draw.
    """
    offset = rng.integers(0, block)
    n_blocks = int(np.ceil((n_t + offset) / block))
    signs = rng.choice([-1.0, 1.0], n_blocks)
    return np.repeat(signs, block)[offset : offset + n_t]


def fit_ar(resid, order):
    """Yule-Walker AR coefficients for every voxel-echo residual series.

    Parameters
    ----------
    resid : (V, E, T) array
    order : int

    Returns
    -------
    phi : (V, E, order) array
        Coefficients. Series whose fitted model is not stationary get zeros.
    """
    n_t = resid.shape[2]
    x = resid - resid.mean(axis=2, keepdims=True)
    acov = np.stack(
        [np.sum(x[..., : n_t - k] * x[..., k:], axis=2) / n_t for k in range(order + 1)],
        axis=-1,
    )  # V, E, order + 1
    idx = np.abs(np.arange(order)[:, None] - np.arange(order)[None, :])
    toeplitz = acov[..., idx]  # V, E, order, order
    phi = np.linalg.solve(toeplitz, acov[..., 1:, None])[..., 0]

    # Zero out non-stationary fits (any companion-matrix eigenvalue on or outside
    # the unit circle).
    flat = phi.reshape(-1, order)
    companion = np.zeros((flat.shape[0], order, order))
    companion[:, 0, :] = flat
    if order > 1:
        companion[:, np.arange(1, order), np.arange(order - 1)] = 1.0

    stable = np.max(np.abs(np.linalg.eigvals(companion)), axis=1) < 0.98
    flat[~stable] = 0.0
    return flat.reshape(phi.shape)


def sieve_noise_betas(innov, phi, start, design, signs):
    """Betas of AR-recolored, sign-flipped innovations, for many draws at once.

    Each draw's noise series is ``x = L^-1 (u * s)``, where ``u`` holds ``start``
    for the first ``order`` time points and ``innov`` after them, ``s`` is that
    draw's signs, and ``L`` is the series' AR filter (``x_t - sum_k phi_k x_{t-k}``
    for ``t >= order``, identity before). Its betas are ``design' x``. Because this
    is linear in ``s``, it equals ``sum_t s_t u_t G_t`` with ``G = L^-T design``,
    which is computed once per series by a backward recursion. That replaces the
    AR filter and the refit in every draw by one matrix product.

    Parameters
    ----------
    innov : (V, E, T) array
        Innovations; the first ``order`` time points are unused.
    phi : (V, E, order) array
    start : (V, E, order) array
        Values that start the recursion.
    design : (T, C) array
        ``M (M'M)^-1``.
    signs : (B, T) array

    Returns
    -------
    (B, V, E, C) array
    """
    order = phi.shape[-1]
    n_t = innov.shape[2]
    g = np.broadcast_to(design, innov.shape[:2] + design.shape).copy()  # V, E, T, C
    for s in range(n_t - 2, -1, -1):
        for k in range(1, order + 1):
            if order <= s + k < n_t:
                g[:, :, s] += phi[..., k - 1 : k] * g[:, :, s + k]

    u = innov.copy()
    u[..., :order] = start
    return np.einsum("bt,vetc->bvec", signs, u[..., None] * g, optimize=True)


def residual_lag_operator(mixing, max_lag):
    """Map noise autocovariances to the expected autocovariances of the residuals.

    The residuals are ``r = Q eps`` with ``Q = I - M (M'M)^-1 M'``. For stationary
    noise with autocovariance ``gamma_j`` at lag j, ``E[r r'] = Q Gamma Q`` with
    ``Gamma = sum_j gamma_j L_j``, where ``L_j`` has ones where ``|t - s| = j``. The
    residuals' sample autocovariance ``c_k = (1/T) sum_t r_t r_{t+k}`` then has
    ``E[c_k] = sum_j A[k, j] gamma_j``.

    Returns
    -------
    A : (max_lag + 1, T) array
    """
    # sum_t (Q L_j Q)[t, t + k] = sum_{a, b} L_j[a, b] R_k[a, b], with
    # R_k[a, b] = sum_t Q[t, a] Q[b, t + k], so A[k, j] sums R_k over |a - b| = j.
    n_t = mixing.shape[0]
    q = np.eye(n_t) - mixing @ np.linalg.pinv(mixing)
    lags = np.abs(np.subtract.outer(np.arange(n_t), np.arange(n_t))).ravel()
    a = np.zeros((max_lag + 1, n_t))
    for k in range(max_lag + 1):
        r_k = q[: n_t - k].T @ q[:, k:].T
        a[k] = np.bincount(lags, weights=r_k.ravel(), minlength=n_t) / n_t

    return a


def ar_acf(phi, n_lags):
    """Autocorrelations at lags 0..n_lags-1 for stationary AR coefficient rows (G, p)."""
    n_grid, order = phi.shape
    rho = np.zeros((n_grid, max(n_lags, order + 1)))
    rho[:, 0] = 1.0
    if order == 1:
        rho[:, 1:] = phi[:, :1] ** np.arange(1, rho.shape[1])[None, :]
        return rho[:, :n_lags]

    if order == 2:
        rho[:, 1] = phi[:, 0] / (1 - phi[:, 1])
        first = 2
    else:
        # Yule-Walker equations for lags 1..p: rho_k = sum_j phi_j rho_|k - j|,
        # with rho_0 = 1, as a linear system in rho_1..rho_p.
        lhs = np.broadcast_to(np.eye(order), (n_grid, order, order)).copy()
        rhs = np.zeros((n_grid, order))
        for k in range(1, order + 1):
            for j in range(1, order + 1):
                lag = abs(k - j)
                if lag == 0:
                    rhs[:, k - 1] += phi[:, j - 1]
                else:
                    lhs[:, k - 1, lag - 1] -= phi[:, j - 1]

        rho[:, 1 : order + 1] = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        first = order + 1

    for j in range(first, rho.shape[1]):
        rho[:, j] = sum(phi[:, k - 1] * rho[:, j - k] for k in range(1, order + 1))

    return rho[:, :n_lags]


def max_root_modulus(phi):
    """Largest companion-matrix eigenvalue modulus of AR coefficient rows (S, p)."""
    order = phi.shape[1]
    companion = np.zeros((len(phi), order, order))
    companion[:, 0, :] = phi
    if order > 1:
        companion[:, np.arange(1, order), np.arange(order - 1)] = 1.0

    return np.max(np.abs(np.linalg.eigvals(companion)), axis=1)


def pacf_to_ar(pacf):
    """AR coefficients from partial autocorrelations (Levinson-Durbin), rows (S, p)."""
    order = pacf.shape[1]
    phi = np.zeros_like(pacf)
    for k in range(order):
        prev = phi[:, :k].copy()
        phi[:, k] = pacf[:, k]
        phi[:, :k] = prev - pacf[:, k : k + 1] * prev[:, ::-1]

    return phi


def acf_to_pacf(rho):
    """Partial autocorrelations from autocorrelations at lags 1..p, rows (S, p).

    Durbin-Levinson; a target that is not a valid autocorrelation sequence gives
    partial autocorrelations outside (-1, 1), which the caller clips.
    """
    n_s, order = rho.shape
    full = np.column_stack([np.ones(n_s), rho])
    phi = np.zeros((n_s, order))
    pacf = np.zeros((n_s, order))
    var = np.ones(n_s)
    for k in range(order):
        num = full[:, k + 1] - np.sum(phi[:, :k] * full[:, k:0:-1], axis=1)
        a = np.clip(num / var, -0.97, 0.97)
        pacf[:, k] = a
        prev = phi[:, :k].copy()
        phi[:, k] = a
        phi[:, :k] = prev - a[:, None] * prev[:, ::-1]
        var = var * (1 - a**2)

    return pacf


def fit_ar_projected_iterative(obs_ratio, a, n_t, n_iter=30):
    """Projection-corrected AR(p) fit for any order, by fixed-point iteration.

    Find AR coefficients whose implied residual autocorrelation ratios
    (``rho(phi) @ a.T``, normalized by lag 0) match ``obs_ratio`` (S, p). Each
    step moves the noise autocorrelation target by the remaining mismatch and
    refits by Durbin-Levinson, with partial autocorrelations clipped to
    [-0.97, 0.97] so every fit is stationary.

    Returns
    -------
    phi : (S, p) array
    rho : (S, n_t) array
        The noise autocorrelations of ``phi``.
    pred : (S, p + 1) array
        Expected residual autocovariances per unit noise variance.
    """
    target = obs_ratio.copy()
    for _ in range(n_iter):
        phi = pacf_to_ar(acf_to_pacf(target))
        rho = ar_acf(phi, n_t)
        pred = rho @ a.T
        miss = obs_ratio - pred[:, 1:] / pred[:, :1]
        target = target + miss

    phi = pacf_to_ar(acf_to_pacf(target))
    rho = ar_acf(phi, n_t)
    return phi, rho, rho @ a.T


def ar_grid(order):
    """Candidate AR coefficients covering the stationary region."""
    if order == 1:
        return np.linspace(-0.5, 0.97, 300)[:, None]

    f1, f2 = np.meshgrid(np.linspace(-1.0, 1.95, 90), np.linspace(-0.95, 0.95, 70))
    grid = np.column_stack([f1.ravel(), f2.ravel()])
    stationary = (grid[:, 0] + grid[:, 1] < 0.97) & (grid[:, 1] - grid[:, 0] < 0.97)
    return grid[stationary]


def fit_ar_projected(resid, mixing, order, pool=False):
    """Fit AR(``order``) noise models that account for projecting out the mixing matrix.

    For every voxel-echo series, choose the AR coefficients whose implied residual
    autocorrelations (noise autocovariances passed through ``residual_lag_operator``)
    best match the residuals' observed autocorrelations at lags 1..order. The noise
    variance then follows from the lag-0 match. Orders 1 and 2 search a grid of
    stationary coefficients; higher orders use ``fit_ar_projected_iterative``.

    With ``pool=True``, the residual autocorrelations are averaged over voxels
    within each echo before matching, so every voxel of an echo gets the same AR
    coefficients. The noise variance is still estimated per series.

    Returns
    -------
    phi : (V, E, order) array
        AR coefficients of the noise (not of the residuals).
    gamma0 : (V, E) array
        Marginal variance of the noise.
    sigma2 : (V, E) array
        Innovation variance of the noise.
    """
    n_t = resid.shape[2]
    a = residual_lag_operator(mixing, order)
    c = np.stack(
        [np.sum(resid[..., : n_t - k] * resid[..., k:], axis=2) / n_t for k in range(order + 1)],
        axis=-1,
    )
    obs_ratio = c[..., 1:] / c[..., :1]
    if pool:
        obs_ratio = np.broadcast_to(obs_ratio.mean(axis=0, keepdims=True), obs_ratio.shape)

    obs_ratio = obs_ratio.reshape(-1, order)
    shape = resid.shape[:2]
    if order > 2:
        # No grid in more than two dimensions: fit by fixed-point iteration.
        phi, rho, pred = fit_ar_projected_iterative(obs_ratio, a, n_t)
        # Near-unit-root or unconverged fits make the sieve's AR recursion blow
        # up, and a few such series dominate a sum over voxels. Those series get
        # their AR(2) grid fit instead (zero coefficients beyond lag 2).
        miss = np.max(np.abs(obs_ratio - pred[:, 1:] / pred[:, :1]), axis=1)
        bad = (max_root_modulus(phi) >= 0.98) | (miss > 1e-3)
        if bad.any():
            phi2 = fit_ar_projected(resid, mixing, 2, pool=pool)[0].reshape(-1, 2)
            phi[bad] = 0.0
            phi[bad, :2] = phi2[bad]
            rho[bad] = ar_acf(phi[bad], n_t)
            pred[bad] = rho[bad] @ a.T

        gamma0 = c[..., 0] / pred[:, 0].reshape(shape)
        sigma2 = gamma0 * (1 - np.sum(phi * rho[:, 1 : order + 1], axis=1)).reshape(shape)
        return phi.reshape(*shape, order), gamma0, sigma2

    grid = ar_grid(order)
    rho = ar_acf(grid, n_t)
    pred = rho @ a.T  # (G, order + 1): E[c_k] / gamma0
    pred_ratio = pred[:, 1:] / pred[:, :1]
    best = np.empty(len(obs_ratio), dtype=int)
    for start in range(0, len(obs_ratio), 500):
        chunk = obs_ratio[start : start + 500]
        dist = np.sum((chunk[:, None, :] - pred_ratio[None, :, :]) ** 2, axis=2)
        best[start : start + 500] = np.argmin(dist, axis=1)

    phi = grid[best].reshape(*shape, order)
    gamma0 = c[..., 0] / pred[best, 0].reshape(shape)
    sigma2 = gamma0 * (1 - np.sum(grid[best] * rho[best, 1 : order + 1], axis=1)).reshape(shape)
    return phi, gamma0, sigma2


def echo_eigenbasis(resid):
    """Each voxel's echo eigenvectors (columns, by ascending variance) of resid (V, E, T)."""
    return np.linalg.eigh(np.einsum("vet,vft->vef", resid, resid))[1]


def segment_bootstrap(
    data,
    mixing,
    weights,
    ops,
    ops_controls,
    rng,
    n_boot,
    block,
    circular,
    resample="block",
    ar_order=2,
    leverage_adjust=True,
    ar_pool=False,
    studentized=False,
    comp_chunk=None,
    echo_rotate=False,
):
    """Residual bootstrap of every estimand for one time segment.

    The weights are given (not recomputed), and the mixing matrix is the segment's
    rows. Returns the observed estimands, the bootstrap draws (each ``(n_boot, C)``),
    and the analytic same-time bias of the SSRs.

    ``resample="block"`` resamples blocks of residuals (moving or circular).
    ``resample="wild"`` keeps every residual at its own time point and multiplies
    it by a random sign shared across voxels and echoes (and within a block of
    time points). Each residual is first divided by ``sqrt(1 - h_t)``, where
    ``h_t`` is the leverage of time point t in the mixing matrix (HC2), so its
    variance matches the noise variance at that time point.

    ``resample="sieve"`` is an AR-sieve wild bootstrap. An AR(``ar_order``) model
    is fit to each voxel-echo series of the leverage-adjusted residuals. Each draw
    multiplies the innovations by per-time-point random signs (shared across voxels
    and echoes, so spatial and echo correlation is kept) and passes them back
    through each series' AR filter. No blocks are used.

    ``resample="sieve_pc"`` is the same, but with projection-corrected AR fits
    (``fit_ar_projected``). The innovations are rescaled to the fitted noise
    innovation variance, so each draw is full (unprojected) AR noise, and the refit
    on the mixing matrix projects it just as the real noise was projected. With
    ``leverage_adjust`` (the default), the residuals are divided by
    ``sqrt(1 - h_t)`` (HC2) before the innovations are formed. Without it, the
    residuals at high-leverage time points, which also carry the largest design
    weights, are too small, and the SE is too small by roughly C / (2T).

    With ``echo_rotate``, each voxel's residuals are first rotated into an echo
    eigenbasis: a given (V, E, E) array of orthonormal columns, or, if True, the
    eigenvectors of the segment's own lag-0 echo covariance (``echo_eigenbasis``).
    The AR models are fit, and the draws made, for those E channels, and the noise
    betas are rotated back. A basis from the segment's own residuals overfits:
    its top channels pick directions where the noise happened to be large, which
    are also those with chance positive autocorrelation, so their AR is biased up.
    A basis from independent noise (the other half) does not.

    Why rotate: per-echo AR filters driven by shared innovations imply a lagged
    covariance between echoes set by the two echoes' filters. That is too
    small when slow noise shared across echoes sits on fast noise that is not
    shared. In the eigenbasis, the shared part has a channel, and a filter, of
    its own.
    """
    n_t, n_c = mixing.shape
    betas, fitted, resid, design = fit_full_model(data, mixing)

    rot = None
    use_rot = isinstance(echo_rotate, np.ndarray) or bool(echo_rotate)
    if use_rot and resample != "sieve_pc":
        raise ValueError('echo_rotate requires resample="sieve_pc"')

    if resample == "sieve_pc":
        resid_ar = resid
        if use_rot:
            # The projection acts on time only, so it commutes with the rotation.
            if isinstance(echo_rotate, np.ndarray):
                rot = echo_rotate
            else:
                rot = echo_eigenbasis(resid)
            resid_ar = np.einsum("vek,vet->vkt", rot, resid)

        phi, gamma0, sigma2 = fit_ar_projected(resid_ar, mixing, ar_order, pool=ar_pool)
        resid_adj = resid_ar
        if leverage_adjust:
            leverage = np.einsum("tc,tc->t", mixing, design)
            resid_adj = resid_ar / np.sqrt(1 - leverage)[None, None, :]

        innov = resid_adj.copy()
        for k in range(1, ar_order + 1):
            innov[..., ar_order:] -= phi[..., k - 1 : k] * resid_adj[..., ar_order - k : n_t - k]

        innov_var = np.mean(innov[..., ar_order:] ** 2, axis=2)
        innov *= np.sqrt(sigma2 / innov_var)[..., None]
        start = (
            resid_adj[..., :ar_order] * np.sqrt(gamma0 / np.mean(resid_adj**2, axis=2))[..., None]
        )
        resid_boot = resid
    elif resample in ("wild", "sieve"):
        leverage = np.einsum("tc,tc->t", mixing, design)  # diag of M (M'M)^-1 M'
        resid_boot = resid / np.sqrt(1 - leverage)[None, None, :]
        if resample == "sieve":
            phi = fit_ar(resid_boot, ar_order)
            innov = resid_boot.copy()
            for k in range(1, ar_order + 1):
                innov[..., ar_order:] -= (
                    phi[..., k - 1 : k] * resid_boot[..., ar_order - k : n_t - k]
                )
    else:
        # Inflate residuals for the degrees of freedom used by the fit.
        resid_boot = resid * np.sqrt(n_t / (n_t - n_c))

    obs = all_estimands(betas, weights, ops, ops_controls)
    # The fitted values' betas are ``betas`` (design' M = I), so each draw's betas
    # are ``betas`` plus the betas of its noise.
    if resample in ("sieve", "sieve_pc"):
        if resample == "sieve":
            start = resid_boot[..., :ar_order]

        signs = rng.choice([-1.0, 1.0], (n_boot, n_t))
    else:
        # Resampling indices or signs for every draw, shared by all component chunks.
        if resample == "wild":
            plans = [wild_signs(rng, n_t, block) for _ in range(n_boot)]
        else:
            plans = [block_indices(rng, n_t, block, circular) for _ in range(n_boot)]

    quad_ops = {"d": ops["s0"] - ops["t2"]}
    for name, o in ops_controls.items():
        quad_ops[f"delta_{name}"] = ops["full"] - o["full"]

    # Each component's estimands depend only on its own betas and weights, so the
    # components can be processed in chunks (to bound memory) with the same draws.
    chunk_size = n_c if comp_chunk is None else comp_chunk
    draws = {key: [] for key in obs}
    noise_draws = {key: [] for key in obs}  # estimands of the bootstrap noise alone
    stud = {}
    for c0 in range(0, n_c, chunk_size):
        cs = slice(c0, c0 + chunk_size)
        b_c, w_c, d_c = betas[..., cs], weights[:, cs], design[:, cs]
        if resample in ("sieve", "sieve_pc"):
            noise_betas = sieve_noise_betas(innov, phi, start, d_c, signs)
            if rot is not None:
                noise_betas = np.einsum("vek,bvkc->bvec", rot, noise_betas, optimize=True)
        else:
            noise_betas = np.empty((n_boot,) + b_c.shape)
            for b, plan in enumerate(plans):
                if resample == "wild":
                    noise_star = resid_boot * plan[None, None, :]
                else:
                    noise_star = resid_boot[:, :, plan]

                noise_betas[b] = np.einsum("vet,tc->vec", noise_star, d_c)

        chunk_draws = {key: [] for key in obs}
        chunk_noise = {key: [] for key in obs}
        for d0 in range(0, n_boot, 50):
            nb_d = noise_betas[d0 : d0 + 50]
            for key, val in all_estimands(b_c[None] + nb_d, w_c, ops, ops_controls).items():
                chunk_draws[key].append(val)

            for key, val in all_estimands(nb_d, w_c, ops, ops_controls).items():
                chunk_noise[key].append(val)

        chunk_draws = {key: np.concatenate(val) for key, val in chunk_draws.items()}
        for key, val in chunk_draws.items():
            draws[key].append(val)
            noise_draws[key].append(np.concatenate(chunk_noise[key]))

        if studentized:
            for key, val in studentize(b_c, noise_betas, w_c, quad_ops, chunk_draws).items():
                stud.setdefault(key, {"se": [], "t_q": []})
                stud[key]["se"].append(val["se"])
                stud[key]["t_q"].append(val["t_q"])

    draws = {key: np.concatenate(val, axis=1) for key, val in draws.items()}
    noise_draws = {key: np.concatenate(val, axis=1) for key, val in noise_draws.items()}
    stud = {
        key: {"se": np.concatenate(val["se"]), "t_q": np.concatenate(val["t_q"], axis=1)}
        for key, val in stud.items()
    }
    return obs, draws, analytic_bias(resid, design, weights, ops), stud, noise_draws


T_LEVELS = np.array([0.005, 0.01, 0.025, 0.05, 0.95, 0.975, 0.99, 0.995])


def studentize(betas, noise_betas, weights, quad_ops, draws):
    """Studentized (bootstrap-t) pivots for quadratic estimands, without an inner bootstrap.

    Each estimand is ``q(beta) = sum_v w_v beta_v' P_v beta_v`` per component. For
    noise ``eta`` that is symmetric (``eta`` and ``-eta`` equally likely, as with
    sign-flipped draws), ``Var q(beta + eta) = 4 Var L(beta, eta) + Var q(eta)``, with
    the bilinear term ``L(beta, eta) = sum_v w_v beta_v' P_v eta_v``. Both variances
    are taken over the bootstrap noise draws, so the SE that the observed betas would
    get, and the SE each draw would get from its own betas, need no inner resampling.

    Returns
    -------
    dict
        Per estimand: ``se`` (C,), the SE at the observed betas, and ``t_q``
        (len(T_LEVELS), C), quantiles of the bootstrap pivots
        ``t*_b = (q*_b - mean(q*)) / SE(beta*_b)``.
    """
    out = {}
    w = weights[None, :, None, :]  # 1, V, 1, C
    for key, proj in quad_ops.items():
        p_beta = w[0] * np.einsum("vef,vfc->vec", proj, betas)  # V, E, C
        p_eta = w * np.einsum("vef,bvfc->bvec", proj, noise_betas)  # B, V, E, C
        l_obs = np.einsum("vec,bvec->bc", p_beta, noise_betas)  # L(beta_hat, eta_b)
        # cross[c, b, s] = sum_v w (P eta_b)' eta_s, so L(beta*_b, eta_s) = l_obs[s] + cross[b, s].
        cross = np.einsum("bvec,svec->cbs", p_eta, noise_betas, optimize=True)
        q_noise = np.einsum("bvec,bvec->bc", p_eta, noise_betas)
        var_q = q_noise.var(axis=0, ddof=1)
        se_obs = np.sqrt(4 * l_obs.var(axis=0, ddof=1) + var_q)
        l_star = l_obs.T[:, None, :] + cross  # C, B, S
        se_star = np.sqrt(4 * l_star.var(axis=2, ddof=1).T + var_q)  # B, C
        t_star = (draws[key] - draws[key].mean(axis=0)) / se_star
        out[key] = {"se": se_obs, "t_q": np.quantile(t_star, T_LEVELS, axis=0)}

    return out


def bootstrap_tests(
    data,
    mixing,
    t2s_map,
    controls,
    tes,
    rng,
    n_boot=199,
    block=None,
    frac_min_z=3.0,
    weight_mode="crossfit",
    weights=None,
    circular=False,
    resample="sieve_pc",
    ar_order=2,
    leverage_adjust=True,
    ar_pool=False,
    studentized=False,
    comp_chunk=None,
    se_correction=True,
    weight_fn=None,
    gap=0,
    gate_z=3.0,
    echo_rotate=False,
):
    """Conditional residual bootstrap for the Q1 and Q2 estimands.

    The mixing matrix, the T2* map, the control maps, and the weights are held fixed.
    Each draw adds blocks of the full-model residuals (whole volumes, all echoes) to
    the fitted values and refits.

    The bootstrap bias, ``mean(draws) - observed``, is subtracted from each
    estimate. Because every estimand is a quadratic form in the betas, this is the
    noise term ``E[eps' P eps]``, estimated with the residuals' real temporal
    autocorrelation rather than the same-time covariance.

    Parameters
    ----------
    weight_mode : {"data", "given", "crossfit", "split"}
        How the spatial weights are obtained.

        - ``"data"``: from the betas of the whole run, as tedana does. The weights
          are then correlated with the noise in the same betas.
        - ``"given"``: use ``weights`` (for example, oracle weights in simulations).
        - ``"crossfit"`` (the default): split the run into two halves. Weights from
          each half are applied to the estimands of the other half, and the two are
          averaged. This removes the correlation between the weights and the noise,
          which biases Q1 when a component has little signal.
        - ``"split"``: weights from the first half, estimands from the second half
          only.
    circular : bool
        Use circular instead of moving blocks (``resample="block"`` only).
    resample : {"block", "wild", "sieve", "sieve_pc"}
        Block resampling of residuals, a leverage-adjusted wild bootstrap with
        signs shared within blocks of time points, or an AR-sieve wild bootstrap
        (plain, or with projection-corrected AR fits; see ``segment_bootstrap``).
    ar_order : int
        AR order for ``resample="sieve"`` and ``"sieve_pc"``.
    leverage_adjust : bool
        HC2 leverage adjustment of the residuals for ``resample="sieve_pc"``
        (see ``segment_bootstrap``).
    ar_pool : bool or "hybrid"
        Pool the AR coefficients over voxels within each echo for
        ``resample="sieve_pc"`` (see ``fit_ar_projected``). ``"hybrid"`` runs the
        bootstrap twice, and takes the bias correction from per-voxel AR fits and
        the SEs, covariances and intervals from pooled ones.
    echo_rotate : False, "same" or "other"
        For ``resample="sieve_pc"``, fit and draw the AR noise in each voxel's
        echo eigenbasis (see ``segment_bootstrap``): ``"same"`` takes it from the
        segment's own residuals; ``"other"`` (``"crossfit"`` or ``"split"`` only)
        from the other half's. With pooling, the AR coefficients are pooled within
        each eigen-channel (ordered by variance).
    studentized : bool
        Also return studentized (bootstrap-t) SEs and pivot quantiles,
        ``<estimand>_se_t`` and ``<estimand>_t_q`` (see ``studentize``).
    comp_chunk : int or None
        Process the bootstrap draws this many components at a time, to bound
        memory on real data. The results don't depend on it.
    se_correction : bool
        Report the SE with the noise-by-noise term corrected as ``*_se`` (the
        default); the plain SD of the draws is always in ``*_se_raw``.
    weight_fn : callable or None
        ``weight_fn(data, mixing, t2s_map, tes) -> (V, C)`` weights from one
        segment (or the whole run, for ``"data"``). Default: ``weights_from_betas``
        of the segment's betas. ``omega_weights`` gives the kappa/rho-form weights.
    gap : int
        For ``"crossfit"`` and ``"split"``, drop this many volumes at the split,
        so that the halves' noise is less correlated across the boundary.
    gate_z : float
        ``delta`` (= -d / m) and its Fieller interval are reported only where the
        bias-corrected m is at least ``gate_z`` corrected SEs above zero.

    Returns
    -------
    dict
        Per-component arrays: bias-corrected estimates (``d``, ``delta_<control>``),
        bootstrap SEs (``*_se``), basic-bootstrap 95% limits for ``d``
        (``d_lo``, ``d_hi``), the analytic same-time correction of ``d``
        (``d_analytic``), the Shapley T2* fraction ``frac_t2`` with ``frac_se``
        (NaN when the full model's corrected SSR is under ``frac_min_z`` SEs), and
        ``weights``, the weights the conditional truth must use. Every estimand is
        linear in the weights, so for ``"crossfit"`` these are the average of the
        two halves' weights.
    """
    n_t, n_c = mixing.shape
    ops = projection_ops(*bases(t2s_map, tes))
    ops_controls = {name: projection_ops(*bases(c, tes)) for name, c in controls.items()}
    if weight_fn is None:

        def weight_fn(seg_data, seg_mixing, *_):  # noqa: U101
            return weights_from_betas(fit_full_model(seg_data, seg_mixing)[0])

    if weight_mode in ("data", "given"):
        if weight_mode == "data":
            weights = weight_fn(data, mixing, t2s_map, tes)

        segments = [(slice(0, n_t), weights)]
        truth_weights = weights
        dof = n_t - n_c
    else:
        half = n_t // 2
        lo, hi = half - gap // 2, half + gap - gap // 2
        first, second = slice(0, lo), slice(hi, n_t)
        dof = min(lo, n_t - hi) - n_c
        w_first = weight_fn(data[:, :, first], mixing[first], t2s_map, tes)
        w_second = weight_fn(data[:, :, second], mixing[second], t2s_map, tes)
        if weight_mode == "crossfit":
            segments = [(second, w_first), (first, w_second)]
            truth_weights = (w_first + w_second) / 2
        elif weight_mode == "split":
            segments = [(second, w_first)]
            truth_weights = w_first
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode}")

    def run_segments(pool):
        results = []
        for seg, seg_weights in segments:
            seg_t = seg.stop - seg.start
            seg_block = block if block is not None else max(2, int(round(seg_t ** (1 / 3))))
            results.append(
                segment_bootstrap(
                    data[:, :, seg],
                    mixing[seg],
                    seg_weights,
                    ops,
                    ops_controls,
                    rng,
                    n_boot,
                    seg_block,
                    circular,
                    resample,
                    ar_order,
                    leverage_adjust,
                    pool,
                    studentized,
                    comp_chunk,
                    echo_rotate=rotations.get(seg.start, False),
                )
            )

        return results

    if echo_rotate not in (False, "same", "other"):
        raise ValueError(f"Unknown echo_rotate: {echo_rotate!r}")

    rotations = {}
    if echo_rotate == "same":
        rotations = {seg.start: True for seg, _ in segments}
    elif echo_rotate == "other":
        if weight_mode not in ("crossfit", "split"):
            raise ValueError('echo_rotate="other" requires weight_mode "crossfit" or "split"')

        def basis(seg):
            return echo_eigenbasis(fit_full_model(data[:, :, seg], mixing[seg])[2])

        rotations = {second.start: basis(first), first.start: basis(second)}

    if ar_pool == "hybrid" and resample != "sieve_pc":
        raise ValueError('ar_pool="hybrid" requires resample="sieve_pc"')

    results = run_segments(True if ar_pool == "hybrid" else bool(ar_pool))

    # Average the segments. Draws from different segments are independent, so
    # pairing them by index gives draws of the average.
    obs = {key: np.mean([r[0][key] for r in results], axis=0) for key in results[0][0]}
    draws = {key: np.mean([r[1][key] for r in results], axis=0) for key in results[0][1]}
    noise = {key: np.mean([r[4][key] for r in results], axis=0) for key in results[0][4]}
    d_analytic_bias = np.mean([r[2]["s0"] - r[2]["t2"] for r in results], axis=0)
    if ar_pool == "hybrid":
        # Bias from per-voxel AR, spread from pooled AR. Each estimand is a sum of
        # per-voxel quadratic forms, so its noise-only mean depends only on each
        # voxel's own noise (per-voxel AR models it; pooling distorts it when the
        # voxels' autocorrelation differs), while its variance also depends on the
        # noise covariance between voxels (which pooled AR keeps better). Shift the
        # pooled draws and noise draws so their means match the per-voxel ones;
        # their spread, and everything computed from it, stays pooled.
        results_pv = run_segments(False)
        for key in draws:
            draws_pv = np.mean([r[1][key] for r in results_pv], axis=0)
            noise_pv = np.mean([r[4][key] for r in results_pv], axis=0)
            draws[key] = draws[key] + (draws_pv.mean(axis=0) - draws[key].mean(axis=0))
            noise[key] = noise[key] + (noise_pv.mean(axis=0) - noise[key].mean(axis=0))

    bias = {key: draws[key].mean(axis=0) - obs[key] for key in obs}
    out = {}
    for key in obs:
        if key in ("share_t2", "full"):
            continue

        out[key] = obs[key] - bias[key]
        se_raw = draws[key].std(axis=0, ddof=1)
        # The draws are centered on the noisy betas, so their variance counts the
        # noise-by-noise term 2 tr((P Sigma)^2) three times instead of once. For
        # sign-symmetric noise that term is Var q(eta), so subtract it twice, and
        # never go below it (the variance at zero signal).
        var_noise = noise[key].var(axis=0, ddof=1)
        se_c = np.sqrt(np.maximum(se_raw**2 - 2 * var_noise, var_noise))
        out[f"{key}_se"] = se_c if se_correction else se_raw
        out[f"{key}_se_raw"] = se_raw

    # Studentized pivots are only defined for a single segment.
    if len(results) == 1:
        for key, val in results[0][3].items():
            out[f"{key}_se_t"] = val["se"]
            out[f"{key}_t_q"] = val["t_q"]

    lo, hi = np.percentile(draws["d"], [2.5, 97.5], axis=0)
    out["d_lo"], out["d_hi"] = 2 * obs["d"] - hi, 2 * obs["d"] - lo
    out["d_analytic"] = obs["d"] - d_analytic_bias

    share = obs["share_t2"] - bias["share_t2"]
    full = obs["full"] - bias["full"]
    frac_draws = (draws["share_t2"] - bias["share_t2"]) / (draws["full"] - bias["full"])
    full_z = full / draws["full"].std(axis=0, ddof=1)
    out["frac_t2"] = np.where(full_z >= frac_min_z, share / full, np.nan)
    out["frac_se"] = np.where(full_z >= frac_min_z, frac_draws.std(axis=0, ddof=1), np.nan)
    # Normalized contrast delta = N / M with N = -d, from the bias-corrected
    # estimates. The covariance of (d, m) gets the same noise-by-noise correction
    # as the variances (Cov(draws) - 2 Cov(noise draws)), with the correlation
    # clipped to [-1, 1] so the corrected covariance matrix stays valid.

    def corrected_cov(a, b):
        # ddof=1, to match the variances.
        n_draws, n_noise = draws[a].shape[0], noise[a].shape[0]
        raw = np.sum((draws[a] - draws[a].mean(0)) * (draws[b] - draws[b].mean(0)), axis=0)
        nse = np.sum((noise[a] - noise[a].mean(0)) * (noise[b] - noise[b].mean(0)), axis=0)
        return raw / (n_draws - 1) - 2 * nse / (n_noise - 1)

    v_d, v_m = out["d_se"] ** 2, out["m_se"] ** 2
    c_dm = np.clip(corrected_cov("d", "m"), -np.sqrt(v_d * v_m), np.sqrt(v_d * v_m))
    # M / SE(M) >= gate_z, which is undefined (and must fail) when SE(M) = 0.
    gate = (out["m_se"] > 0) & (out["m"] >= gate_z * out["m_se"])
    out["dm_cov"] = c_dm
    out["delta_gate"] = gate
    out["delta"] = np.where(gate, -out["d"] / out["m"], np.nan)
    z95 = 1.959963984540054
    lo_f, hi_f = fieller(-out["d"], out["m"], v_d, v_m, -c_dm, z95)
    out["delta_lo"] = np.where(gate, lo_f, np.nan)
    out["delta_hi"] = np.where(gate, hi_f, np.nan)
    out["dof"] = np.full(n_c, dof)
    # Noise effective rank, 2 E[q]^2 / Var q, of the nonnegative quadratic forms
    # (the full-model SSR and M) over the noise-only draws. With cross-fitting
    # these are draws of the two-segment average, as tested.
    for key in ("full", "m"):
        out[f"{key}_neff"] = 2 * noise[key].mean(axis=0) ** 2 / noise[key].var(axis=0, ddof=1)

    out["weights"] = truth_weights
    return out


# ---------------------------------------------------------------------------
# Q2 baseline: surrogate T2* maps
# ---------------------------------------------------------------------------


def fourier_surrogate(rng, t2s_map, mask):
    """Amplitude-adjusted Fourier surrogate of a masked map.

    Randomize the phases of the 3D Fourier transform (keeping the power spectrum),
    then rank-match the result to the original values within the mask.
    """
    vol = np.full(mask.shape, t2s_map.mean())
    vol[mask] = t2s_map
    spec = np.fft.rfftn(vol - vol.mean())
    phases = np.angle(np.fft.rfftn(rng.standard_normal(mask.shape)))
    surr = np.fft.irfftn(np.abs(spec) * np.exp(1j * phases), s=mask.shape)[mask]
    out = np.empty_like(t2s_map)
    out[np.argsort(surr)] = np.sort(t2s_map)
    return out


def surrogate_test(betas, weights, t2s_map, mask, tes, rng, n_null=199):
    """Q2 baseline: p-value that the real map fits better than Fourier surrogates (C,)."""
    obs = weighted_ssr(betas, weights, {"full": projection_ops(*bases(t2s_map, tes))["full"]})
    null = []
    for _ in range(n_null):
        surr = fourier_surrogate(rng, t2s_map, mask)
        ops = {"full": projection_ops(*bases(surr, tes))["full"]}
        null.append(weighted_ssr(betas, weights, ops)["full"])

    return (np.sum(np.array(null) >= obs["full"][None, :], axis=0) + 1) / (n_null + 1)
