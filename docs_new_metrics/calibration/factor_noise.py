"""Low-rank-plus-diagonal noise model for the bias of the cross-fitted D.

Each voxel's noise over echoes and time is modeled as

    Cov(eps_e,t, eps_f,s) = delta_ef psi_e rho(phi_e)^|t - s| + B_ef rho(phi_f)^|t - s|,

an idiosyncratic part (diagonal over echoes, each echo with its own AR(1)
coefficient phi_e) plus a shared part (B, PSD of rank K, with one AR(1)
coefficient phi_f for the voxel). The model is fit to the residuals' sample
echo cross-covariances at lags 0..L. Their expectations are linear in the noise
autocovariances through ``sim.residual_lag_operator``, so the fit accounts for
the projection on the mixing matrix exactly.

Fitting, per voxel:

1. For every pair (phi_e, phi_f) on a grid, the model is linear in psi and B.
   An unconstrained least-squares fit (B any symmetric matrix) is separable:
   each diagonal entry is a two-column fit on (h(phi_e), h(phi_f)), and each
   off-diagonal entry a one-column fit on h(phi_f). The grid point with the
   smallest total squared error is chosen (each echo picks its own phi_e).
2. At that point, B is made PSD of rank K and psi non-negative by alternating
   (principal-axis factoring): B <- rank-K part of the covariance left after
   the idiosyncratic part, psi <- diagonal fit left after B.
3. Each echo's phi_e is then re-chosen given B, and step 2 repeated
   (``n_outer`` rounds in all). Where the diagonal lies in h(phi_f)'s span,
   step 1 cannot identify phi_e.

phi_f is chosen in step 1 only, under the unconstrained fit, so it need not
minimize the constrained model's error. Re-choosing it under the constrained
fit as well (alternating with phi_e) kept the population fits exact but made
the pooled variant's oracle gap worse under the V1 settings (+0.04 to +0.08
SE, same realizations), so it is not done.

``pool=True`` chooses the AR coefficients once for all voxels (each voxel's
squared error divided by its lag-0 trace, then summed), and fits psi and B per
voxel.

The bias of one half is then the trace formula with the fitted covariance:
E[D_half, c] = sum_v w_vc [sum_e A_v,ee psi_ve q_c(phi_ve) + tr(A_v B_v) q_c(phi_fv)],
with q_c(phi) = d_c' R(phi) d_c for the half's design column d_c.
"""

import numpy as np
import sim
from scipy.linalg import toeplitz

GRID = np.round(np.arange(-0.5, 0.951, 0.05), 2)


def lag_table(mixing_seg, max_lag, grid=GRID):
    """Return expected residual autocovariances (lags 0..L) per unit-variance AR(1): (G, L+1)."""
    n_t = mixing_seg.shape[0]
    a = sim.residual_lag_operator(mixing_seg, max_lag)
    acf = grid[:, None] ** np.arange(n_t)[None, :]
    return acf @ a.T


def q_table(design, grid=GRID):
    """q_c(phi) = d_c' R(phi) d_c for each grid value and component: (G, C)."""
    n_t = design.shape[0]
    return np.stack(
        [np.einsum("tc,ts,sc->c", design, toeplitz(g ** np.arange(n_t)), design) for g in grid]
    )


def sample_crosscov(resid, max_lag):
    """Symmetrized sample echo cross-covariances at lags 0..L: (V, E, E, L+1)."""
    n_t = resid.shape[2]
    c = np.stack(
        [
            np.einsum("vet,vft->vef", resid[..., : n_t - k], resid[..., k:]) / n_t
            for k in range(max_lag + 1)
        ],
        axis=-1,
    )
    return (c + c.transpose(0, 2, 1, 3)) / 2


def expected_crosscov(parts, mixing_seg, max_lag):
    """Return expected sample cross-covariances for a noise model (list of (Mat, rho))."""
    n_t = mixing_seg.shape[0]
    a = sim.residual_lag_operator(mixing_seg, max_lag)
    return sum(
        mat[..., None] * (a @ (rho ** np.arange(n_t)))[None, None, None, :] for mat, rho in parts
    )


def _grid_errors(c, h):
    """Squared errors of the unconstrained fit on every grid pair.

    Returns
    -------
    sse_diag : (V, E, G, G)
        Diagonal entry e, with phi_e = grid[i] (axis 2) and phi_f = grid[j] (axis 3).
    sse_off : (V, G)
        All off-diagonal entries (each pair counted twice, as in the full matrix).
    """
    n_v, n_e = c.shape[:2]
    hh = h @ h.T  # G, G
    n_g = len(hh)
    gram = np.empty((n_g, n_g, 2, 2))  # pair (i, j): Gram of columns h_i, h_j
    gram[..., 0, 0] = hh.diagonal()[:, None]
    gram[..., 0, 1] = hh
    gram[..., 1, 0] = hh
    gram[..., 1, 1] = hh.diagonal()[None, :]
    ginv = np.linalg.pinv(gram, hermitian=True)
    d = np.einsum("veek->vek", c)
    p = d @ h.T  # V, E, G
    fit = (
        ginv[..., 0, 0] * p[..., :, None] ** 2
        + 2 * ginv[..., 0, 1] * p[..., :, None] * p[..., None, :]
        + ginv[..., 1, 1] * p[..., None, :] ** 2
    )
    sse_diag = np.sum(d**2, axis=-1)[..., None, None] - fit
    iu = np.triu_indices(n_e, 1)
    o = c[:, iu[0], iu[1], :]  # V, P, L+1
    po = o @ h.T  # V, P, G
    sse_off = 2 * np.sum(np.sum(o**2, axis=-1)[..., None] - po**2 / hh.diagonal(), axis=1)
    return sse_diag, sse_off


def fit_factor(c, h, rank=1, pool=False, n_iter=50, n_outer=4, chunk=1000):
    """Fit the low-rank-plus-diagonal model to cross-covariances c (V, E, E, L+1).

    Returns
    -------
    psi : (V, E)
    i_e : (V, E) int, grid index of each echo's idiosyncratic AR(1)
    b : (V, E, E)
    j_f : (V,) int, grid index of the shared part's AR(1)
    """
    n_v, n_e = c.shape[:2]
    n_g = h.shape[0]
    i_e = np.empty((n_v, n_e), dtype=int)
    j_f = np.empty(n_v, dtype=int)
    scale = np.einsum("veek->v", c[..., :1])  # lag-0 trace, for pooled choices
    if pool:
        acc_diag = np.zeros((n_e, n_g, n_g))
        acc_off = np.zeros(n_g)
        for s0 in range(0, n_v, chunk):
            sl = slice(s0, s0 + chunk)
            sd, so = _grid_errors(c[sl], h)
            acc_diag += np.sum(sd / scale[sl, None, None, None], axis=0)
            acc_off += np.sum(so / scale[sl, None], axis=0)

        tot = acc_diag.min(axis=1).sum(axis=0) + acc_off  # G(j)
        j = int(np.argmin(tot))
        j_f[:] = j
        i_e[:] = np.argmin(acc_diag[:, :, j], axis=1)[None, :]
    else:
        for s0 in range(0, n_v, chunk):
            sl = slice(s0, s0 + chunk)
            sd, so = _grid_errors(c[sl], h)
            best_i = np.argmin(sd, axis=2)  # V, E, G(j)
            tot = np.min(sd, axis=2).sum(axis=1) + so  # V, G(j)
            j = np.argmin(tot, axis=1)
            j_f[sl] = j
            i_e[sl] = np.take_along_axis(best_i, j[:, None, None], axis=2)[..., 0]

    # Alternating constrained fit at the chosen AR coefficients.
    hi = h[i_e]  # V, E, L+1
    hf = h[j_f]  # V, L+1
    d = np.einsum("veek->vek", c)
    nf = np.sum(hf**2, axis=-1)  # V
    ni = np.sum(hi**2, axis=-1)  # V, E
    s_b = np.einsum("vefk,vk->vef", c, hf) / nf[:, None, None]  # B from all of c
    cross = np.sum(hi * hf[:, None, :], axis=-1)  # V, E
    # Start: unconstrained two-column split of each diagonal entry.
    det = ni * nf[:, None] - cross**2
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(
            det > 1e-12 * ni * nf[:, None],
            (nf[:, None] * np.sum(d * hi, -1) - cross * np.sum(d * hf[:, None, :], -1)) / det,
            0.5 * np.sum(d * hi, -1) / ni,
        )
    psi = np.maximum(psi, 0)
    idx = np.arange(n_e)
    nh = np.sum(h**2, axis=-1)  # G
    for i_outer in range(n_outer):
        for _ in range(n_iter):
            b = _psd_part(s_b, psi * cross / nf[:, None], rank)
            resid_d = d - b[:, idx, idx][..., None] * hf[:, None, :]
            psi = np.maximum(np.sum(resid_d * hi, -1) / ni, 0)

        if i_outer == n_outer - 1:
            break

        # Re-choose each echo's idiosyncratic AR given B. Where the diagonal is
        # all in h(phi_f)'s span, the grid step cannot identify phi_e, and this
        # picks the AR that fits what the rank-K part leaves.
        coef = np.maximum(resid_d @ h.T / nh, 0)  # V, E, G
        sse = np.sum(resid_d**2, -1)[..., None] - 2 * coef * (resid_d @ h.T) + coef**2 * nh
        if pool:
            i_e = np.broadcast_to(
                np.argmin(np.sum(sse / scale[:, None, None], axis=0), axis=-1), (n_v, n_e)
            )
        else:
            i_e = np.argmin(sse, axis=-1)

        hi = h[i_e]
        ni = np.sum(hi**2, axis=-1)
        cross = np.sum(hi * hf[:, None, :], axis=-1)
        psi = np.take_along_axis(coef, i_e[..., None], axis=-1)[..., 0]

    return psi, i_e, b, j_f


def _psd_part(s_b, idio_proj, rank):
    """Rank-K PSD part of ``s_b`` after removing the idiosyncratic part's projection."""
    target = s_b.copy()
    idx = np.arange(s_b.shape[1])
    target[:, idx, idx] -= idio_proj
    val, vec = np.linalg.eigh(target)
    val = np.maximum(val[:, -rank:], 0)
    vec = vec[:, :, -rank:]
    return np.einsum("vek,vk,vfk->vef", vec, val, vec)


def bias_from_fit(fit, qtab, weights, aop):
    """E[D_half] (C,) from a fitted model (``fit_factor``'s output), by the trace formula."""
    psi, i_e, b, j_f = fit
    a_diag = np.einsum("vee->ve", aop)
    idio = np.einsum("ve,vec->vc", a_diag * psi, qtab[i_e])
    shared = np.einsum("vef,vfe->v", aop, b)[:, None] * qtab[j_f]
    return np.sum(weights * (idio + shared), axis=0)


def factor_bias_half(c, h, qtab, weights, aop, rank=1, pool=False):
    """E[D_half] (C,) from the fitted model, by the trace formula."""
    return bias_from_fit(fit_factor(c, h, rank=rank, pool=pool), qtab, weights, aop)
