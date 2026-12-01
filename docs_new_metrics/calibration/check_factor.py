"""Unit checks of factor_noise against the oracle on a known noise model.

1. Population fit: fitting the expected cross-covariances must recover the true
   model, so its bias must equal the oracle's (both settings are representable).
2. The mean of the sample cross-covariances over realizations must match the
   expected ones (checks the lag operator and the normalization).
3. One realization's per-voxel and pooled fits, for scale.
"""

from dataclasses import replace

import factor_noise as fn
import numpy as np
import oracle_check as oc
import shift_exact
import sim
from null_construction import COND

L = 5
rng = np.random.default_rng(3)
for name in ("v1", "shared_t2s"):
    cond = replace(COND, **oc.SETTINGS[name])
    ds = sim.simulate(cond, rng)
    mixing, t2s, tes = ds["mixing"], ds["t2s_map"], ds["tes"]
    ops = sim.projection_ops(*sim.bases(t2s, tes))
    aop = ops["s0"] - ops["t2"]
    scale = np.abs(ds["betas"]).mean() / cond.snr
    parts = oc.noise_parts(cond, ds, scale)
    first, second = shift_exact.halves(mixing.shape[0])
    s = second
    design = sim.fit_full_model(np.zeros((1, 1, s.stop - s.start)), mixing[s])[3]
    null = scale * sim.make_noise(cond, rng, ds["mask"], t2s, tes, fields=ds["noise_fields"])
    w = sim.omega_weights(null[:, :, first], mixing[first], t2s, tes)
    h = fn.lag_table(mixing[s], L)
    qtab = fn.q_table(design)
    orc = oc.oracle_half(parts, design, w, aop)
    c_pop = fn.expected_crosscov(parts, mixing[s], L)
    print(f"--- {name}: {ds['mask'].sum()} voxels; oracle sum {orc.sum():.4g}")
    for rank in (1, 2):
        psi, i_e, b, j_f = fn.fit_factor(c_pop, h, rank=rank)
        pop = fn.factor_bias_half(c_pop, h, qtab, w, aop, rank=rank)
        rel = np.max(np.abs(pop - orc)) / np.max(np.abs(orc))
        print(
            f"  pop rank {rank}: max rel err {rel:.2e}; phi_f values {np.unique(fn.GRID[j_f])}; "
            f"phi_e values {np.unique(fn.GRID[i_e])}"
        )

    pop_pool = fn.factor_bias_half(c_pop, h, qtab, w, aop, pool=True)
    print(f"  pop pooled: max rel err {np.max(np.abs(pop_pool - orc)) / np.max(np.abs(orc)):.2e}")

    # Mean sample cross-covariance over realizations vs expected.
    acc = 0
    n_rep = 40
    for _ in range(n_rep):
        nz = scale * sim.make_noise(cond, rng, ds["mask"], t2s, tes, fields=ds["noise_fields"])
        acc = acc + fn.sample_crosscov(sim.fit_full_model(nz[:, :, s], mixing[s])[2], L)

    acc = acc / n_rep
    err = np.mean(acc - c_pop, axis=0) / np.mean(np.abs(c_pop), axis=0)
    print("  mean sample - expected, relative, by lag (echo 0,0 and 0,3):")
    print("   ", np.round(err[0, 0], 3), np.round(err[0, 3], 3))
    c1 = fn.sample_crosscov(sim.fit_full_model(nz[:, :, s], mixing[s])[2], L)
    for pool in (False, True):
        est = fn.factor_bias_half(c1, h, qtab, w, aop, pool=pool)
        print(
            f"  one realization, pool={pool}: "
            f"est/oracle (sum over comps) {est.sum() / orc.sum():.3f}"
        )
