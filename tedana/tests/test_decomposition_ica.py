"""Tests for tedana.decomposition.ica."""

import warnings

import numpy as np
import pytest
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

from tedana.decomposition import ica


@pytest.mark.parametrize("maxrestart", [0, 1, 2, 10])
def test_f_ica_uses_new_seed_for_every_restart(monkeypatch, maxrestart):
    """Every failed attempt uses a new seed, and the last one is returned."""
    seeds = []

    class NonConvergingFastICA:
        """Stand-in for FastICA that always warns about convergence."""

        def __init__(self, n_components, max_iter, random_state, **kwargs):
            self.n_components = n_components
            self.n_iter_ = max_iter
            self.random_state = random_state
            self.kwargs = kwargs

        def fit(self, data):
            seeds.append(self.random_state)
            rng = np.random.default_rng(self.random_state)
            self.mixing_ = rng.normal(size=(data.shape[1], self.n_components))
            warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)

    monkeypatch.setattr(ica, "FastICA", NonConvergingFastICA)

    mixing, seed = ica.f_ica(
        np.zeros((20, 10)),
        n_components=3,
        fixed_seed=42,
        maxit=5,
        maxrestart=maxrestart,
    )

    assert seeds == list(range(42, 42 + maxrestart + 1))
    assert seed == seeds[-1]

    # The returned seed must be the one that produced the returned mixing matrix.
    expected = np.random.default_rng(seed).normal(size=(10, 3))
    np.testing.assert_allclose(mixing, stats.zscore(expected, axis=0))
