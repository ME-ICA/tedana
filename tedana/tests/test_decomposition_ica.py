"""Tests for tedana.decomposition.ica."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from tedana.decomposition import ica


def _simulate(n_samples=5000, n_vols=40, n_sources=5):
    """Mix non-Gaussian sources into noiseless data."""
    rng = np.random.default_rng(0)
    sources = rng.laplace(size=(n_samples, n_sources))
    mixing = rng.normal(size=(n_vols, n_sources))
    return sources @ mixing.T, mixing


def _matched_correlations(mixing1, mixing2):
    """Return absolute correlations between one-to-one matched components."""
    n_comps = mixing1.shape[1]
    corrs = np.abs(np.corrcoef(mixing1.T, mixing2.T)[:n_comps, n_comps:])
    return corrs[linear_sum_assignment(-corrs)]


@pytest.mark.parametrize("n_standard_iter", [0, 2, 50])
def test_damped_fastica_recovers_sources(n_standard_iter):
    """Damped FastICA finds the true mixing matrix, with or without standard iterations."""
    data, true_mixing = _simulate()
    sklearn_ica = FastICA(n_components=5, random_state=42).fit(data)

    mixing, n_iter, converged = ica.damped_fastica(
        data,
        whitening=sklearn_ica.whitening_,
        seed=42,
        maxit=500,
        n_standard_iter=n_standard_iter,
    )

    assert converged
    assert n_iter < 500
    assert _matched_correlations(mixing, true_mixing).min() > 0.99


def test_damped_fastica_matches_sklearn_before_damping():
    """The first iterations are the same as those of standard FastICA."""
    data, _ = _simulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        sklearn_ica = FastICA(n_components=5, random_state=42, max_iter=3).fit(data)

    mixing, n_iter, converged = ica.damped_fastica(
        data,
        whitening=sklearn_ica.whitening_,
        seed=42,
        maxit=3,
    )

    assert n_iter == 3
    assert not converged
    np.testing.assert_allclose(
        stats.zscore(mixing, axis=0),
        stats.zscore(sklearn_ica.mixing_, axis=0),
        rtol=1e-6,
        atol=1e-8,
    )


def test_decorrelate_singular_matrix():
    """A singular matrix still produces a finite, orthogonal matrix."""
    orthogonal = ica._decorrelate(np.diag([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(orthogonal @ orthogonal.T, np.eye(3), atol=1e-12)


def test_f_ica_uses_damping_only_after_failure(monkeypatch):
    """Damping is skipped if standard FastICA converges, and reuses its seed if it does not."""
    data, true_mixing = _simulate()
    seeds = []
    damped_fastica = ica.damped_fastica

    def record_seed(*args, **kwargs):
        seeds.append(kwargs["seed"])
        return damped_fastica(*args, **kwargs)

    monkeypatch.setattr(ica, "damped_fastica", record_seed)

    expected = stats.zscore(FastICA(n_components=5, random_state=42).fit(data).mixing_, axis=0)
    mixing, seed = ica.f_ica(data, n_components=5, fixed_seed=42, maxit=500, maxrestart=2)
    assert seeds == []
    assert seed == 42
    np.testing.assert_allclose(mixing, expected)

    class NonConvergingFastICA(FastICA):
        """FastICA that always warns about convergence."""

        def fit(self, data):
            super().fit(data)
            warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)
            return self

    monkeypatch.setattr(ica, "FastICA", NonConvergingFastICA)
    mixing, seed = ica.f_ica(data, n_components=5, fixed_seed=42, maxit=500, maxrestart=2)
    assert seeds == [42]
    assert seed == 42
    assert _matched_correlations(mixing, true_mixing).min() > 0.99


@pytest.mark.parametrize("maxrestart", [0, 1, 2, 10])
def test_f_ica_uses_new_seed_for_every_restart(monkeypatch, maxrestart):
    """Every failed attempt uses a new seed, and the last one is returned."""
    seeds = []
    damped_seeds = []

    class NonConvergingFastICA:
        """Stand-in for FastICA that always warns about convergence."""

        def __init__(self, n_components, max_iter, random_state, **kwargs):
            self.n_components = n_components
            self.n_iter_ = max_iter
            self.random_state = random_state
            self.whitening_ = None
            self.kwargs = kwargs

        def fit(self, data):
            seeds.append(self.random_state)
            self.n_features_in_ = data.shape[1]
            warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)

    def nonconverging_damped_fastica(data, whitening, seed, maxit):
        assert whitening is None
        damped_seeds.append(seed)
        return np.random.default_rng(seed).normal(size=(data.shape[1], 3)), maxit, False

    monkeypatch.setattr(ica, "FastICA", NonConvergingFastICA)
    monkeypatch.setattr(ica, "damped_fastica", nonconverging_damped_fastica)

    mixing, seed = ica.f_ica(
        np.zeros((20, 10)),
        n_components=3,
        fixed_seed=42,
        maxit=5,
        maxrestart=maxrestart,
    )

    assert seeds == list(range(42, 42 + maxrestart + 1))
    assert damped_seeds == seeds
    assert seed == seeds[-1]

    # The returned seed must be the one that produced the returned mixing matrix.
    expected = np.random.default_rng(seed).normal(size=(10, 3))
    np.testing.assert_allclose(mixing, stats.zscore(expected, axis=0))
