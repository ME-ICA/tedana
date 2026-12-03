"""Tests for tedana.selection.tedpca."""

import numpy as np
import pandas as pd
import pytest

from tedana.selection.selection_utils import getelbow
from tedana.selection.tedpca import _get_midrange_elbow, kundu_tedpca
from tedana.stats import getfbounds

N_ECHOS = 4


def _make_component_table(n_components=100):
    """Create a PCA component table in which kappa and rho are not in descending order."""
    rng = np.random.default_rng(0)
    varex = np.exp(-np.arange(n_components) / 10)
    return pd.DataFrame(
        {
            "kappa": rng.permutation(np.geomspace(150, 5, n_components)),
            "rho": rng.permutation(np.geomspace(100, 5, n_components)),
            "normalized variance explained": 100 * varex / varex.sum(),
        }
    )


def _make_high_kappa_rho_table(n_components=100):
    """Create a PCA component table in which only the variance-based criteria matter."""
    component_table = _make_component_table(n_components)
    component_table["kappa"] = np.linspace(200, 50, n_components)
    component_table["rho"] = np.linspace(150, 40, n_components)
    return component_table


def test_get_midrange_elbow_ignores_order():
    """The elbow should not depend on the order of the components."""
    # The elbow of these values is 13, and 5 and 40 are outside the limits
    values = pd.Series([13.0, 5.0, 17.0, 12.8, 16.0, 40.0, 12.9, 12.7])

    assert _get_midrange_elbow(values, fmin=10, fmid=18) == 13
    assert _get_midrange_elbow(values.sort_values(), fmin=10, fmid=18) == 13


@pytest.mark.parametrize("kdaw, rdaw", [(-1, 1), (-1, -1), (10, -1)])
def test_kundu_tedpca_elbow_weights(kdaw, rdaw):
    """Weights of -1 should take the thresholds from the elbows of the mid-range values."""
    component_table = _make_component_table()
    kappa = component_table["kappa"].copy()
    rho = component_table["rho"].copy()
    varex = component_table["normalized variance explained"].copy()
    fmin, fmid, _ = getfbounds(N_ECHOS)

    out_table, _ = kundu_tedpca(component_table, n_echos=N_ECHOS, kdaw=kdaw, rdaw=rdaw)

    if kdaw == -1:
        kappa_thr = _get_midrange_elbow(kappa, fmin, fmid)
    else:
        kappa_elbow = getelbow(kappa.to_numpy(), return_val=True)
        kappa_thr = np.average(sorted([fmin, kappa_elbow / 2, fmid]), weights=[kdaw, 1, 1])

    rho_thr = _get_midrange_elbow(rho, fmin, fmid)
    varex_thr = getelbow(varex.to_numpy(), return_val=True)
    expected = (kappa <= kappa_thr) & (rho <= rho_thr) & (varex <= varex_thr)

    assert expected.any()
    has_p001 = out_table["rationale"].str.contains("P001")
    np.testing.assert_array_equal(has_p001, expected)

    # Only a kappa weight of -1 turns on stabilization
    assert out_table["rationale"].str.contains("P006").any() == (kdaw == -1)


def test_kundu_tedpca_stabilize_cumulative_variance():
    """Only components past 95% cumulative variance should get P005."""
    component_table = _make_high_kappa_rho_table()
    past_cutoff = np.cumsum(component_table["normalized variance explained"].values) >= 95

    component_table, _ = kundu_tedpca(component_table, n_echos=4, stabilize=True)

    has_p005 = component_table["rationale"].str.contains("P005").values
    np.testing.assert_array_equal(has_p005, past_cutoff)
    accepted = (component_table["classification"] == "accepted").values
    np.testing.assert_array_equal(accepted, ~past_cutoff)


def test_kundu_tedpca_no_stabilize():
    """The cumulative variance criterion should not be used without stabilize."""
    component_table, _ = kundu_tedpca(_make_high_kappa_rho_table(), n_echos=4, stabilize=False)

    assert not component_table["rationale"].str.contains("P005").any()
    assert (component_table["classification"] == "accepted").any()
