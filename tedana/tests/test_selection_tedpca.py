"""Tests for tedana.selection.tedpca."""

import numpy as np
import pandas as pd

from tedana.selection.tedpca import kundu_tedpca


def _make_component_table(n_components=100):
    """Create a PCA component table with variance explained in percent.

    Kappa and rho are high enough that only the variance-based criteria matter.
    """
    varex = np.exp(-np.arange(n_components) / 10)
    varex = 100 * varex / varex.sum()
    return pd.DataFrame(
        {
            "kappa": np.linspace(200, 50, n_components),
            "rho": np.linspace(150, 40, n_components),
            "normalized variance explained": varex,
        }
    )


def test_kundu_tedpca_stabilize_cumulative_variance():
    """Only components past 95% cumulative variance should get P005."""
    component_table = _make_component_table()
    past_cutoff = np.cumsum(component_table["normalized variance explained"].values) >= 95

    component_table, _ = kundu_tedpca(component_table, n_echos=4, stabilize=True)

    has_p005 = component_table["rationale"].str.contains("P005").values
    np.testing.assert_array_equal(has_p005, past_cutoff)
    accepted = (component_table["classification"] == "accepted").values
    np.testing.assert_array_equal(accepted, ~past_cutoff)


def test_kundu_tedpca_no_stabilize():
    """The cumulative variance criterion should not be used without stabilize."""
    component_table, _ = kundu_tedpca(_make_component_table(), n_echos=4, stabilize=False)

    assert not component_table["rationale"].str.contains("P005").any()
    assert (component_table["classification"] == "accepted").any()
