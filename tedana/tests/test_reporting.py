"""Tests for tedana.reporting."""

import numpy as np
import pandas as pd
import pytest

from tedana import reporting
from tedana.tests.test_external_metrics import sample_mixing_matrix
from tedana.tests.test_selection_utils import sample_selector


def test_smoke_trim_edge_zeros():
    """Ensures that trim_edge_zeros works with random inputs."""
    arr = np.random.random((100, 100))
    assert reporting.static_figures._trim_edge_zeros(arr) is not None


def test_calculate_rejected_components_impact():
    selector = sample_selector()
    mixing = sample_mixing_matrix()

    component_table = selector.component_table_

    reporting.calculate_rejected_components_impact(selector, mixing)

    # Total matches expecting value in testing data
    assert np.round(
        selector.cross_component_metrics_["total_var_exp_rejected_components_on_accepted"], 4
    ) == np.round(4.0927834, 4)

    assert "Var Exp of rejected to accepted" in selector.component_table_.columns
    rej = component_table[component_table["classification"] == "rejected"]
    acc = component_table[component_table["classification"] == "accepted"]

    assert rej["Var Exp of rejected to accepted"].isna().all()
    assert not acc["Var Exp of rejected to accepted"].isna().all()


def test_calculate_rejected_components_impact_no_rej():
    selector = sample_selector()
    mixing = sample_mixing_matrix()

    component_table = selector.component_table_

    component_table.drop(
        component_table[component_table["classification"] == "rejected"].index, inplace=True
    )

    reporting.calculate_rejected_components_impact(selector, mixing)

    assert "Var Exp of rejected to accepted" in selector.component_table_.columns
    assert selector.component_table_["Var Exp of rejected to accepted"].isna().all()
    assert np.isnan(
        selector.cross_component_metrics_["total_var_exp_rejected_components_on_accepted"]
    )


def test_calculate_rejected_components_impact_no_acc():
    selector = sample_selector()
    mixing = sample_mixing_matrix()

    component_table = selector.component_table_

    component_table.drop(
        component_table[component_table["classification"] == "accepted"].index, inplace=True
    )

    reporting.calculate_rejected_components_impact(selector, mixing)

    assert "Var Exp of rejected to accepted" in selector.component_table_.columns
    assert selector.component_table_["Var Exp of rejected to accepted"].isna().all()
    assert np.isnan(
        selector.cross_component_metrics_["total_var_exp_rejected_components_on_accepted"]
    )


def test_plot_heatmap_nonfinite_distances_warns_and_succeeds(tmp_path):
    """plot_heatmap should not crash when correlation-derived distances are non-finite.

    This can happen when an external regressor has zero variance (constant time series),
    which yields NaNs in the correlation computations used for hierarchical clustering.
    """

    # Construct a correlation matrix with one regressor that has a constant
    # correlation pattern across components, which yields zero variance and
    # can produce non-finite correlations when clustering regressors.
    correlation_df = pd.DataFrame(
        {
            "ICA_00": [0.5, 0.1],
            "ICA_01": [0.5, -0.2],
        },
        index=["constant", "varying"],
    )

    # component_table needs at least one model column that matches the regex
    # used in plot_heatmap: "(R2stat .* model)".
    component_table = pd.DataFrame(
        {
            "Component": ["ICA_00", "ICA_01"],
            "R2stat demo model": [0.1, 0.9],
        },
        index=[0, 1],
    )

    out_file = tmp_path / "heatmap.png"

    with pytest.warns(UserWarning, match=r"Non-finite correlations detected.*constant"):
        reporting.static_figures.plot_heatmap(
            correlation_df=correlation_df,
            component_table=component_table,
            out_file=str(out_file),
        )

    assert out_file.exists()


def _write_comptable(path, with_p_s0_gt_t2=True):
    """Write a minimal component table TSV for dynamic-figure tests."""
    n = 6
    rng = np.random.default_rng(0)
    data = {
        "Component": [f"ICA_{i:03d}" for i in range(n)],
        "kappa": rng.uniform(5, 40, n),
        "rho": rng.uniform(5, 20, n),
        "variance explained": rng.uniform(0.1, 5, n),
        "normalized variance explained": rng.uniform(0.001, 0.05, n),
        "Var Exp of rejected to accepted": rng.uniform(0, 1, n),
        "classification": ["accepted", "rejected"] * (n // 2),
        "classification_tags": ["Likely BOLD"] * n,
    }
    if with_p_s0_gt_t2:
        data["p_s0_gt_t2"] = rng.uniform(0.001, 1.0, n)
    pd.DataFrame(data).to_csv(path, sep="\t", index=False)


def test_create_data_struct_includes_p_s0_gt_t2_rank(tmp_path):
    """The data source gains p_s0_gt_t2 and its (descending) rank when present."""
    path = tmp_path / "comptable.tsv"
    _write_comptable(path, with_p_s0_gt_t2=True)
    cds = reporting.dynamic_figures._create_data_struct(str(path))
    assert "p_s0_gt_t2" in cds.data
    assert "p_s0_gt_t2_rank" in cds.data
    # Rank 1 == highest p, consistent with the kappa/rho rank convention.
    vals = np.asarray(cds.data["p_s0_gt_t2"])
    ranks = np.asarray(cds.data["p_s0_gt_t2_rank"])
    assert ranks[np.argmax(vals)] == 1


def test_create_data_struct_without_p_s0_gt_t2(tmp_path):
    """The data source omits p_s0_gt_t2 fields when the metric is absent."""
    path = tmp_path / "comptable.tsv"
    _write_comptable(path, with_p_s0_gt_t2=False)
    cds = reporting.dynamic_figures._create_data_struct(str(path))
    assert "p_s0_gt_t2" not in cds.data
    assert "p_s0_gt_t2_rank" not in cds.data


def test_create_sorted_plt_p_s0_gt_t2(tmp_path):
    """A 'p_s0_gt_t2 Rank' sorted plot can be built with a custom elbow label."""
    path = tmp_path / "comptable.tsv"
    _write_comptable(path, with_p_s0_gt_t2=True)
    cds = reporting.dynamic_figures._create_data_struct(str(path))
    fig = reporting.dynamic_figures._create_sorted_plt(
        cds,
        6,
        "p_s0_gt_t2_rank",
        "p_s0_gt_t2",
        title="p_s0_gt_t2 Rank",
        x_label="Components sorted by p_s0_gt_t2",
        y_label="p_s0_gt_t2",
        elbow=0.05,
        elbow_label="p < 0.05",
    )
    assert fig.title.text == "p_s0_gt_t2 Rank"
