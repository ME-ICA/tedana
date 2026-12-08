"""Tests for tedana.reporting."""

import json
import re
import shutil
from os.path import dirname, join
from pathlib import Path
from types import SimpleNamespace

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from tedana import io, reporting
from tedana.reporting import html_report
from tedana.tests.test_external_metrics import sample_mixing_matrix
from tedana.tests.test_selection_utils import sample_selector
from tedana.tests.utils import make_test_output_dir


def test_smoke_trim_edge_zeros():
    """Ensures that trim_edge_zeros works with random inputs."""
    arr = np.random.random((100, 100))
    assert reporting.static_figures._trim_edge_zeros(arr) is not None


def test_comp_figures_smoke(tmp_path, monkeypatch):
    """Load component maps once and generate one PNG per component."""
    component_maps = np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2)
    component_maps_file = tmp_path / "components.nii.gz"
    nb.save(nb.Nifti1Image(component_maps, np.eye(4)), component_maps_file)

    reference_img = nb.Nifti1Image(np.zeros((2, 2, 2, 4)), np.eye(4))
    component_table = pd.DataFrame(
        {
            "classification": ["accepted", "rejected"],
            "classification_tags": ["Likely BOLD", "Low variance"],
            "variance explained": [60.0, 40.0],
            "kappa": [10.0, 2.0],
            "rho": [2.0, 10.0],
        },
    )
    mixing = np.arange(8, dtype=float).reshape(4, 2)
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    _, config = io.load_output_config()

    def get_name(description, **kwargs):
        if description == "ICA components img":
            return str(component_maps_file)

        return io._build_output_path(
            config[description],
            description=description,
            out_dir=str(tmp_path),
            prefix="sub-01_",
            **kwargs,
        )

    io_generator = SimpleNamespace(
        get_name=get_name,
        reference_img=reference_img,
        out_dir=str(tmp_path),
        prefix="sub-01_",
    )
    original_load = nb.load
    load_calls = []
    plotted_maps = []

    def tracked_load(filename):
        load_calls.append(filename)
        return original_load(filename)

    def fake_plot_component(**kwargs):
        assert kwargs["stat_img"].shape == (2, 2, 2)
        plotted_maps.append(kwargs["stat_img"].get_fdata())
        Path(kwargs["out_file"]).touch()

    monkeypatch.setattr(reporting.static_figures.nb, "load", tracked_load)
    monkeypatch.setattr(reporting.static_figures, "plot_component", fake_plot_component)

    reporting.static_figures.comp_figures(
        component_table=component_table,
        mixing=mixing,
        io_generator=io_generator,
        png_cmap="coolwarm",
    )

    assert load_calls == [str(component_maps_file)]
    np.testing.assert_array_equal(
        np.stack(plotted_maps, axis=-1),
        component_maps,
    )
    assert sorted(path.name for path in figures_dir.glob("*.png")) == [
        "sub-01_model-tedana_param-components_item-000_boldmap.png",
        "sub-01_model-tedana_param-components_item-001_boldmap.png",
    ]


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


def test_calculate_variance_summary_sets_keys():
    import numpy as np

    selector = sample_selector()
    mixing = sample_mixing_matrix()
    n_vols = mixing.shape[0]
    rng = np.random.default_rng(0)
    data_optcom_masked = rng.standard_normal((50, n_vols))

    reporting.quality_metrics.calculate_variance_summary(selector, data_optcom_masked, mixing)

    ccm = selector.cross_component_metrics_
    for key in (
        "accepted_variance",
        "rejected_variance",
        "unmodeled_variance",
        "retained_variance",
    ):
        assert key in ccm
        assert isinstance(ccm[key], float)

    # Class-wise variance (decomposition frame) sums to ~ total variance explained.
    assert 0.0 <= ccm["retained_variance"] <= 100.0
    assert 0.0 <= ccm["unmodeled_variance"] <= 100.0


def test_plot_heatmap_nonfinite_distances_warns_and_succeeds(tmp_path):
    """Ensure plot_heatmap does not crash when correlation-derived distances are non-finite.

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


def test_plot_stat_mosaic_writes_output(tmp_path):
    import nibabel as nb
    import numpy as np

    from tedana.reporting import static_figures

    affine = np.eye(4)
    data = np.abs(np.random.RandomState(0).randn(12, 12, 12)).astype("float32")
    img = nb.Nifti1Image(data, affine)
    in_file = tmp_path / "map.nii.gz"
    img.to_filename(in_file)
    mask = nb.Nifti1Image(np.ones((12, 12, 12), dtype="int16"), affine)

    out_file = tmp_path / "map.svg"
    static_figures._plot_stat_mosaic(
        in_file=str(in_file), out_file=str(out_file), cmap="Reds", mask_img=mask
    )
    assert out_file.exists()


class _StubIOGenerator:
    """Return paths inside out_dir, like OutputGenerator does for the tree files."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.prefix = ""

    def get_name(self, description):
        names = {
            "ICA decision tree json": "desc-ICA_decision_tree.json",
            "ICA status table tsv": "desc-ICA_status_table.tsv",
        }
        return join(self.out_dir, names[description])


def _render_body(tmp_path, **kwargs):
    """Render the report body template with the minimum viable arguments."""
    # _update_template_bokeh derives the figures directory from the references path.
    references = str(tmp_path / "references.bib")
    shutil.copyfile(join(dirname(reporting.__file__), "../resources/references.bib"), references)
    (tmp_path / "figures").mkdir(exist_ok=True)

    render_kwargs = {
        "bokeh_id": "",
        "info_table": "",
        "about": "",
        "io_generator": io.OutputGenerator(
            nb.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)),
            out_dir=str(tmp_path),
        ),
        "references": references,
        "bokeh_js": "",
        "buttons": "",
        "tsne": "",
        "tree_table": None,
        "status_table": None,
        "qc_card": [],
    }
    render_kwargs.update(kwargs)
    return html_report._update_template_bokeh(**render_kwargs)


def test_update_template_bokeh_omits_empty_tabs(tmp_path):
    """Info/ICA/Carpet are always rendered, but empty Decay and Tree tabs are not."""
    body = _render_body(tmp_path)

    assert 'role="tablist"' in body
    for pane in ("pane-info", "pane-ica", "pane-carpet"):
        assert f'id="{pane}"' in body

    # No decay figures and no tree files, so neither tab should exist at all.
    assert 'id="pane-decay"' not in body
    assert 'id="pane-tree"' not in body
    assert body.count('aria-controls="pane-') == 3

    # ICA is the only tab open on load.
    assert body.count("tab-pane is-active") == 1
    assert '<div class="tab-pane is-active" id="pane-ica"' in body
    assert re.search(r'id="tab-ica"\s+aria-controls="pane-ica" aria-selected="true"', body)
    assert re.search(r'id="tab-info"\s+aria-controls="pane-info" aria-selected="false"', body)


def test_update_template_bokeh_decay_tab_needs_only_one_figure_set(tmp_path):
    """The Decay tab appears when any one of its figure sets exists, not only all of them."""
    figures = tmp_path / "figures"
    figures.mkdir()
    for name in ("stat-rmse_desc-decay_boldmap.svg", "stat-rmse_desc-decay_timeseries.svg"):
        (figures / name).touch()

    body = _render_body(tmp_path)

    assert 'id="pane-decay"' in body
    assert body.count('aria-controls="pane-') == 4


def test_update_template_bokeh_tree_tab(tmp_path):
    """The Tree tab appears when the decision tree tables were generated."""
    body = _render_body(tmp_path, tree_table="<table></table>", status_table="<table></table>")

    assert 'id="pane-tree"' in body
    assert body.count('aria-controls="pane-') == 4


def test_update_template_bokeh_tab_order(tmp_path):
    """Tree sits next to ICA, and the panes follow the same order as the tabs."""
    figures = tmp_path / "figures"
    figures.mkdir()
    for name in ("stat-rmse_desc-decay_boldmap.svg", "stat-rmse_desc-decay_timeseries.svg"):
        (figures / name).touch()

    body = _render_body(tmp_path, tree_table="<table></table>", status_table="<table></table>")

    expected = ["pane-info", "pane-ica", "pane-tree", "pane-carpet", "pane-decay"]
    assert re.findall(r'aria-controls="(pane-[a-z]+)"', body) == expected
    assert re.findall(r'<div class="tab-pane[^"]*" id="(pane-[a-z]+)"', body) == expected


def test_generate_tree_tables_missing_files(tmp_path):
    """Missing decision tree files should not raise, just yield no tables."""
    tree_table, status_table = html_report._generate_tree_tables(_StubIOGenerator(str(tmp_path)))

    assert tree_table is None
    assert status_table is None


def test_generate_tree_tables(tmp_path):
    """Nodes missing n_true/n_false or with a list node_label should still render."""
    tree = {
        "nodes": [
            {
                "functionname": "manual_classify",
                "outputs": {
                    "decision_node_idx": 0,
                    "node_label": "Set all to unclassified",
                    "n_true": 39,
                    "n_false": 0,
                    "used_metrics": [],
                },
            },
            {
                # This node reports no n_true/n_false and labels itself with a list,
                # both of which happen in real decision trees.
                "functionname": "calc_kappa_elbow",
                "outputs": {
                    "decision_node_idx": 1,
                    "node_label": ["countsigFS0>countsigFT2", "countsigFT2>0"],
                    "used_metrics": ["kappa", "rho"],
                },
            },
        ]
    }
    (tmp_path / "desc-ICA_decision_tree.json").write_text(json.dumps(tree))
    pd.DataFrame({"Component": ["ICA_00"], "Node 0": ["accepted"]}).to_csv(
        tmp_path / "desc-ICA_status_table.tsv", sep="\t", index=False
    )

    tree_table, status_table = html_report._generate_tree_tables(_StubIOGenerator(str(tmp_path)))

    assert "Set all to unclassified" in tree_table
    assert "countsigFS0&gt;countsigFT2, countsigFT2&gt;0" in tree_table
    assert "kappa, rho" in tree_table
    assert "pure-table" in tree_table
    assert "ICA_00" in status_table


def _qc_card_labels(sections):
    return {r["label"]: r["value"] for section in sections for r in section["rows"]}


def test_generate_qc_card_rows():
    component_table = pd.DataFrame(
        {
            "classification": ["accepted", "accepted", "rejected"],
            "variance explained": [30.0, 26.4, 43.6],
        }
    )
    ccm = {
        "accepted_variance": 56.4,
        "rejected_variance": 43.6,
        "unmodeled_variance": 12.0,
        "retained_variance": 70.0,
        "n_echos": 4,
    }
    # Values as read back from desc-decay_metrics.json (T2* in seconds, string keys).
    decay = {
        "t2star_mean": 0.0382,
        "rmse_median": 2.8,
        "n_voxels_fit_mask": 139812,
        "good_echo_voxel_counts": {"10": 5, "2": 7, "4": 139800},
    }

    sections = html_report._generate_qc_card(
        component_table=component_table,
        cross_comp_metrics_dict=ccm,
        decay_metrics_dict=decay,
        kappa_elbow=12.7,
        rho_elbow=9.4,
        n_vols=200,
        n_comps=3,
        tree_node_count=8,
    )

    titles = [section["title"] for section in sections]
    assert titles == [
        "Components and variance",
        "Decision criteria",
        "Data dimensions",
        "Decay model",
    ]
    labels = _qc_card_labels(sections)
    assert labels["Components"] == "3 total | 2 accepted | 1 rejected"
    assert "56.4%" in labels["Accepted modeled variance"]
    assert "12.0%" in labels["Unmodeled variance"]
    assert labels["Mean T2*"] == "38.2 ms"
    assert labels["Voxels by good-echo count"] == "2 echoes: 7 | 4 echoes: 139800 | 10 echoes: 5"
    assert "tedana version" not in labels
    # Missing decay sub-fields (here n_voxels_base_mask) degrade to "n/a", never "None".
    assert "None" not in labels["Fit-mask voxels"]
    assert "n/a" in labels["Fit-mask voxels"]


def test_generate_qc_card_omits_decay_when_absent():
    component_table = pd.DataFrame({"classification": ["accepted"], "variance explained": [100.0]})
    sections = html_report._generate_qc_card(
        component_table=component_table,
        cross_comp_metrics_dict={},
        decay_metrics_dict=None,
        kappa_elbow=None,
        rho_elbow=None,
        n_vols=100,
        n_comps=1,
        tree_node_count=None,
    )
    assert "Decay model" not in [section["title"] for section in sections]
    assert "Mean T2*" not in _qc_card_labels(sections)
    assert "Temporal censoring" not in [section["title"] for section in sections]


def test_generate_qc_card_censoring_section():
    """A censored run gets a censoring section built from the censoring JSON."""
    component_table = pd.DataFrame({"classification": ["accepted"], "variance explained": [100.0]})
    censoring = {
        "NumberOfVolumes": 100,
        "NumberOfRetainedVolumes": 90,
        "NumberOfCensoredVolumes": 10,
        "CensoredFraction": 0.1,
        "LongestCensoredRun": 4,
        "ProjectionMapsConditionNumber": 21.5,
        "RetainedProjectionCorrelation": [0.99, 0.95, 0.999],
    }
    sections = html_report._generate_qc_card(
        component_table=component_table,
        cross_comp_metrics_dict={},
        decay_metrics_dict=None,
        kappa_elbow=None,
        rho_elbow=None,
        n_vols=100,
        n_comps=1,
        tree_node_count=None,
        censoring_dict=censoring,
    )
    assert sections[-1]["title"] == "Temporal censoring"
    labels = _qc_card_labels(sections)
    assert labels["Volumes"] == "90 retained | 10 censored (10.0%)"
    assert labels["Longest censored run"] == "4"
    assert labels["Projection condition number"] == "21.5"
    assert labels["Projection vs. fitted correlation"] == "min 0.950 | median 0.990"


def test_update_template_bokeh_renders_qc_card_sections(tmp_path):
    qc_card = [
        {
            "title": "Components and variance",
            "rows": [{"label": "Components", "value": "2 total"}],
        },
        {"title": "Decay model", "rows": [{"label": "Mean T2*", "value": "30.0 ms"}]},
    ]

    body = _render_body(tmp_path, qc_card=qc_card)

    assert "Components and variance" in body
    assert "Decay model" in body
    assert "30.0 ms" in body
    assert body.index("Components and variance") < body.index("Decay model")


def test_pca_results_writes_svgs(tmp_path):
    import numpy as np

    from tedana.reporting import static_figures

    (tmp_path / "figures").mkdir()

    n = 12
    criteria = np.random.RandomState(0).rand(3, n)
    n_components = np.array([3, 4, 5, 6, 7])
    all_varex = np.linspace(0.1, 1.0, n)

    io_generator = io.OutputGenerator(
        nb.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)),
        out_dir=str(tmp_path),
    )
    static_figures.pca_results(criteria, n_components, all_varex, io_generator)

    assert (tmp_path / "figures" / "model-tedana+PCA_desc-criteria_metrics.svg").exists()
    assert (tmp_path / "figures" / "model-tedana+PCA_desc-varexp_metrics.svg").exists()
    assert not (tmp_path / "figures" / "model-tedana+PCA_desc-criteria_metrics.png").exists()


def test_update_template_bokeh_pca_tab(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()
    for name in (
        "model-tedana+PCA_desc-criteria_metrics.svg",
        "model-tedana+PCA_desc-varexp_metrics.svg",
    ):
        (figures / name).touch()

    body = _render_body(tmp_path)

    assert 'id="tab-pca"' in body
    assert 'id="pane-pca"' in body
    assert 'id="pcaCriteriaPlot"' in body
    assert 'id="pcaVariancePlot"' in body
    # PCA pane sits between Info and ICA.
    assert body.index('id="pane-info"') < body.index('id="pane-pca"') < body.index('id="pane-ica"')


def test_update_template_bokeh_omits_empty_curvefit_quality(tmp_path):
    """The Curve-fit quality heading is not shown when it would have no content."""
    figures = tmp_path / "figures"
    figures.mkdir()
    # T2* estimate present (so the Decay tab exists), but no RMSE/variance/failures.
    for name in ("T2starmap.svg", "desc-histogram_T2starmap.svg"):
        (figures / name).touch()

    body = _render_body(tmp_path)

    assert 'id="pane-decay"' in body
    assert "Parameter estimates" in body
    assert "Curve-fit quality" not in body


def test_update_template_bokeh_no_pca_tab(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()

    body = _render_body(tmp_path)

    assert 'id="pane-pca"' not in body
    assert 'id="tab-pca"' not in body


def _orthogonal_decomposition(n_vols=60, n_comps=4, n_voxels=20, seed=0):
    """Build data from zero-mean, orthogonal component time series plus orthogonal noise."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n_vols, n_comps + n_voxels))
    raw -= raw.mean(axis=0)
    basis, _ = np.linalg.qr(raw)
    mixing = basis[:, :n_comps]
    noise = basis[:, n_comps:].T
    betas = rng.standard_normal((n_voxels, n_comps))
    data = betas.dot(mixing.T) + 0.5 * noise + 10  # Constant offset is removed
    return data, mixing


def test_calculate_variance_explained_maps_orthogonal():
    """With orthogonal components, the accepted, rejected, and unmodeled maps sum to 100."""
    data, mixing = _orthogonal_decomposition()
    # One voxel with no variance, and one fully explained by the components
    data[0, :] = 5
    data[1, :] = mixing.dot([1, -2, 0.5, 3])
    component_table = pd.DataFrame(
        {"classification": ["accepted", "rejected", "accepted", "rejected"]}
    )

    maps = reporting.quality_metrics.calculate_variance_explained_maps(
        data,
        mixing,
        component_table,
    )

    assert set(maps) == {"total", "accepted", "rejected", "unmodeled"}
    for values in maps.values():
        assert values.shape == (data.shape[0],)
        assert np.all(values >= 0)
        assert np.all(values <= 100 + 1e-8)
        assert values[0] == 0

    np.testing.assert_allclose(maps["unmodeled"][1:], 100 - maps["total"][1:], atol=1e-8)
    np.testing.assert_allclose(maps["total"][1], 100)
    np.testing.assert_allclose(
        (maps["accepted"] + maps["rejected"] + maps["unmodeled"])[1:],
        100,
    )

    # Variance explained by the full model matches R-squared from a direct fit
    dmdata = data[2:] - data[2:].mean(axis=1, keepdims=True)
    resid = dmdata - dmdata.dot(mixing).dot(mixing.T)
    r2 = 100 * (1 - (resid**2).sum(axis=1) / (dmdata**2).sum(axis=1))
    np.testing.assert_allclose(maps["total"][2:], r2)


def test_calculate_variance_explained_maps_no_table():
    """Without a component table, only the total map is calculated."""
    data, mixing = _orthogonal_decomposition()
    maps = reporting.quality_metrics.calculate_variance_explained_maps(data, mixing)
    assert set(maps) == {"total"}


def _ica_varexp_svg(desc):
    """Name of the bidsv1.11.2 ICA variance explained figure for a report button's desc."""
    entities = {
        "ICA": "",
        "ICAAccepted": "_desc-accepted",
        "ICARejected": "_desc-rejected",
        "ICAUnmodeled": "_desc-unmodeled",
    }
    return f"model-tedana_stat-varexp{entities[desc]}_boldmap.svg"


def _varexp_io_generator(tmp_path, n_voxels):
    """Make an OutputGenerator over a small 3D grid whose mask has ``n_voxels`` voxels."""
    from tedana.io import OutputGenerator

    mask_arr = np.zeros((4, 4, 4), dtype=np.int16)
    mask_arr.flat[:n_voxels] = 1
    mask_img = nb.Nifti1Image(mask_arr, np.eye(4))
    io_generator = OutputGenerator(mask_img, out_dir=str(tmp_path))
    io_generator.mask = mask_img
    io_generator.save_file(mask_arr[mask_arr > 0], "adaptive mask img")
    return io_generator


@pytest.mark.parametrize("include_pca", [True, False])
def test_write_and_plot_variance_explained_maps(tmp_path, include_pca):
    """The maps are written in percent, and only maps from this run are plotted."""
    data, mixing = _orthogonal_decomposition(n_voxels=40)
    io_generator = _varexp_io_generator(tmp_path, n_voxels=data.shape[0])
    # Restrict to a subset of the voxels, as the workflow does with the denoising mask
    mask = np.ones(data.shape[0], dtype=bool)
    mask[:5] = False
    component_table = pd.DataFrame(
        {"classification": ["accepted", "rejected", "accepted", "rejected"]}
    )
    if include_pca:
        # The rejected PCA component should be excluded from the PCA map
        pca_mixing = np.column_stack([mixing[:, :2], mixing[:, 2:].sum(axis=1)])
        io_generator.save_file(pd.DataFrame(pca_mixing), "PCA mixing tsv")
        io_generator.save_file(
            pd.DataFrame({"classification": ["accepted", "accepted", "rejected"]}),
            "PCA metrics tsv",
        )

    reporting.quality_metrics.write_variance_explained_maps(
        data_optcom=data,
        mixing=mixing,
        component_table=component_table,
        mask=mask,
        io_generator=io_generator,
        include_pca=include_pca,
    )

    ica_keys = [
        "ICA varexp img",
        "ICA accepted varexp img",
        "ICA rejected varexp img",
        "ICA unmodeled varexp img",
    ]
    expected_keys = ica_keys + (["PCA varexp img"] if include_pca else [])
    for key in expected_keys:
        values = nb.load(io_generator.get_name(key)).get_fdata().ravel()[: data.shape[0]]
        assert np.all(values[:5] == 0)
        assert np.all(values[5:] >= 0)
        assert np.all(values[5:] <= 100 + 1e-4)

    assert ("PCA varexp img" in io_generator.registry) == include_pca

    if include_pca:
        expected = reporting.quality_metrics.calculate_variance_explained_maps(
            data[mask],
            mixing[:, :2],
        )["total"]
        pca_map = nb.load(io_generator.get_name("PCA varexp img")).get_fdata().ravel()
        np.testing.assert_allclose(pca_map[5 : data.shape[0]], expected, rtol=1e-5)

    reporting.static_figures.plot_variance_explained_maps(io_generator=io_generator)

    figures = tmp_path / "figures"
    for desc in ("ICA", "ICAAccepted", "ICARejected", "ICAUnmodeled"):
        svg = (figures / _ica_varexp_svg(desc)).read_text()
        # Colorbar ticks are integers, not nilearn's default "%.2g" (which gives "1e+02")
        assert "<!-- 100 -->" in svg
        assert "1e+02" not in svg

    assert (figures / "model-tedana+PCA_stat-varexp_boldmap.svg").exists() == include_pca


def test_plot_variance_explained_maps_skips_inherited_maps(tmp_path):
    """Maps that are only in the original run's registry are not plotted (ica_reclassify)."""
    from tedana.io import OutputGenerator

    data, _ = _orthogonal_decomposition(n_voxels=40)
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    orig_generator = _varexp_io_generator(orig_dir, n_voxels=data.shape[0])
    values = np.linspace(0, 100, data.shape[0])
    for key in ("PCA varexp img", "ICA varexp img"):
        orig_generator.save_file(values, key)

    new_dir = tmp_path / "reclassify"
    io_generator = OutputGenerator(
        orig_generator.mask,
        out_dir=str(new_dir),
        old_registry={"root": str(orig_dir), **orig_generator.registry},
    )
    io_generator.mask = orig_generator.mask
    io_generator.save_file(values, "ICA varexp img")

    reporting.static_figures.plot_variance_explained_maps(io_generator=io_generator)

    figures = [path.name for path in (new_dir / "figures").iterdir()]
    assert figures == ["model-tedana_stat-varexp_boldmap.svg"]


def test_write_variance_explained_maps_censoring():
    """With a sample mask, the maps describe the retained volumes only."""
    test_dir = make_test_output_dir("variance-explained-maps-censoring")
    data, mixing = _orthogonal_decomposition(n_voxels=40)
    n_vols = data.shape[1]
    sample_mask = np.ones(n_vols, dtype=bool)
    sample_mask[[2, 3, n_vols - 1]] = False
    data[:, ~sample_mask] += 1e4
    component_table = pd.DataFrame(
        {"classification": ["accepted", "rejected", "accepted", "rejected"]}
    )
    io_generator = _varexp_io_generator(test_dir, n_voxels=data.shape[0])

    # As in the workflow, the PCA mixing matrix is n/a at censored volumes
    pca_mixing = mixing.copy()
    pca_mixing[~sample_mask, :] = np.nan
    io_generator.save_file(pd.DataFrame(pca_mixing), "PCA mixing tsv")
    io_generator.save_file(
        pd.DataFrame({"classification": ["accepted"] * mixing.shape[1]}),
        "PCA metrics tsv",
    )

    reporting.quality_metrics.write_variance_explained_maps(
        data_optcom=data,
        mixing=mixing,
        component_table=component_table,
        mask=np.ones(data.shape[0], dtype=bool),
        io_generator=io_generator,
        sample_mask=sample_mask,
    )

    expected = reporting.quality_metrics.calculate_variance_explained_maps(
        data[:, sample_mask],
        mixing[sample_mask, :],
        component_table,
    )
    for key, label in (
        ("ICA varexp img", "total"),
        ("ICA accepted varexp img", "accepted"),
        ("ICA rejected varexp img", "rejected"),
        ("ICA unmodeled varexp img", "unmodeled"),
        ("PCA varexp img", "total"),
    ):
        values = nb.load(io_generator.get_name(key)).get_fdata().ravel()[: data.shape[0]]
        np.testing.assert_allclose(values, expected[label], rtol=1e-5, err_msg=key)


def test_update_template_bokeh_ica_variance_maps(tmp_path):
    """The ICA variance explained maps appear in the ICA tab without creating a PCA tab."""
    figures = tmp_path / "figures"
    figures.mkdir()
    for desc in ("ICA", "ICAAccepted", "ICARejected", "ICAUnmodeled"):
        (figures / _ica_varexp_svg(desc)).touch()

    body = _render_body(tmp_path)

    assert "ICA variance explained maps" in body
    ica_pane = body[body.index('id="pane-ica"') : body.index('id="pane-carpet"')]
    # One button per map switches a single image, which starts on the full ICA map
    for desc in ("ICA", "ICAAccepted", "ICARejected", "ICAUnmodeled"):
        assert f'id="varexpButton{desc}"' in ica_pane
        assert f'data-src="./figures/{_ica_varexp_svg(desc)}"' in ica_pane

    assert ica_pane.count('id="imgVarexpPlot"') == 1
    assert 'src="./figures/model-tedana_stat-varexp_boldmap.svg"' in ica_pane
    assert re.search(r'id="varexpButtonICA"[^>]*aria-pressed="true"', ica_pane)
    assert re.search(r'id="varexpButtonICARejected"[^>]*aria-pressed="false"', ica_pane)
    assert "function updateVarexpPlot" in body

    assert 'id="pane-pca"' not in body


def test_update_template_bokeh_ica_variance_maps_skips_missing(tmp_path):
    """Buttons are only shown for maps that exist."""
    figures = tmp_path / "figures"
    figures.mkdir()
    for desc in ("ICA", "ICAUnmodeled"):
        (figures / _ica_varexp_svg(desc)).touch()

    body = _render_body(tmp_path)

    assert 'id="varexpButtonICA"' in body
    assert 'id="varexpButtonICAUnmodeled"' in body
    assert 'id="varexpButtonICAAccepted"' not in body
    assert 'id="varexpButtonICARejected"' not in body


def test_update_template_bokeh_pca_variance_map_only(tmp_path):
    """A PCA variance explained map alone creates the PCA tab, without the maPCA figures."""
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "model-tedana+PCA_stat-varexp_boldmap.svg").touch()

    body = _render_body(tmp_path)

    assert 'id="pane-pca"' in body
    assert 'id="pcaVarexpMap"' in body
    assert 'id="pcaCriteriaPlot"' not in body
    assert "ICA variance explained maps" not in body


def test_plot_variance_explained_maps_share_slices(tmp_path, monkeypatch):
    """All variance explained maps are drawn on the same slices, chosen from the base mask."""
    from tedana.io import OutputGenerator
    from tedana.reporting import static_figures

    rng = np.random.default_rng(0)
    mask_arr = np.zeros((12, 12, 12), dtype=np.int16)
    mask_arr[2:10, 2:10, 2:10] = 1
    mask_img = nb.Nifti1Image(mask_arr, np.eye(4))
    io_generator = OutputGenerator(mask_img, out_dir=str(tmp_path))
    io_generator.mask = mask_img

    # Maps with very different spatial patterns, which nilearn would otherwise slice differently
    n_voxels = int(mask_arr.sum())
    for key, _ in static_figures.VARIANCE_EXPLAINED_FIGURES:
        values = np.zeros(n_voxels)
        hot = rng.choice(n_voxels, size=5, replace=False)
        values[hot] = 100
        io_generator.save_file(values, key)

    from nilearn.plotting.displays import MosaicSlicer

    # Record the slices of every mosaic display that a map is drawn on
    drawn = []
    original_add_overlay = MosaicSlicer.add_overlay

    def _record(self, *args, **kwargs):
        drawn.append({d: tuple(float(c) for c in cs) for d, cs in self.cut_coords.items()})
        return original_add_overlay(self, *args, **kwargs)

    monkeypatch.setattr(MosaicSlicer, "add_overlay", _record)

    static_figures.plot_variance_explained_maps(io_generator=io_generator)

    assert len(drawn) == len(static_figures.VARIANCE_EXPLAINED_FIGURES)
    assert all(slices == drawn[0] for slices in drawn)

    # The mask spans voxels 2-9 in each direction, and the affine is the identity, so the
    # slices are evenly spaced strictly inside that range
    expected = tuple(float(c) for c in np.linspace(2, 9, 9)[1:-1])
    assert drawn[0] == {"x": expected, "y": expected, "z": expected}
    for _, figure_key in static_figures.VARIANCE_EXPLAINED_FIGURES:
        assert Path(io_generator.get_name(figure_key)).exists()
