"""Tests for tedana.workflows.tedana that do not need downloaded data."""

import json
import warnings

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from tedana import decomposition, gscontrol, metrics
from tedana.decomposition import ica
from tedana.metrics.external import RegressError
from tedana.selection.component_selector import ComponentSelector
from tedana.tests.utils import make_test_output_dir
from tedana.workflows import tedana_workflow
from tedana.workflows.ica_reclassify import ica_reclassify_workflow

TES = [15.0, 30.0, 45.0]


def _write_synthetic_data(tmp_path, n_vols=30):
    """Write small three-echo data and a mask, and return their paths."""
    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    # S0 and T2* vary across voxels, because nilearn cannot plot nearly constant maps
    s0 = rng.uniform(800, 1200, size=(*shape, 1))
    s0 = s0 * (1 + 0.005 * rng.normal(size=(*shape, n_vols)))
    r2s = 1 / rng.uniform(30, 50, size=(*shape, 1))
    r2s = r2s * (1 + 0.005 * rng.normal(size=(*shape, n_vols)))
    # Three BOLD-like signals and two S0 signals, with sparse maps that ICA can separate
    maps = rng.laplace(size=(*shape, 5))
    signals = rng.normal(size=(5, n_vols))
    r2s = r2s * (1 + 0.02 * maps[..., :3] @ signals[:3])
    s0 = s0 * (1 + 0.01 * maps[..., 3:] @ signals[3:])
    files = []
    for i_echo, te in enumerate(TES):
        data = s0 * np.exp(-te * r2s) + rng.normal(size=(*shape, n_vols))
        img = nb.Nifti1Image(data.astype(np.float32), np.eye(4))
        img.header.set_zooms((3, 3, 3, 2))
        files.append(str(tmp_path / f"echo-{i_echo + 1}.nii.gz"))
        img.to_filename(files[-1])

    mask_file = str(tmp_path / "mask.nii.gz")
    nb.Nifti1Image(np.ones(shape, dtype=np.uint8), img.affine).to_filename(mask_file)
    return files, mask_file


@pytest.mark.parametrize(
    ("maxrestart", "failing_seeds"),
    [
        (0, []),
        (1, []),
        (2, [42]),
        (1, [42, 43]),
    ],
)
def test_tedana_workflow_restarts_without_bold(tmp_path, monkeypatch, maxrestart, failing_seeds):
    """Convergence failures and missing BOLD components share the same restart limit."""
    seeds = []

    class FakeFastICA:
        """Stand-in for FastICA that only fails to converge for chosen seeds."""

        def __init__(self, n_components, random_state, **kwargs):
            self.n_components = n_components
            self.n_iter_ = 1
            self.random_state = random_state
            self.kwargs = kwargs

        def fit(self, data):
            seeds.append(self.random_state)
            rng = np.random.default_rng(self.random_state)
            self.mixing_ = rng.normal(size=(data.shape[1], self.n_components))
            if self.random_state in failing_seeds:
                warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)

    monkeypatch.setattr(ica, "FastICA", FakeFastICA)
    monkeypatch.setattr(ComponentSelector, "n_likely_bold_comps_", 0)

    files, mask_file = _write_synthetic_data(tmp_path)
    tedana_workflow(
        files,
        TES,
        out_dir=str(tmp_path / "out"),
        mask=mask_file,
        tedpca=5,
        fixed_seed=42,
        maxrestart=maxrestart,
        no_reports=True,
    )

    assert seeds == list(range(42, 42 + maxrestart + 1))


def _censoring_reported(out_dir):
    """Check whether each part of a run's outputs describes the run as censored."""
    return {
        "table": (out_dir / "desc-censoring_timeseries.tsv").exists(),
        "sidecar": (out_dir / "desc-censoring_timeseries.json").exists(),
        "summary card": "Temporal censoring" in (out_dir / "report.html").read_text(),
        "carpet plot": (
            "volumes censored" in (out_dir / "figures" / "desc-optcom_bold.svg").read_text()
        ),
    }


def test_tedana_workflow_uncensored_rerun():
    """An uncensored rerun in the same directory does not report the old censoring."""
    test_dir = make_test_output_dir("tedana-uncensored-rerun")
    files, mask_file = _write_synthetic_data(test_dir)
    out_dir = test_dir / "out"
    reclassify_dir = test_dir / "reclassify"
    for exclude, overwrite in (("3,4,20", False), (None, True)):
        tedana_workflow(
            files,
            TES,
            out_dir=str(out_dir),
            mask=mask_file,
            tedpca=5,
            maxrestart=0,
            exclude=exclude,
            overwrite=overwrite,
        )
        reported = _censoring_reported(out_dir)
        assert set(reported.values()) == {exclude is not None}, reported
        assert ("were censored" in (out_dir / "boilerplate.txt").read_text()) == (
            exclude is not None
        )

        # Reclassification follows the run that it starts from
        ica_reclassify_workflow(
            str(out_dir / "desc-tedana_registry.json"),
            accept=[0],
            out_dir=str(reclassify_dir),
            overwrite=overwrite,
        )
        reported = _censoring_reported(reclassify_dir)
        assert set(reported.values()) == {exclude is not None}, reported


@pytest.mark.parametrize(
    ("convention", "expected", "unexpected"),
    [
        (
            "bids",
            [
                "dataset_description.json",
                "sub-01_model-tedana_tree.json",
                "sub-01_model-tedana_statustable.tsv",
                "sub-01_model-tedana_param-components_stat-z_boldmap.nii.gz",
                "sub-01_report.html",
                "sub-01_boilerplate.txt",
                "scripts/open_rica_report.py",
                "figures/sub-01_desc-optcom_bold.svg",
                "figures/sub-01_model-tedana_param-components_item-000_boldmap.png",
            ],
            [
                "sub-01_dataset_description.json",
                "sub-01_tedana_report.html",
                "open_rica_report.py",
            ],
        ),
        (
            "bidsv1.5.0",
            [
                "sub-01_dataset_description.json",
                "sub-01_desc-ICA_decision_tree.json",
                "sub-01_desc-ICA_status_table.tsv",
                "sub-01_desc-ICA_stat-z_components.nii.gz",
                "sub-01_tedana_report.html",
                "sub-01_report.txt",
                "open_rica_report.py",
                "figures/sub-01_carpet_optcom.svg",
                "figures/sub-01_comp_000.png",
            ],
            ["dataset_description.json", "sub-01_report.html", "scripts"],
        ),
    ],
)
def test_tedana_workflow_conventions(tmp_path, convention, expected, unexpected):
    """Outputs, including the report and figures, are named by the convention."""
    files, mask_file = _write_synthetic_data(tmp_path)
    out_dir = tmp_path / "out"
    tedana_workflow(
        files,
        TES,
        out_dir=str(out_dir),
        mask=mask_file,
        tedpca=5,
        maxrestart=0,
        prefix="sub-01",
        convention=convention,
    )

    for name in expected:
        assert (out_dir / name).exists(), name

    for name in unexpected:
        assert not (out_dir / name).exists(), name

    # The report links to the figures by their names in this convention
    if convention == "bids":
        report_name = "sub-01_report.html"
        comp_template = (
            "./figures/sub-01_model-tedana_param-components_item-COMPONENT_NUMBER_boldmap.png"
        )
    else:
        report_name = "sub-01_tedana_report.html"
        comp_template = "./figures/sub-01_comp_COMPONENT_NUMBER.png"

    report = (out_dir / report_name).read_text()
    carpet = next(name for name in expected if name.endswith("bold.svg") or "carpet" in name)
    assert f'"./{carpet}"' in report
    assert comp_template in report

    # dataset_description.json reports the BIDS version that the names follow
    description_name = next(name for name in expected if name.endswith("dataset_description.json"))
    description = json.loads((out_dir / description_name).read_text())
    assert description["BIDSVersion"] == ("1.11.2" if convention == "bids" else "1.5.0")

    # The launcher serves the output directory
    launcher_name = next(name for name in expected if name.endswith("open_rica_report.py"))
    launcher = (out_dir / launcher_name).read_text()
    data_dir = ".." if convention == "bids" else "."
    assert f"DATA_DIR = '{data_dir}'" in launcher


def test_tedana_workflow_censoring_methods_text():
    """The report says where the censored rows of the mixing matrix came from."""
    test_dir = make_test_output_dir("tedana-censoring-methods-text")
    files, mask_file = _write_synthetic_data(test_dir)
    kwargs = {
        "mask": mask_file,
        "tedpca": 5,
        "maxrestart": 0,
        "exclude": "3,4,20",
        "no_reports": True,
    }
    tedana_workflow(files, TES, out_dir=str(test_dir / "ica"), **kwargs)
    mixing_file = str(test_dir / "ica" / "model-tedana_param-mixing_timeseries.tsv")
    tedana_workflow(
        files,
        TES,
        out_dir=str(test_dir / "mix"),
        mixing_file=mixing_file,
        **kwargs,
    )

    estimated = "were estimated by regressing those volumes onto the component maps"
    supplied = "were taken from the user-supplied mixing matrix"
    reports = {
        label: (test_dir / label / "boilerplate.txt").read_text() for label in ("ica", "mix")
    }
    assert estimated in reports["ica"]
    assert supplied not in reports["ica"]
    assert supplied in reports["mix"]
    assert estimated not in reports["mix"]


def test_tedana_workflow_regressor_constant_after_censoring():
    """A task regressor that is only nonzero at censored volumes fails before the T2* fit."""
    test_dir = make_test_output_dir("tedana-regressor-constant-after-censoring")
    files, mask_file = _write_synthetic_data(test_dir)
    rng = np.random.default_rng(0)
    regressors = pd.DataFrame({"motion": rng.standard_normal(30), "task": np.zeros(30)})
    regressors.loc[[3, 4], "task"] = 1
    regressors_file = str(test_dir / "regressors.tsv")
    regressors.to_csv(regressors_file, sep="\t", index=False)
    out_dir = test_dir / "out"
    with pytest.raises(RegressError, match=r"\['task'\]"):
        tedana_workflow(
            files,
            TES,
            out_dir=str(out_dir),
            mask=mask_file,
            tedpca=5,
            tree="demo_external_regressors_single_model",
            external_regressors=regressors_file,
            exclude="3,4,20",
        )

    assert not (out_dir / "T2starmap.nii.gz").exists()


@pytest.mark.parametrize("supply_mixing", [False, True])
def test_tedana_workflow_fits_gsr_data(monkeypatch, supply_mixing):
    """PCA and the component metrics use the data after global signal regression."""
    test_dir = make_test_output_dir(f"tedana-fits-gsr-data-mixing-{supply_mixing}")
    files, mask_file = _write_synthetic_data(test_dir)
    kwargs = {"mask": mask_file, "tedpca": 5, "maxrestart": 0, "no_reports": True}
    if supply_mixing:
        mixing_file = str(test_dir / "mixing.tsv")
        mixing = np.random.default_rng(1).normal(size=(30, 5))
        pd.DataFrame(mixing).to_csv(mixing_file, sep="\t", index=False)
        kwargs["mixing_file"] = mixing_file

    gscontrol_raw = gscontrol.gscontrol_raw
    tedpca = decomposition.tedpca
    generate_metrics = metrics.collect.generate_metrics
    gsr_outputs = []
    fitted = {}

    def record_gsr(**gsr_kwargs):
        gsr_outputs.extend(gscontrol_raw(**gsr_kwargs))
        return tuple(gsr_outputs)

    def record_pca(data_cat, data_optcom, mask, *args, **pca_kwargs):
        fitted["PCA"] = (data_cat[mask], data_optcom[mask])
        return tedpca(data_cat, data_optcom, mask, *args, **pca_kwargs)

    def record_metrics(**metrics_kwargs):
        if metrics_kwargs["label"] == "ICA":
            fitted["metrics"] = (metrics_kwargs["data_cat"], metrics_kwargs["data_optcom"])

        return generate_metrics(**metrics_kwargs)

    monkeypatch.setattr(gscontrol, "gscontrol_raw", record_gsr)
    monkeypatch.setattr(decomposition, "tedpca", record_pca)
    monkeypatch.setattr(metrics.collect, "generate_metrics", record_metrics)
    tedana_workflow(files, TES, out_dir=str(test_dir / "out"), gscontrol=["gsr"], **kwargs)

    assert set(fitted) == ({"metrics"} if supply_mixing else {"PCA", "metrics"})
    for data_cat, data_optcom in fitted.values():
        # Every voxel has three good echoes in these data, so no voxels are masked out
        np.testing.assert_array_equal(data_cat, gsr_outputs[0])
        np.testing.assert_array_equal(data_optcom, gsr_outputs[1])


def test_tedana_workflow_censoring_verbose():
    """The per-echo outputs keep every volume, including the censored ones."""
    test_dir = make_test_output_dir("tedana-censoring-verbose")
    files, mask_file = _write_synthetic_data(test_dir)
    out_dir = test_dir / "out"
    tedana_workflow(
        files,
        TES,
        out_dir=str(out_dir),
        mask=mask_file,
        tedpca=5,
        maxrestart=0,
        exclude="3,4,20",
        no_reports=True,
        verbose=True,
    )
    for i_echo in range(len(TES)):
        data = nb.load(out_dir / f"echo-{i_echo + 1}_desc-denoised_bold.nii.gz").get_fdata()
        assert data.shape[-1] == 30
        assert np.all(data[..., [3, 4, 20]].std(axis=(0, 1, 2)) > 0)


def test_tedana_workflow_gscontrol_censoring():
    """Censored values do not affect GSR, MIR, or anything after them at retained volumes."""
    test_dir = make_test_output_dir("tedana-gscontrol-censoring")
    censored = [3, 4, 20]
    sample_mask = np.ones(30, dtype=bool)
    sample_mask[censored] = False
    files, mask_file = _write_synthetic_data(test_dir)
    out_dirs = {}
    for label in ("original", "spiked"):
        if label == "spiked":
            for echo_file in files:
                img = nb.load(echo_file)
                data = img.get_fdata(dtype=np.float32)
                data[..., censored] = data[..., censored][::-1] * 20 + 1e5
                nb.Nifti1Image(data, img.affine, img.header).to_filename(echo_file)

        out_dir = test_dir / label
        tedana_workflow(
            files,
            TES,
            out_dir=str(out_dir),
            mask=mask_file,
            tedpca=5,
            maxrestart=0,
            exclude="3,4,20",
            gscontrol=["gsr", "mir"],
            verbose=True,
        )
        out_dirs[label] = out_dir
        reclassify_dir = test_dir / f"{label}_reclassify"
        ica_reclassify_workflow(
            str(out_dir / "desc-tedana_registry.json"),
            accept=[0, 1],
            reject=[2],
            out_dir=str(reclassify_dir),
            gscontrol=["gsr", "mir"],
        )
        out_dirs[f"{label}_reclassify"] = reclassify_dir

    # The spikes change the global signal at the censored volumes, but not elsewhere
    metrics_table = pd.read_table(out_dirs["original"] / "model-tedana_metrics.tsv")
    assert "accepted" in set(metrics_table["classification"])
    for column in ("global_signal", "mir_global_signal"):
        original, spiked = (
            pd.read_table(out_dirs[label] / "desc-confounds_timeseries.tsv")[column].to_numpy()
            for label in ("original", "spiked")
        )
        assert np.isfinite(original).all()
        np.testing.assert_allclose(spiked[sample_mask], original[sample_mask], rtol=1e-4)
        assert not np.allclose(spiked[~sample_mask], original[~sample_mask])

    for suffix in ("", "_reclassify"):
        for name in (
            "desc-optcom+noGlobalSignal_bold.nii.gz",
            "desc-denoised_bold.nii.gz",
            "desc-T1likeEffect_min.nii.gz",
            "desc-optcom+MIRDenoised_bold.nii.gz",
        ):
            original, spiked = (
                nb.load(out_dirs[f"{label}{suffix}"] / name).get_fdata()
                for label in ("original", "spiked")
            )
            if original.ndim == 4:
                assert original.shape[-1] == 30
                original = original[..., sample_mask]
                spiked = spiked[..., sample_mask]

            np.testing.assert_allclose(
                spiked,
                original,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{name}{suffix}",
            )

    for name in (
        "desc-globalSignal_map.svg",
        "desc-T1likeEffect_min.svg",
        "desc-optcom+globalSignal_bold.svg",
    ):
        assert (out_dirs["original"] / "figures" / name).exists()

    for name in (
        "desc-optcom+globalSignal_bold.svg",
        "desc-optcom+MIRDenoised_bold.svg",
        "desc-optcom+accepted+MIRDenoised_bold.svg",
    ):
        assert "volumes censored" in (out_dirs["original"] / "figures" / name).read_text()

    report = (out_dirs["original"] / "boilerplate.txt").read_text()
    assert "The global signal regression was fit to the retained volumes" in report
    assert "The minimum image regression was fit to the retained volumes" in report
