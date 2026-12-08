"""Tests for tedana.workflows.tedana that do not need downloaded data."""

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
from tedana.utils import create_legendre_polynomial_basis_set
from tedana.workflows import tedana_workflow
from tedana.workflows.ica_reclassify import ica_reclassify_workflow

TES = [15.0, 30.0, 45.0]


def _write_synthetic_data(tmp_path, n_vols=30, drift=0):
    """Write small three-echo data and a mask, and return their paths.

    ``drift`` adds a linear drift to S0 that grows along the first spatial axis.
    """
    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    # S0 and T2* vary across voxels, because nilearn cannot plot nearly constant maps
    s0 = rng.uniform(800, 1200, size=(*shape, 1))
    trend = drift * np.linspace(0, 2, shape[0])[:, None, None, None] * np.linspace(-1, 1, n_vols)
    s0 = s0 * (1 + 0.02 * rng.normal(size=(*shape, n_vols)) + trend)
    r2s = 1 / rng.uniform(30, 50, size=(*shape, 1))
    r2s = r2s * (1 + 0.02 * rng.normal(size=(*shape, n_vols)))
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


def test_tedana_workflow_saves_detrending_regressors(tmp_path, caplog):
    """The regressors are saved only if used, and the components are orthogonal to them."""
    files, mask_file = _write_synthetic_data(tmp_path, drift=0.05)
    kwargs = {"mask": mask_file, "tedpca": 5, "maxrestart": 0, "no_reports": True}
    columns = ["legendre_01", "legendre_02"]
    basis = create_legendre_polynomial_basis_set(30, dtrank=3)[:, 1:]
    beta_warning = "Detrending is a beta feature."

    def run(name, retained=slice(None), **extra):
        out_dir = tmp_path / name
        caplog.clear()
        tedana_workflow(files, TES, out_dir=str(out_dir), **kwargs, **extra)
        confounds = pd.read_table(out_dir / "desc-confounds_timeseries.tsv")
        mixing = pd.read_table(out_dir / "desc-ICA_mixing.tsv").to_numpy()[retained]
        corrs = np.corrcoef(mixing.T, basis[retained].T)[:-2, -2:]
        denoised = nb.load(out_dir / "desc-denoised_bold.nii.gz").get_fdata().reshape(-1, 30)
        return confounds, np.abs(corrs).max(), denoised

    confounds, max_corr, denoised = run("detrend", detrend=2)
    assert caplog.text.count(beta_warning) == 1
    assert [c for c in confounds.columns if c.startswith("legendre")] == columns
    assert "rmse_median" in confounds.columns
    np.testing.assert_allclose(confounds[columns], basis)
    assert max_corr < 1e-4
    # The drift is still in the denoised data
    assert np.corrcoef(denoised.mean(axis=0), basis[:, 0])[0, 1] > 0.9

    # With censoring, the regressors cover every volume, but are fit to the retained ones
    retained = np.setdiff1d(np.arange(30), [3, 4, 20])
    confounds, max_corr, _ = run("censored", retained=retained, detrend=2, exclude="3,4,20")
    np.testing.assert_allclose(confounds[columns], basis)
    assert max_corr < 1e-4

    confounds, max_corr, _ = run("no_detrend")
    assert beta_warning not in caplog.text
    assert not any(c.startswith("legendre") for c in confounds.columns)
    assert max_corr > 0.5

    # Detrending is ignored if a mixing matrix is provided
    mixing_file = str(tmp_path / "no_detrend" / "desc-ICA_mixing.tsv")
    confounds, _, _ = run("mix", detrend=2, mixing_file=mixing_file)
    assert beta_warning not in caplog.text
    assert "Ignoring '--detrend'" in caplog.text
    assert not any(c.startswith("legendre") for c in confounds.columns)


def _censoring_reported(out_dir):
    """Check whether each part of a run's outputs describes the run as censored."""
    return {
        "table": (out_dir / "desc-censoring_timeseries.tsv").exists(),
        "sidecar": (out_dir / "desc-censoring_timeseries.json").exists(),
        "summary card": "Temporal censoring" in (out_dir / "tedana_report.html").read_text(),
        "carpet plot": (
            "volumes censored" in (out_dir / "figures" / "carpet_optcom.svg").read_text()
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
        assert ("were censored" in (out_dir / "report.txt").read_text()) == (exclude is not None)

        # Reclassification follows the run that it starts from
        ica_reclassify_workflow(
            str(out_dir / "desc-tedana_registry.json"),
            accept=[0],
            out_dir=str(reclassify_dir),
            overwrite=overwrite,
        )
        reported = _censoring_reported(reclassify_dir)
        assert set(reported.values()) == {exclude is not None}, reported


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
    mixing_file = str(test_dir / "ica" / "desc-ICA_mixing.tsv")
    tedana_workflow(
        files,
        TES,
        out_dir=str(test_dir / "mix"),
        mixing_file=mixing_file,
        **kwargs,
    )

    estimated = "were estimated by regressing those volumes onto the component maps"
    supplied = "were taken from the user-supplied mixing matrix"
    reports = {label: (test_dir / label / "report.txt").read_text() for label in ("ica", "mix")}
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
        data = nb.load(out_dir / f"echo-{i_echo + 1}_desc-Denoised_bold.nii.gz").get_fdata()
        assert data.shape[-1] == 30
        assert np.all(data[..., [3, 4, 20]].std(axis=(0, 1, 2)) > 0)
