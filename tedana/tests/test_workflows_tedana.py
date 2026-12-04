"""Tests for tedana.workflows.tedana that do not need downloaded data."""

import warnings

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from tedana.decomposition import ica
from tedana.selection.component_selector import ComponentSelector
from tedana.utils import create_legendre_polynomial_basis_set
from tedana.workflows import tedana_workflow


def _write_data(tmp_path, drift=0):
    """Write simulated multi-echo data and a mask, with an optional spatially varying drift."""
    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    n_vols = 30
    tes = [15.0, 30.0, 45.0]
    trend = drift * np.linspace(0, 2, shape[0])[:, None, None, None] * np.linspace(-1, 1, n_vols)
    s0 = 1000 * (1 + 0.02 * rng.normal(size=(*shape, n_vols)) + trend)
    r2s = (1 / 40) * (1 + 0.02 * rng.normal(size=(*shape, n_vols)))
    files = []
    for i_echo, te in enumerate(tes):
        data = s0 * np.exp(-te * r2s) + rng.normal(size=(*shape, n_vols))
        img = nb.Nifti1Image(data.astype(np.float32), np.eye(4))
        img.header.set_zooms((3, 3, 3, 2))
        files.append(str(tmp_path / f"echo-{i_echo + 1}.nii.gz"))
        img.to_filename(files[-1])

    mask_file = str(tmp_path / "mask.nii.gz")
    nb.Nifti1Image(np.ones(shape, dtype=np.uint8), img.affine).to_filename(mask_file)
    return files, tes, mask_file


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

    files, tes, mask_file = _write_data(tmp_path)
    tedana_workflow(
        files,
        tes,
        out_dir=str(tmp_path / "out"),
        mask=mask_file,
        tedpca=5,
        fixed_seed=42,
        maxrestart=maxrestart,
        no_reports=True,
    )

    assert seeds == list(range(42, 42 + maxrestart + 1))


def test_tedana_workflow_saves_detrending_regressors(tmp_path):
    """The regressors are saved only if used, and the components are orthogonal to them."""
    files, tes, mask_file = _write_data(tmp_path, drift=0.05)
    kwargs = {"mask": mask_file, "tedpca": 5, "maxrestart": 0, "no_reports": True}
    columns = ["legendre_01", "legendre_02"]
    basis = create_legendre_polynomial_basis_set(30, dtrank=3)[:, 1:]

    def run(name, **extra):
        out_dir = tmp_path / name
        tedana_workflow(files, tes, out_dir=str(out_dir), **kwargs, **extra)
        confounds = pd.read_table(out_dir / "desc-confounds_timeseries.tsv")
        mixing = pd.read_table(out_dir / "desc-ICA_mixing.tsv").to_numpy()
        denoised = nb.load(out_dir / "desc-denoised_bold.nii.gz").get_fdata().reshape(-1, 30)
        return confounds, np.abs(np.corrcoef(mixing.T, basis.T)[:-2, -2:]).max(), denoised

    confounds, max_corr, denoised = run("detrend", detrend=2)
    assert [c for c in confounds.columns if c.startswith("legendre")] == columns
    assert "rmse_median" in confounds.columns
    np.testing.assert_allclose(confounds[columns], basis)
    assert max_corr < 1e-4
    # The drift is still in the denoised data
    assert np.corrcoef(denoised.mean(axis=0), basis[:, 0])[0, 1] > 0.9

    confounds, max_corr, _ = run("no_detrend")
    assert not any(c.startswith("legendre") for c in confounds.columns)
    assert max_corr > 0.5

    # Detrending is ignored if a mixing matrix is provided
    mixing_file = str(tmp_path / "no_detrend" / "desc-ICA_mixing.tsv")
    confounds, _, _ = run("mix", detrend=2, mixing_file=mixing_file)
    assert not any(c.startswith("legendre") for c in confounds.columns)
