"""Tests for tedana.workflows.tedana that do not need downloaded data."""

import warnings

import nibabel as nb
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from tedana.decomposition import ica
from tedana.selection.component_selector import ComponentSelector
from tedana.workflows import tedana_workflow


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
            self.whitening_ = None
            self.kwargs = kwargs

        def fit(self, data):
            seeds.append(self.random_state)
            rng = np.random.default_rng(self.random_state)
            self.mixing_ = rng.normal(size=(data.shape[1], self.n_components))
            if self.random_state in failing_seeds:
                warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)

    def nonconverging_damped_fastica(data, whitening, seed, maxit):
        assert whitening is None
        return np.random.default_rng(seed).normal(size=(data.shape[1], 5)), maxit, False

    monkeypatch.setattr(ica, "FastICA", FakeFastICA)
    monkeypatch.setattr(ica, "damped_fastica", nonconverging_damped_fastica)
    monkeypatch.setattr(ComponentSelector, "n_likely_bold_comps_", 0)

    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    n_vols = 30
    tes = [15.0, 30.0, 45.0]
    s0 = 1000 * (1 + 0.02 * rng.normal(size=(*shape, n_vols)))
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
