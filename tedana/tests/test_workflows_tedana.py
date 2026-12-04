"""Tests for tedana.workflows.tedana that do not need downloaded data."""

import json
import warnings

import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from tedana.decomposition import ica
from tedana.metrics.spatial import calculate_edge_t, make_rim_mask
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
            self.kwargs = kwargs

        def fit(self, data):
            seeds.append(self.random_state)
            rng = np.random.default_rng(self.random_state)
            self.mixing_ = rng.normal(size=(data.shape[1], self.n_components))
            if self.random_state in failing_seeds:
                warnings.warn("FastICA did not converge.", ConvergenceWarning, stacklevel=2)

    monkeypatch.setattr(ica, "FastICA", FakeFastICA)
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


def test_tedana_workflow_edge_t_tree(tmp_path):
    """A decision tree can request edge_t, which uses voxels with one or two good echoes."""
    rng = np.random.default_rng(0)
    shape = (12, 12, 12)
    n_vols = 60
    tes = [15.0, 30.0, 45.0]
    brain = np.zeros(shape, dtype=bool)
    brain[1:-1, 1:-1, 1:-1] = True
    rim = make_rim_mask(mask=brain)
    mixing = rng.standard_normal((n_vols, 3))
    s0 = 1000 * (
        1 + 0.05 * rim[..., None] * mixing[:, 0] + 0.02 * (brain & ~rim)[..., None] * mixing[:, 1]
    )
    files = []
    for i_echo, te in enumerate(tes):
        data = s0 * np.exp(-te / 40) + 10 * rng.standard_normal((*shape, n_vols))
        data[~brain] = 0
        if i_echo > 0:
            # One side of the brain only has one good echo
            data[1:3] *= 0.01

        img = nb.Nifti1Image(data.astype(np.float32), np.eye(4))
        img.header.set_zooms((3, 3, 3, 2))
        files.append(str(tmp_path / f"echo-{i_echo + 1}.nii.gz"))
        img.to_filename(files[-1])

    mask_file = str(tmp_path / "mask.nii.gz")
    nb.Nifti1Image(brain.astype(np.uint8), img.affine).to_filename(mask_file)
    mixing_file = str(tmp_path / "mixing.tsv")
    pd.DataFrame(mixing, columns=["ICA_0", "ICA_1", "ICA_2"]).to_csv(
        mixing_file,
        sep="\t",
        index=False,
    )

    tree = {
        "tree_id": "edge_test",
        "info": "Reject components with high edge_t",
        "report": "This tree is only used for testing.",
        "necessary_metrics": ["edge_t"],
        "intermediate_classifications": [],
        "classification_tags": ["Likely BOLD", "Unlikely BOLD"],
        "nodes": [
            {
                "functionname": "manual_classify",
                "parameters": {"new_classification": "accepted", "decide_comps": "all"},
                "kwargs": {"tag": "Likely BOLD", "dont_warn_reclassify": True},
            },
            {
                "functionname": "dec_left_op_right",
                "parameters": {
                    "if_true": "rejected",
                    "if_false": "nochange",
                    "decide_comps": "all",
                    "op": ">",
                    "left": "edge_t",
                    "right": 1.5,
                },
                "kwargs": {"tag_if_true": "Unlikely BOLD"},
            },
        ],
    }
    tree_file = tmp_path / "tree.json"
    tree_file.write_text(json.dumps(tree))

    out_dir = tmp_path / "out"
    tedana_workflow(
        files,
        tes,
        out_dir=str(out_dir),
        mask=mask_file,
        mixing_file=mixing_file,
        tree=str(tree_file),
        no_reports=True,
    )

    table = pd.read_table(out_dir / "desc-tedana_metrics.tsv")
    assert table["classification"].tolist() == ["rejected", "accepted", "accepted"]

    # The metric was calculated over adaptive mask >= 1, not >= 3
    adaptive_mask_img = nb.load(out_dir / "desc-adaptiveGoodSignal_mask.nii.gz")
    adaptive_mask = adaptive_mask_img.get_fdata()
    mask = adaptive_mask >= 1
    assert np.sum(adaptive_mask == 1) > 0
    expected = calculate_edge_t(
        data_optcom=nb.load(out_dir / "desc-optcom_bold.nii.gz").get_fdata()[mask],
        mixing=mixing,
        mask_img=nb.Nifti1Image(mask.astype(np.uint8), adaptive_mask_img.affine),
    )
    assert np.allclose(table["edge_t"], expected, rtol=1e-3)
    metadata = json.loads((out_dir / "desc-tedana_metrics.json").read_text())
    assert "edge_t" in metadata
