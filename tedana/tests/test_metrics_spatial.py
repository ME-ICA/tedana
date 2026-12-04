"""Tests for tedana.metrics.spatial."""

import nibabel as nb
import numpy as np
import pytest

from tedana.metrics import spatial


def _box_mask(shape=(14, 14, 14), pad=1):
    """Return a boolean array with a box of True voxels, ``pad`` voxels from each side."""
    mask = np.zeros(shape, bool)
    mask[pad:-pad, pad:-pad, pad:-pad] = True
    return mask


def test_make_rim_mask():
    """The rim is the outer face-connected layer(s) of the mask, including the FOV edge."""
    mask = _box_mask((7, 7, 7))  # 5 x 5 x 5 box
    rim = spatial.make_rim_mask(mask=mask)
    assert rim.sum() == 5**3 - 3**3
    assert not rim[3, 3, 3]
    assert rim[1, 3, 3]

    rim2 = spatial.make_rim_mask(mask=mask, n_layers=2)
    assert rim2.sum() == 5**3 - 1

    # Voxels on the edge of the field of view border the outside
    full = np.ones((5, 5, 5), bool)
    rim_full = spatial.make_rim_mask(mask=full)
    assert rim_full.sum() == 5**3 - 3**3


@pytest.fixture(scope="module")
def synthetic_data():
    """Simulate data with rim, interior, and global components plus noise."""
    rng = np.random.default_rng(42)
    brain = _box_mask()
    rim = spatial.make_rim_mask(mask=brain)[brain]
    n_vox, n_vols = brain.sum(), 200
    maps = np.zeros((n_vox, 3))
    maps[rim, 0] = 1  # rim component
    maps[~rim, 1] = 1  # interior component
    maps[:, 2] = 1  # global component
    sources = rng.standard_normal((n_vols, 3))
    data = maps @ sources.T + rng.standard_normal((n_vox, n_vols))
    # Add a time course that is not in the data, to serve as a null component
    mixing = np.column_stack([sources, rng.standard_normal(n_vols)])
    img = nb.Nifti1Image(brain.astype(np.uint8), np.eye(4))
    return data, mixing, img


def test_calculate_edge_t(synthetic_data):
    """Rim maps score high, interior maps low, and unstructured maps near 1."""
    data, mixing, img = synthetic_data
    edge_t = spatial.calculate_edge_t(
        data_optcom=data,
        mixing=mixing,
        mask_img=img,
    )
    assert edge_t.shape == (4,)
    assert edge_t[0] > 1.5
    assert edge_t[1] < 0.5
    assert 0.8 < edge_t[2] < 1.2
    assert 0.7 < edge_t[3] < 1.3


def test_calculate_edge_t_rim_from_mask(synthetic_data):
    """The rim is the outer layer of the mask that defines the samples."""
    data, mixing, img = synthetic_data
    brain = np.asanyarray(img.dataobj) > 0
    # Remove the outer layer, so that the next layer becomes the rim
    smaller = brain & ~spatial.make_rim_mask(mask=brain)
    keep = smaller[brain]
    rim = spatial.make_rim_mask(mask=smaller)[smaller]
    # Add a component in the new rim
    source = np.random.default_rng(0).standard_normal(data.shape[1])
    data_small = data[keep] + np.outer(rim, source)
    edge_t = spatial.calculate_edge_t(
        data_optcom=data_small,
        mixing=np.column_stack([mixing, source]),
        mask_img=nb.Nifti1Image(smaller.astype(np.uint8), np.eye(4)),
    )
    assert edge_t[4] > 1.5


def test_calculate_edge_t_errors(synthetic_data):
    """A mismatched mask raises an error, and a mask without an interior returns NaNs."""
    data, mixing, img = synthetic_data
    with pytest.raises(ValueError, match="does not match the number of samples"):
        spatial.calculate_edge_t(data_optcom=data[:-1], mixing=mixing, mask_img=img)

    # Every voxel of a one-voxel-thick shell is in the rim
    brain = np.asanyarray(img.dataobj) > 0
    shell = spatial.make_rim_mask(mask=brain)
    edge_t = spatial.calculate_edge_t(
        data_optcom=data[shell[brain]],
        mixing=mixing,
        mask_img=nb.Nifti1Image(shell.astype(np.uint8), np.eye(4)),
    )
    assert np.all(np.isnan(edge_t))
