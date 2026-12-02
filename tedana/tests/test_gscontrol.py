"""Tests for tedana.model.fit."""

import os
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

import tedana.gscontrol as gsc
from tedana.io import OutputGenerator
from tedana.tests.utils import get_test_data_path

data_dir = get_test_data_path()
ref_img = os.path.join(data_dir, "mask.nii.gz")


def test_break_gscontrol_raw():
    """Ensure that gscontrol_raw fails when input data do not have the right shapes."""
    n_samples, n_echos, n_vols = 10000, 4, 100
    data_cat = np.empty((n_samples, n_echos, n_vols))
    optcom = np.empty((n_samples, n_vols))
    io_generator = OutputGenerator(ref_img)

    data_cat = np.empty((n_samples + 1, n_echos, n_vols))
    with pytest.raises(ValueError) as e_info:
        gsc.gscontrol_raw(
            data_cat=data_cat,
            data_optcom=optcom,
            n_echos=n_echos,
            io_generator=io_generator,
            dtrank=4,
        )
    assert str(e_info.value) == (
        f"First dimensions of data_cat ({data_cat.shape[0]}) and data_optcom ({optcom.shape[0]}) "
        "do not match"
    )

    data_cat = np.empty((n_samples, n_echos + 1, n_vols))
    with pytest.raises(ValueError) as e_info:
        gsc.gscontrol_raw(
            data_cat=data_cat,
            data_optcom=optcom,
            n_echos=n_echos,
            io_generator=io_generator,
            dtrank=4,
        )
    assert str(e_info.value) == (
        f"Second dimension of data_cat ({data_cat.shape[1]}) does not match n_echos ({n_echos})"
    )

    data_cat = np.empty((n_samples, n_echos, n_vols))
    optcom = np.empty((n_samples, n_vols + 1))
    with pytest.raises(ValueError) as e_info:
        gsc.gscontrol_raw(
            data_cat=data_cat,
            data_optcom=optcom,
            n_echos=n_echos,
            io_generator=io_generator,
            dtrank=4,
        )
    assert str(e_info.value) == (
        f"Third dimension of data_cat ({data_cat.shape[2]}) does not match "
        f"second dimension of data_optcom ({optcom.shape[1]})"
    )


def test_gscontrol_raw_detrends_each_voxel(tmp_path):
    """Ensure that the spatial global signal is not affected by voxel-specific trends."""
    n_vols = 100
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    mask[1:4, 1:4, 1:4] = 1
    mask_img = nib.Nifti1Image(mask, np.eye(4))
    n_samples = int(mask.sum())
    io_generator = OutputGenerator(mask_img, out_dir=str(tmp_path))
    io_generator.register_mask(mask_img)

    # Each voxel has the same dip, scaled by a voxel-specific amplitude
    rng = np.random.default_rng(0)
    amplitude = rng.uniform(1, 5, n_samples)
    dip = np.zeros(n_vols)
    dip[45] = -1
    flat = 1000 + amplitude[:, np.newaxis] * dip

    # Add a different linear trend to each voxel
    slopes = rng.uniform(-10, 10, n_samples)
    trended = flat + slopes[:, np.newaxis] * np.linspace(-1, 1, n_vols)

    gs_maps = []
    for data in (flat, trended):
        with patch.object(io_generator, "save_file") as save_file:
            gsc.gscontrol_raw(
                data_cat=data[:, np.newaxis, :],
                data_optcom=data,
                n_echos=1,
                io_generator=io_generator,
            )

        saved = {call.args[1]: call.args[0] for call in save_file.call_args_list}
        gs_maps.append(saved["gs img"])

    assert np.allclose(gs_maps[0], gs_maps[1])
