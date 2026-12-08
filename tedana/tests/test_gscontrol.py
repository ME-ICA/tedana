"""Tests for tedana.model.fit."""

import os
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import tedana.gscontrol as gsc
from tedana.io import OutputGenerator
from tedana.tests.utils import get_test_data_path, make_test_output_dir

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
            tr=2.0,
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
            tr=2.0,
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
            tr=2.0,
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
                tr=2.0,
            )

        saved = {call.args[1]: call.args[0] for call in save_file.call_args_list}
        gs_maps.append(saved["gs img"])

    assert np.allclose(gs_maps[0], gs_maps[1])


def _run_gscontrol_raw(out_dir, n_vols, **kwargs):
    """Run gscontrol_raw on random data and return the number of polynomials it used."""
    mask_img = nib.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), np.eye(4))
    io_generator = OutputGenerator(mask_img, out_dir=str(out_dir))
    io_generator.register_mask(mask_img)
    data = 1000 + np.random.default_rng(0).standard_normal((27, n_vols))

    with patch.object(
        gsc.utils,
        "create_legendre_polynomial_basis_set",
        wraps=gsc.utils.create_legendre_polynomial_basis_set,
    ) as create_basis:
        gsc.gscontrol_raw(
            data_cat=data[:, np.newaxis, :],
            data_optcom=data,
            n_echos=1,
            io_generator=io_generator,
            **kwargs,
        )

    return create_basis.call_args.kwargs["dtrank"]


@pytest.mark.parametrize(
    ("n_vols", "tr", "expected"),
    [
        (70, 2.0, 2),  # 140 s
        (75, 2.0, 3),  # 150 s
        (150, 2.0, 4),  # 300 s
        (224, 2.0, 4),  # 448 s
        (225, 2.0, 5),  # 450 s
        (450, 1.0, 5),  # same duration, different TR
        (750, np.float32(1.4), 9),  # 1050 s, but the float32 product is just below
    ],
)
def test_gscontrol_raw_dtrank_from_duration(tmp_path, n_vols, tr, expected):
    """Ensure that the number of polynomials depends on the scan duration."""
    assert _run_gscontrol_raw(tmp_path, n_vols, tr=tr) == expected


def test_gscontrol_raw_dtrank_override(tmp_path):
    """Ensure that a user-provided dtrank is used as is."""
    assert _run_gscontrol_raw(tmp_path, 225, tr=2.0, dtrank=3) == 3


def test_gscontrol_raw_tr_not_in_seconds(tmp_path):
    """Ensure that a TR in milliseconds raises an error."""
    with pytest.raises(ValueError, match="Check that the TR"):
        _run_gscontrol_raw(tmp_path, 100, tr=2000.0)


N_VOLS = 100
CENSORED = [5, *range(40, 55), 99]


def _make_io_generator(out_dir, n_samples, verbose=False):
    """Make an output generator for data with a certain number of voxels."""
    mask_img = nib.Nifti1Image(np.ones((n_samples, 1, 1), dtype=np.uint8), np.eye(4))
    io_generator = OutputGenerator(mask_img, out_dir=str(out_dir), verbose=verbose)
    io_generator.register_mask(mask_img)
    return io_generator


def _run(func, io_generator, **kwargs):
    """Run a function and return the outputs that it saves, with volumes last."""
    with (
        patch.object(io_generator, "save_file") as save_file,
        patch.object(io_generator, "add_df_to_file") as add_df_to_file,
    ):
        returned = func(io_generator=io_generator, **kwargs)

    outputs = {}
    for call in [*save_file.call_args_list, *add_df_to_file.call_args_list]:
        data, name = call.args
        outputs[name] = data.to_numpy().T if isinstance(data, pd.DataFrame) else data

    for i_output, data in enumerate(returned or []):
        outputs[f"returned {i_output}"] = data

    return outputs


def _make_gsr_data(n_echos=3):
    """Make data with a global signal and noise."""
    rng = np.random.default_rng(0)
    n_samples = 60
    weights = rng.uniform(0.5, 2, (n_samples, 1, 1))
    data_cat = 1000 + 10 * weights * rng.standard_normal((1, 1, N_VOLS))
    data_cat = data_cat + rng.standard_normal((n_samples, n_echos, N_VOLS))
    return data_cat, data_cat.mean(axis=1)


def _run_gsr(out_dir, data_cat, data_optcom, **kwargs):
    """Run global signal regression and return its outputs."""
    return _run(
        gsc.gscontrol_raw,
        _make_io_generator(out_dir, data_optcom.shape[0]),
        data_cat=data_cat,
        data_optcom=data_optcom,
        n_echos=data_cat.shape[1],
        tr=2.0,
        **kwargs,
    )


def _make_mir_data():
    """Make data with BOLD-like, low-variance, and rejected components, and noise."""
    rng = np.random.default_rng(0)
    n_samples, n_comps = 60, 6
    mixing = rng.standard_normal((N_VOLS, n_comps))
    weights = rng.standard_normal((n_samples, n_comps)) + 0.5
    data_optcom = 1000 + 10 * weights @ mixing.T
    data_optcom = data_optcom + rng.standard_normal(data_optcom.shape)
    component_table = pd.DataFrame(
        {
            "Component": [f"ICA_{i}" for i in range(n_comps)],
            "classification": ["accepted"] * 4 + ["rejected"] * 2,
            "classification_tags": ["Likely BOLD"] * 3 + ["Low variance"] + ["Unlikely BOLD"] * 2,
        }
    )
    return data_optcom, mixing, component_table


def _run_mir(out_dir, data_optcom, mixing, component_table, **kwargs):
    """Run minimum image regression and return its outputs."""
    return _run(
        gsc.minimum_image_regression,
        _make_io_generator(out_dir, data_optcom.shape[0], verbose=True),
        data_optcom=data_optcom,
        mixing=mixing,
        mask=np.ones(data_optcom.shape[0], dtype=bool),
        component_table=component_table,
        classification_tags=["Likely BOLD", "Low variance", "Unlikely BOLD"],
        **kwargs,
    )


def _compare_retained(censored, expected, sample_mask):
    """Compare outputs at the retained volumes, along with the spatial maps."""
    assert set(censored) == set(expected)
    n_time_series = 0
    for name, data in censored.items():
        reference = expected[name]
        if data.shape[-1] == sample_mask.size:
            n_time_series += 1
            data = data[..., sample_mask]
            if reference.shape[-1] == sample_mask.size:
                reference = reference[..., sample_mask]

        np.testing.assert_allclose(data, reference, rtol=1e-8, atol=1e-8, err_msg=name)

    assert n_time_series >= 3


@pytest.fixture
def sample_mask():
    """Make a mask with censored volumes at the end, in a block, and alone."""
    sample_mask = np.ones(N_VOLS, dtype=bool)
    sample_mask[CENSORED] = False
    return sample_mask


def test_gscontrol_raw_censoring_matches_retained_data(sample_mask):
    """Censored GSR matches GSR of the retained volumes, if there is no drift model."""
    test_dir = make_test_output_dir("gsr-censoring-matches-retained-data")
    data_cat, data_optcom = _make_gsr_data()
    censored = _run_gsr(test_dir, data_cat, data_optcom, dtrank=1, sample_mask=sample_mask)
    retained = _run_gsr(
        test_dir,
        data_cat[..., sample_mask],
        data_optcom[:, sample_mask],
        dtrank=1,
    )
    _compare_retained(censored, retained, sample_mask)


def test_gscontrol_raw_censoring_ignores_censored_values(sample_mask):
    """Censored values only affect the GSR outputs at the censored volumes."""
    test_dir = make_test_output_dir("gsr-censoring-ignores-censored-values")
    data_cat, data_optcom = _make_gsr_data()
    original = _run_gsr(test_dir, data_cat, data_optcom, sample_mask=sample_mask)

    spikes = np.random.default_rng(1).uniform(-5000, 5000, (*data_cat.shape[:2], len(CENSORED)))
    data_cat[..., ~sample_mask] += spikes
    data_optcom[:, ~sample_mask] += spikes.mean(axis=1)
    spiked = _run_gsr(test_dir, data_cat, data_optcom, sample_mask=sample_mask)
    _compare_retained(spiked, original, sample_mask)
    for name in ("confounds tsv", "removed gs combined img", "returned 0"):
        assert not np.allclose(
            spiked[name][..., ~sample_mask],
            original[name][..., ~sample_mask],
        )


def test_gscontrol_raw_censoring_detrends_on_full_grid(sample_mask):
    """Slow drifts over the full scan do not affect the global signal map."""
    test_dir = make_test_output_dir("gsr-censoring-detrends-on-full-grid")
    data_cat, data_optcom = _make_gsr_data(n_echos=1)
    flat = _run_gsr(test_dir, data_cat, data_optcom, dtrank=3, sample_mask=sample_mask)

    # A quadratic drift across the gaps is not quadratic in the retained volumes' order
    time = np.linspace(-1, 1, N_VOLS)
    slopes = np.random.default_rng(1).uniform(-50, 50, (2, data_optcom.shape[0], 1))
    drift = slopes[0] * time + slopes[1] * time**2
    drifting = _run_gsr(
        test_dir,
        data_cat + drift[:, np.newaxis, :],
        data_optcom + drift,
        dtrank=3,
        sample_mask=sample_mask,
    )
    np.testing.assert_allclose(drifting["gs img"], flat["gs img"], atol=1e-8)


def test_gscontrol_raw_censoring_removes_signal_at_censored_volumes(sample_mask):
    """The global signal is also removed from the censored volumes."""
    test_dir = make_test_output_dir("gsr-censoring-removes-signal-at-censored-volumes")
    data_cat, data_optcom = _make_gsr_data()
    outputs = _run_gsr(test_dir, data_cat, data_optcom, dtrank=1, sample_mask=sample_mask)
    for before, after in (
        (data_optcom, outputs["removed gs combined img"]),
        (data_cat, outputs["returned 0"]),
    ):
        assert after[..., ~sample_mask].std() < 0.5 * before[..., ~sample_mask].std()


def test_gscontrol_raw_censoring_errors(sample_mask):
    """GSR needs enough retained volumes and a mask that matches the data."""
    test_dir = make_test_output_dir("gsr-censoring-errors")
    data_cat, data_optcom = _make_gsr_data()
    with pytest.raises(ValueError, match="The sample mask has shape"):
        _run_gsr(test_dir, data_cat, data_optcom, sample_mask=sample_mask[:-1])

    few_retained = np.zeros(N_VOLS, dtype=bool)
    few_retained[:4] = True
    with pytest.raises(ValueError, match="requires more than 4 retained volumes"):
        _run_gsr(test_dir, data_cat, data_optcom, dtrank=3, sample_mask=few_retained)


def test_minimum_image_regression_censoring_matches_retained_data(sample_mask):
    """Censored MIR matches MIR of the retained volumes."""
    test_dir = make_test_output_dir("mir-censoring-matches-retained-data")
    data_optcom, mixing, component_table = _make_mir_data()
    censored = _run_mir(test_dir, data_optcom, mixing, component_table, sample_mask=sample_mask)
    retained = _run_mir(
        test_dir,
        data_optcom[:, sample_mask],
        mixing[sample_mask],
        component_table,
    )
    _compare_retained(censored, retained, sample_mask)


def test_minimum_image_regression_censoring_ignores_censored_values(sample_mask):
    """Censored values only affect the MIR outputs at the censored volumes."""
    test_dir = make_test_output_dir("mir-censoring-ignores-censored-values")
    data_optcom, mixing, component_table = _make_mir_data()
    original = _run_mir(test_dir, data_optcom, mixing, component_table, sample_mask=sample_mask)

    rng = np.random.default_rng(1)
    data_optcom[:, ~sample_mask] += rng.uniform(-5000, 5000, (data_optcom.shape[0], len(CENSORED)))
    mixing[~sample_mask] += rng.uniform(-50, 50, (len(CENSORED), mixing.shape[1]))
    spiked = _run_mir(test_dir, data_optcom, mixing, component_table, sample_mask=sample_mask)
    _compare_retained(spiked, original, sample_mask)
    for name in ("confounds tsv", "mir denoised img", "ICA MIR mixing tsv"):
        assert not np.allclose(
            spiked[name][..., ~sample_mask],
            original[name][..., ~sample_mask],
        )


@pytest.mark.parametrize("method", ["gsr", "mir"])
def test_gscontrol_all_retained(method):
    """A mask that retains every volume gives the same results as no mask."""
    test_dir = make_test_output_dir(f"gscontrol-all-retained-{method}")
    data = _make_gsr_data() if method == "gsr" else _make_mir_data()
    run = _run_gsr if method == "gsr" else _run_mir
    masked = run(test_dir, *data, sample_mask=np.ones(N_VOLS, dtype=bool))
    unmasked = run(test_dir, *data)
    assert set(masked) == set(unmasked)
    for name, values in unmasked.items():
        np.testing.assert_allclose(masked[name], values, err_msg=name)
