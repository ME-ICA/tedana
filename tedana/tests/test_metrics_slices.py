"""Tests for tedana.metrics.slices."""

import json

import numpy as np
import pandas as pd
import pytest
from nilearn.masking import unmask

from tedana.metrics import collect, slices
from tedana.tests.test_metrics import testdata1  # noqa: F401

# Interleaved multiband-3 acquisition: 24 slices in 8 groups, groups {s, s + 8, s + 16}
N_X, N_Y, N_SLICES, MB = 12, 12, 24, 3
BAND_TIMES = np.array([0, 4, 1, 5, 2, 6, 3, 7]) * 0.1
SLICE_TIMES = np.tile(BAND_TIMES, MB)


def _mask():
    return np.ones((N_X, N_Y, N_SLICES), dtype=bool)


def _maps_from_profiles(profiles, rng):
    """Random maps whose per-slice energy is scaled by exp(profile)."""
    n_comps = profiles.shape[1]
    maps = rng.standard_normal((N_X, N_Y, N_SLICES, n_comps))
    maps *= np.exp(profiles / 2)[None, None, :, :]
    return maps.reshape(-1, n_comps)


def test_group_slice_times():
    """Slices acquired at the same time (within tolerance) share a group, in acquisition order."""
    groups = slices.group_slice_times(SLICE_TIMES + np.r_[np.zeros(8), np.full(16, 2e-4)])
    assert np.unique(groups).size == 8
    assert np.array_equal(groups[:8], [0, 4, 1, 5, 2, 6, 3, 7])
    assert np.array_equal(groups[:8], groups[8:16])
    assert np.array_equal(groups[:8], groups[16:])


def test_load_slice_info(tmp_path):
    """Slice information can come from values, a sidecar, or a multiband factor."""
    shape = (N_X, N_Y, N_SLICES)
    info = slices.load_slice_info(slice_timing=list(SLICE_TIMES), n_slices_by_axis=shape, tr=1.0)
    assert info["axis"] == 2
    assert np.unique(info["groups"]).size == 8
    assert info["shifts"] is None

    # Reference time gives slice-timing correction shifts in volumes
    info = slices.load_slice_info(
        slice_timing=SLICE_TIMES,
        n_slices_by_axis=shape,
        tr=2.0,
        slice_time_reference=0.35,
    )
    assert np.allclose(info["shifts"], (SLICE_TIMES - 0.35) / 2.0)

    # Sidecar, with reversed slice order and a one-element list (as from the CLI)
    sidecar = tmp_path / "bold.json"
    metadata = {"SliceTiming": list(SLICE_TIMES), "SliceEncodingDirection": "k-"}
    sidecar.write_text(json.dumps(metadata))
    info = slices.load_slice_info(slice_timing=[str(sidecar)], n_slices_by_axis=shape, tr=1.0)
    forward = slices.group_slice_times(SLICE_TIMES[::-1])
    assert np.array_equal(info["groups"], forward)

    # Multiband factor only
    sidecar.write_text(json.dumps({"MultibandAccelerationFactor": MB}))
    info = slices.load_slice_info(slice_timing=str(sidecar), n_slices_by_axis=shape, tr=1.0)
    assert np.array_equal(info["groups"], np.arange(N_SLICES) % 8)

    # Slice timing along another axis
    metadata["SliceEncodingDirection"] = "j"
    sidecar.write_text(json.dumps(metadata))
    info = slices.load_slice_info(
        slice_timing=str(sidecar),
        n_slices_by_axis=(N_X, N_SLICES, N_X),
        tr=1.0,
    )
    assert info["axis"] == 1


def test_load_slice_info_errors(tmp_path):
    """Inconsistent slice information raises errors."""
    shape = (N_X, N_Y, N_SLICES)
    with pytest.raises(ValueError, match="does not match the number of slices"):
        slices.load_slice_info(slice_timing=SLICE_TIMES[:-1], n_slices_by_axis=shape, tr=1.0)

    sidecar = tmp_path / "bold.json"
    sidecar.write_text(json.dumps({"RepetitionTime": 1.0}))
    with pytest.raises(ValueError, match="neither 'SliceTiming' nor"):
        slices.load_slice_info(slice_timing=str(sidecar), n_slices_by_axis=shape, tr=1.0)

    sidecar.write_text(json.dumps({"MultibandAccelerationFactor": 5}))
    with pytest.raises(ValueError, match="not divisible"):
        slices.load_slice_info(slice_timing=str(sidecar), n_slices_by_axis=shape, tr=1.0)

    with pytest.raises(ValueError, match="does not exist"):
        slices.load_slice_info(
            slice_timing=str(tmp_path / "missing.json"),
            n_slices_by_axis=shape,
            tr=1.0,
        )


def test_slice_group_structure_detects_group_pattern():
    """A map with energy that differs between acquisition groups is detected; noise is not."""
    rng = np.random.default_rng(0)
    groups = slices.group_slice_times(SLICE_TIMES)
    group_effect = np.array([0.8, -0.8, 0.0, 0.5, -0.5, 0.3, -0.3, 0.0])
    profiles = np.zeros((N_SLICES, 2))
    profiles[:, 1] = group_effect[groups]
    maps = _maps_from_profiles(profiles, rng)
    info = {"axis": 2, "groups": groups, "shifts": None}
    f_values, p_values, amplitudes = slices.calculate_slice_group_structure(
        maps=maps,
        mask=_mask(),
        slice_info=info,
    )
    assert p_values[0] > 0.001
    assert p_values[1] < 1e-6
    assert f_values[1] > f_values[0]
    # The amplitude is in log-energy units, so it approximates the SD of the group effect
    assert amplitudes[1] == pytest.approx(group_effect.std(), abs=0.15)
    assert amplitudes[0] < 0.15


def test_slice_group_structure_null_calibration():
    """P-values of pure-noise maps are roughly uniform."""
    rng = np.random.default_rng(1)
    maps = _maps_from_profiles(np.zeros((N_SLICES, 400)), rng)
    info = {"axis": 2, "groups": slices.group_slice_times(SLICE_TIMES), "shifts": None}
    _, p_values, _ = slices.calculate_slice_group_structure(
        maps=maps,
        mask=_mask(),
        slice_info=info,
    )
    assert np.mean(p_values < 0.05) < 0.1
    assert np.mean(p_values < 0.5) == pytest.approx(0.5, abs=0.1)


def test_slice_group_structure_stc_term():
    """The slice-timing correction term removes the transfer pattern, but not other patterns."""
    rng = np.random.default_rng(2)
    n_vols = 200
    groups = slices.group_slice_times(SLICE_TIMES)
    shifts = (SLICE_TIMES - SLICE_TIMES.mean()) / 0.8
    # White-noise time courses have strong high-frequency content, so a large transfer effect
    mixing = rng.standard_normal((n_vols, 2))
    transfer = slices._stc_transfer(mixing, shifts)
    other = np.array([0.8, -0.8, 0.0, 0.5, -0.5, 0.3, -0.3, 0.0])[groups]
    profiles = np.column_stack([transfer[:, 0], other])
    maps = _maps_from_profiles(profiles, rng)
    mask = _mask()
    without = slices.calculate_slice_group_structure(
        maps=maps,
        mask=mask,
        slice_info={"axis": 2, "groups": groups, "shifts": None},
    )
    with_stc = slices.calculate_slice_group_structure(
        maps=maps,
        mask=mask,
        slice_info={"axis": 2, "groups": groups, "shifts": shifts},
        mixing=mixing,
    )
    assert without[1][0] < 1e-6
    assert with_stc[1][0] > 0.001
    assert with_stc[1][1] < 1e-6

    with pytest.raises(ValueError, match="mixing is required"):
        slices.calculate_slice_group_structure(
            maps=maps,
            mask=mask,
            slice_info={"axis": 2, "groups": groups, "shifts": shifts},
        )


def test_slice_group_structure_single_band():
    """Single-band data (one slice per group) give NaN metrics."""
    rng = np.random.default_rng(3)
    maps = _maps_from_profiles(np.zeros((N_SLICES, 2)), rng)
    info = {"axis": 2, "groups": np.arange(N_SLICES), "shifts": None}
    f_values, p_values, amplitudes = slices.calculate_slice_group_structure(
        maps=maps,
        mask=_mask(),
        slice_info=info,
    )
    assert np.all(np.isnan(f_values))
    assert np.all(np.isnan(p_values))
    assert np.all(np.isnan(amplitudes))


def test_slice_group_structure_input_errors():
    """Mismatched maps, mask, and groups raise errors."""
    rng = np.random.default_rng(4)
    maps = _maps_from_profiles(np.zeros((N_SLICES, 2)), rng)
    info = {"axis": 2, "groups": slices.group_slice_times(SLICE_TIMES), "shifts": None}
    with pytest.raises(ValueError, match="Number of voxels in maps"):
        slices.calculate_slice_group_structure(maps=maps[1:], mask=_mask(), slice_info=info)

    info["groups"] = info["groups"][1:]
    with pytest.raises(ValueError, match="Number of slice groups"):
        slices.calculate_slice_group_structure(maps=maps, mask=_mask(), slice_info=info)


def test_generate_metrics_slice_group(testdata1):  # noqa: F811
    """generate_metrics computes the slice-group metrics, and requires slice_info."""
    mask_clf = testdata1["adaptive_mask"].copy()
    mask_clf[mask_clf < 3] = 0
    mask_clf = mask_clf.astype(bool)
    mask_img = unmask(mask_clf, testdata1["generator"].mask)
    n_slices = mask_img.shape[2]
    kwargs = {
        "data_cat": testdata1["data_cat"][mask_clf, ...],
        "data_optcom": testdata1["data_optcom"][mask_clf, :],
        "mixing": testdata1["mixing"],
        "adaptive_mask": testdata1["adaptive_mask"][mask_clf],
        "mask_img": mask_img,
        "tes": testdata1["tes"],
        "io_generator": testdata1["generator"],
        "label": "ICA",
        "metrics": ["slice_group_F", "slice_group_p", "slice_group_amp"],
    }
    with pytest.raises(ValueError, match="slice_info must be provided"):
        collect.generate_metrics(**kwargs)

    info = {"axis": 2, "groups": np.arange(n_slices) % max(n_slices // 2, 1), "shifts": None}
    component_table, _ = collect.generate_metrics(**kwargs, slice_info=info)
    assert isinstance(component_table, pd.DataFrame)
    for col in ("slice_group_F", "slice_group_p", "slice_group_amp"):
        assert col in component_table.columns

    metadata = collect.get_metadata(component_table)
    assert "slice_group_amp" in metadata
