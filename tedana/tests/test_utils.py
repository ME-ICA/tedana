"""Tests for tedana.utils."""

import random
from os.path import dirname
from os.path import join as pjoin

import nibabel as nib
import numpy as np
import pytest

from tedana import utils

rs = np.random.RandomState(1234)
datadir = pjoin(dirname(__file__), "data")
fnames = [pjoin(datadir, f"echo{n}.nii.gz") for n in range(1, 4)]
tes = ["14.5", "38.5", "62.5"]


def test_unmask():
    # generate boolean mask + get number of True values
    mask = rs.choice([0, 1], size=(100,)).astype(bool)
    n_data = mask.sum()

    inputs = [
        (rs.rand(n_data, 3), float),  # 2D float
        (rs.rand(n_data, 3, 3), float),  # 3D float
        (rs.randint(10, size=(n_data, 3)), int),  # 2D int
        (rs.randint(10, size=(n_data, 3, 3)), int),  # 3D int
    ]

    for input, dtype in inputs:
        out = utils.unmask(input, mask)
        assert out.shape == (100,) + input.shape[1:]
        assert out.dtype == dtype


def test_dice():
    arr = rs.choice([0, 1], size=(100, 100))
    # identical arrays should have a Dice index of 1
    assert utils.dice(arr, arr) == 1.0
    # inverted arrays should have a Dice index of 0
    assert utils.dice(arr, np.logical_not(arr)) == 0.0
    # float arrays should return same as integer or boolean array
    assert utils.dice(arr * rs.rand(100, 100), arr * rs.rand(100, 100)) == 1.0
    # empty arrays still work
    assert utils.dice(np.array([]), np.array([])) == 0.0
    # different size arrays raise a ValueError
    with pytest.raises(ValueError):
        utils.dice(arr, rs.choice([0, 1], size=(20, 20)))


def test_andb():
    # test with a range of dimensions and ensure output dtype is int
    for ndim in range(1, 5):
        shape = (10,) * ndim
        out = utils.andb([rs.randint(10, size=shape) for f in range(5)])
        assert out.shape == shape
        assert out.dtype == int

    # confirm error raised when dimensions are not the same
    with pytest.raises(ValueError):
        utils.andb([rs.randint(10, size=(10, 10)), rs.randint(10, size=(20, 20))])


def test_make_adaptive_mask(caplog):
    """Test tedana.utils.make_adaptive_mask with different methods."""
    from nilearn.masking import apply_mask

    # load data make masks
    mask_file = pjoin(datadir, "mask.nii.gz")
    data = np.stack([apply_mask(f, mask_file).T for f in fnames], axis=1)
    n_voxels_in_mask = data.shape[0]

    # Add in simulated values
    base_val = np.mean(data[:, 0, :])  # mean value of first echo
    idx = 5457
    # Three good echoes (3)
    data[idx, :, :] = np.array([base_val, base_val - 1, base_val - 2])[:, None]
    # Dropout: good bad good (3)
    # Decay: good good bad (2)
    data[idx + 1, :, :] = np.array([base_val, 1, base_val])[:, None]
    # Dropout: good bad bad (1)
    # Decay: good good bad (2)
    data[idx + 2, :, :] = np.array([base_val, 1, 1])[:, None]
    # Dropout: good good good (3)
    # Decay: good bad bad (1)
    data[idx + 3, :, :] = np.array([base_val, base_val, base_val])[:, None]
    # Dropout: bad bad bad (0)
    # Decay: good good good (3)
    data[idx + 4, :, :] = np.array([1, 0.9, 0.8])[:, None]
    # Base: good good bad (2)
    # Dropout: bad bad bad (0)
    # Decay: good good good (3)
    data[idx + 5, :, :] = np.array([1, 0.9, -1])[:, None]
    # Add a small fluctuation, because constant echoes are always bad
    data[idx : idx + 6, :, ::2] += 0.01

    # Simulating 5 echo data to test the n_independent_echos parameter
    data5 = np.concatenate(
        (
            data,
            0.95 * np.expand_dims(data[:, 2, :], axis=1),
            0.9 * np.expand_dims(data[:, 2, :], axis=1),
        ),
        axis=1,
    )

    # Just dropout method
    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["dropout"],
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 3
    assert adaptive_mask[idx + 1] == 3
    assert adaptive_mask[idx + 2] == 1
    assert adaptive_mask[idx + 3] == 3
    assert adaptive_mask[idx + 4] == 0
    assert adaptive_mask[idx + 5] == 0
    assert mask.sum() == 49386
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 3]))
    assert np.allclose(counts, np.array([12568, 1815, 4402, 43169]))
    assert "voxels in user-defined mask do not have good signal" in caplog.text

    # Just decay method
    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["decay"],
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 3
    assert adaptive_mask[idx + 1] == 2
    assert adaptive_mask[idx + 2] == 2
    assert adaptive_mask[idx + 3] == 1
    assert adaptive_mask[idx + 4] == 3
    assert adaptive_mask[idx + 5] == 2
    assert mask.sum() == 60946  # Only constant or non-positive values make the first echo bad
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 3]))
    assert np.allclose(counts, np.array([1008, 4336, 5970, 50640]))

    # Dropout and decay methods combined
    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["dropout", "decay"],
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 3
    assert adaptive_mask[idx + 1] == 2
    assert adaptive_mask[idx + 2] == 1
    assert adaptive_mask[idx + 3] == 1
    assert adaptive_mask[idx + 4] == 0
    assert adaptive_mask[idx + 5] == 0
    assert mask.sum() == 49386
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 3]))
    assert np.allclose(counts, np.array([12568, 3113, 6233, 40040]))

    # Adding "none" should have no effect
    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["dropout", "decay", "none"],
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 3
    assert adaptive_mask[idx + 1] == 2
    assert adaptive_mask[idx + 2] == 1
    assert adaptive_mask[idx + 3] == 1
    assert adaptive_mask[idx + 4] == 0
    assert adaptive_mask[idx + 5] == 0
    assert mask.sum() == 49386
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 3]))
    assert np.allclose(counts, np.array([12568, 3113, 6233, 40040]))

    # Just "none"
    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["none"],
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 3
    assert adaptive_mask[idx + 1] == 3
    assert adaptive_mask[idx + 2] == 3
    assert adaptive_mask[idx + 3] == 3
    assert adaptive_mask[idx + 4] == 3
    assert adaptive_mask[idx + 5] == 2
    assert mask.sum() == 60946
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 3]))
    assert np.allclose(counts, np.array([1008, 1390, 1189, 58367]))
    assert "No methods provided for adaptive mask generation." in caplog.text

    # testing n_independent_echos
    # This should match "decay" from above, except all voxels with 3 good echoes should now have 5
    # since two echoes were added that should not have caused more decay
    mask, adaptive_mask = utils.make_adaptive_mask(
        data5,
        threshold=1,
        methods=["decay"],
        n_independent_echos=3,
    )

    assert mask.shape == adaptive_mask.shape == (n_voxels_in_mask,)
    assert np.allclose(mask, (adaptive_mask >= 1).astype(bool))
    assert adaptive_mask[idx] == 5
    assert adaptive_mask[idx + 1] == 2
    assert adaptive_mask[idx + 2] == 2
    assert adaptive_mask[idx + 3] == 1
    assert adaptive_mask[idx + 4] == 5
    assert adaptive_mask[idx + 5] == 2
    assert mask.sum() == 60946  # Only constant or non-positive values make the first echo bad
    vals, counts = np.unique(adaptive_mask, return_counts=True)
    assert np.allclose(vals, np.array([0, 1, 2, 5]))
    assert np.allclose(counts, np.array([1008, 4336, 5970, 50640]))
    # 4336 + 5970 = 10306 (i.e. voxels with 1 or 2 good echoes are flagged here)
    assert (
        "10306 voxels (16.9%) have fewer than 3.0 good voxels. "
        "These voxels will be used in all analyses, "
        "but might not include 3 independent echo measurements."
    ) in caplog.text

    mask, adaptive_mask = utils.make_adaptive_mask(
        data5,
        threshold=1,
        methods=["decay"],
        n_independent_echos=4,
    )

    assert (
        "10306 voxels (16.9%) have fewer than 3.0 good voxels. "
        "The degrees of freedom for fits across echoes will remain 4 even if "
        "there might be fewer independent echo measurements."
    ) in caplog.text


# SMOKE TESTS


def test_smoke_make_adaptive_mask():
    """Ensure that make_adaptive_mask returns reasonable objects with random inputs.

    in the correct format.

    Note: make_adaptive_mask has optional paramters - mask and threshold.
    """
    n_samples = 100
    n_echos = 5
    n_times = 20
    data = np.random.random((n_samples, n_echos, n_times))

    assert utils.make_adaptive_mask(data, methods=["dropout", "decay"]) is not None


def test_smoke_unmask():
    """Ensure that unmask returns reasonable objects with random inputs.

    in the correct format.

    Note: unmask could take in 1D or 2D or 3D arrays.
    """
    mask = np.random.randint(2, size=100)
    n_samples_in_mask = mask.sum()
    data_1d = np.random.random(n_samples_in_mask)
    data_2d = np.random.random((n_samples_in_mask, 5))
    data_3d = np.random.random((n_samples_in_mask, 5, 20))

    assert utils.unmask(data_1d, mask) is not None
    assert utils.unmask(data_2d, mask) is not None
    assert utils.unmask(data_3d, mask) is not None


def test_smoke_dice():
    """Ensure that dice returns reasonable objects with random inputs.

    in the correct format.

    Note: two arrays must be in the same length.
    """
    arr1 = np.random.random(100)
    arr2 = np.random.random(100)

    assert utils.dice(arr1, arr2) is not None


def test_smoke_andb():
    """Ensure that andb returns reasonable objects with random inputs.

    in the correct format.
    """
    arr = np.random.random((100, 10)).tolist()  # 2D list of "arrays"

    assert utils.andb(arr) is not None


def test_smoke_get_spectrum():
    """Ensure that get_spectrum returns reasonable objects with random inputs.

    in the correct format.
    """
    data = np.random.random(100)
    tr = random.random()

    spectrum, freqs = utils.get_spectrum(data, tr)
    assert spectrum is not None
    assert freqs is not None


@pytest.mark.parametrize("n_vols", [99, 100])
def test_get_spectrum_frequencies(n_vols):
    """The frequencies match the series length, whether it is even or odd."""
    tr = 2.0
    # A sinusoid at one of the FFT's frequencies: 20 cycles in the run
    freq = 20 / (n_vols * tr)
    data = np.sin(2 * np.pi * freq * np.arange(n_vols) * tr)

    spectrum, freqs = utils.get_spectrum(data, tr)
    np.testing.assert_allclose(freqs, np.fft.rfftfreq(n_vols, tr))
    np.testing.assert_allclose(spectrum, np.abs(np.fft.rfft(data)) ** 2)
    assert freqs[np.argmax(spectrum)] == pytest.approx(freq)

    # The Lomb-Scargle grid used with censoring is the same, without the zero frequency
    np.testing.assert_allclose(utils.lomb_scargle_frequencies(n_vols, tr), freqs[1:])


def test_smoke_threshold_map():
    """Ensure that threshold_map returns reasonable objects with random inputs.

    in the correct format.

    Note: using 3D array as img, some parameters are optional and are all tested.
    """
    img = np.random.random((10, 10, 10))  # 3D array must of of size S
    min_cluster_size = random.randint(1, 100)

    threshold = random.random()

    assert utils.threshold_map(img, min_cluster_size) is not None

    # test threshold_map with different optional parameters
    assert utils.threshold_map(img, min_cluster_size, threshold=threshold) is not None
    assert utils.threshold_map(img, min_cluster_size, binarize=False) is not None
    assert utils.threshold_map(img, min_cluster_size, sided="one") is not None
    assert utils.threshold_map(img, min_cluster_size, sided="bi") is not None


def test_threshold_map_4d_thresholds_per_volume():
    """Ensure threshold_map supports 4D input + per-volume thresholds."""
    img = np.zeros((5, 5, 5, 2), dtype=float)
    img[2, 2, 2, 0] = 0.9
    img[1, 1, 1, 1] = 0.6

    out = utils.threshold_map(img, min_cluster_size=1, threshold=[0.8, 0.7], binarize=True)
    assert out.shape == img.shape
    assert out[2, 2, 2, 0] is True or out[2, 2, 2, 0] is np.True_
    assert out[1, 1, 1, 1] is False or out[1, 1, 1, 1] is np.False_

    # Scalar threshold should be broadcast to all volumes
    out2 = utils.threshold_map(img, min_cluster_size=1, threshold=0.8, binarize=True)
    assert out2.shape == img.shape
    assert out2[2, 2, 2, 0] is True or out2[2, 2, 2, 0] is np.True_
    assert out2[1, 1, 1, 1] is False or out2[1, 1, 1, 1] is np.False_

    # Wrong-length thresholds should error
    with pytest.raises(ValueError):
        utils.threshold_map(img, min_cluster_size=1, threshold=[0.5], binarize=True)


def test_load_mask_user_mask_converted_to_nifti1(tmp_path):
    """`load_mask` should load a user mask and return a NIfTI1 image."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[2, 2, 2] = 1
    # Use NIfTI2 to exercise conversion to NIfTI1
    mask_img = nb.Nifti2Image(mask_arr, affine)
    mask_path = tmp_path / "mask.nii.gz"
    mask_img.to_filename(mask_path)

    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(
        ref_img, mask=str(mask_path), t2smap=None
    )
    assert isinstance(out_mask_img, nb.Nifti1Image)
    assert out_t2s is None
    assert out_adaptive_mask is None
    assert np.array_equal(np.asanyarray(out_mask_img.dataobj), mask_arr)


def test_load_mask_t2smap_only_builds_mask_and_returns_seconds(tmp_path):
    """`load_mask` should build a mask from nonzero T2* and return masked T2* in seconds."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    # Single non-zero voxel, in seconds (per BIDS): 0.02s
    t2s_arr = np.zeros(shape, dtype=np.float32)
    t2s_arr[1, 1, 1] = 0.02
    t2s_img = nb.Nifti1Image(t2s_arr, affine)
    t2s_path = tmp_path / "t2smap.nii.gz"
    t2s_img.to_filename(t2s_path)

    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(
        ref_img, mask=None, t2smap=str(t2s_path)
    )
    assert isinstance(out_mask_img, nb.Nifti1Image)
    out_mask_arr = np.asanyarray(out_mask_img.dataobj)
    assert out_mask_arr.dtype == np.uint8
    assert int(out_mask_arr.sum()) == 1
    assert out_mask_arr[1, 1, 1] == 1
    assert out_t2s is not None
    assert np.asarray(out_t2s).shape == (1,)
    assert np.allclose(out_t2s[0], 0.02)


def test_load_mask_combines_mask_and_t2smap(tmp_path):
    """If both mask and T2* map are provided, T2* zeros should zero-out the mask."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[1, 1, 1] = 1
    mask_arr[2, 2, 2] = 1
    mask_img = nb.Nifti1Image(mask_arr, affine)
    mask_path = tmp_path / "mask.nii.gz"
    mask_img.to_filename(mask_path)

    # Only one of the masked voxels has non-zero T2*
    t2s_arr = np.zeros(shape, dtype=np.float32)
    t2s_arr[1, 1, 1] = 0.03  # seconds
    t2s_img = nb.Nifti1Image(t2s_arr, affine)
    t2s_path = tmp_path / "t2smap.nii.gz"
    t2s_img.to_filename(t2s_path)

    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(
        ref_img, mask=str(mask_path), t2smap=str(t2s_path)
    )
    out_mask_arr = np.asanyarray(out_mask_img.dataobj)
    assert int(out_mask_arr.sum()) == 1
    assert out_mask_arr[1, 1, 1] == 1
    assert out_mask_arr[2, 2, 2] == 0
    assert np.asarray(out_t2s).shape == (1,)
    assert np.allclose(out_t2s[0], 0.03)


def test_load_mask_falls_back_to_compute_epi_mask(monkeypatch):
    """If neither mask nor T2* map are provided, `compute_epi_mask(ref_img)` is used."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    sentinel_mask = nb.Nifti1Image(np.ones(shape, dtype=np.uint8), affine)
    called = {"n": 0, "arg": None}

    def _fake_compute_epi_mask(arg):
        called["n"] += 1
        called["arg"] = arg
        return sentinel_mask

    # `compute_epi_mask` is imported inside `utils.load_mask`, so patch the module attr.
    import nilearn.masking as nm

    monkeypatch.setattr(nm, "compute_epi_mask", _fake_compute_epi_mask)

    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(ref_img, mask=None, t2smap=None)
    assert called["n"] == 1
    assert called["arg"] is ref_img
    assert out_mask_img is sentinel_mask
    assert out_t2s is None
    assert out_adaptive_mask is None


@pytest.mark.parametrize(
    ("n_vols", "tr", "expected"),
    [
        (70, 2.0, 2),  # 140 s
        (75, 2.0, 3),  # 150 s
        (300, 2.0, 6),  # 600 s
        (750, 0.8, 6),  # same duration, different TR
        (750, np.float32(1.4), 9),  # 1050 s, but the float32 product is just below
    ],
)
def test_get_legendre_dtrank(n_vols, tr, expected):
    """Ensure that the number of polynomials follows AFNI's duration rule."""
    assert utils.get_legendre_dtrank(n_vols, tr) == expected


def test_get_legendre_dtrank_fails():
    """Ensure that missing TRs and TRs in milliseconds raise errors."""
    with pytest.raises(ValueError, match="The TR must be provided"):
        utils.get_legendre_dtrank(100, None)

    with pytest.raises(ValueError, match="Check that the TR"):
        utils.get_legendre_dtrank(100, 2000.0)


def test_create_legendre_polynomial_basis_set():
    """Checking that accurate Legendre polynomials are created."""

    n_vols = 100
    legendre_arr = utils.create_legendre_polynomial_basis_set(n_vols, dtrank=6)

    # Testing first 6 orders to 6 decimal accuracy using
    #  explicit equations rathern than scipy's lpmv
    legendre_rounded = np.round(legendre_arr, decimals=6)
    bounds = np.linspace(-1, 1, n_vols)
    # order 0 (all 1's)
    assert (legendre_arr[:, 0] == 1).sum() == n_vols
    # order 1 (y=x)
    assert np.abs((legendre_rounded[:, 1] - np.round(bounds, decimals=6))).sum() == 0
    # order 2 (y = 0.5*(3*x^2 - 1))
    tmp_o2 = 0.5 * (3 * bounds**2 - 1)
    assert np.abs((legendre_rounded[:, 2] - np.round(tmp_o2, decimals=6))).sum() == 0
    # order 3 (y = 0.5*(5*x^3 - 3*x))
    tmp_o3 = 0.5 * (5 * bounds**3 - 3 * bounds)
    assert np.abs((legendre_rounded[:, 3] - np.round(tmp_o3, decimals=6))).sum() == 0
    # order 4 (y = 0.125*(35*x^4 - 30*x^2 + 3))
    tmp_o4 = 0.125 * (35 * bounds**4 - 30 * bounds**2 + 3)
    assert np.abs((legendre_rounded[:, 4] - np.round(tmp_o4, decimals=6))).sum() == 0
    # order 5 (y = 0.125*(63*x^5 - 70*x^3 + 15x))
    tmp_o5 = 0.125 * (63 * bounds**5 - 70 * bounds**3 + 15 * bounds)
    assert np.abs((legendre_rounded[:, 5] - np.round(tmp_o5, decimals=6))).sum() == 0


def test_get_detrend_order():
    """Check that detrending orders are resolved correctly."""
    assert utils.get_detrend_order(None, n_vols=300, tr=2.0) == 0
    assert utils.get_detrend_order(0, n_vols=300, tr=2.0) == 0
    assert utils.get_detrend_order(3, n_vols=300, tr=2.0) == 3
    # AFNI's rule: 1 + floor(duration / 150 s)
    assert utils.get_detrend_order("auto", n_vols=300, tr=2.0) == 5
    assert utils.get_detrend_order("auto", n_vols=100, tr=1.0) == 1
    with pytest.raises(ValueError):
        utils.get_detrend_order(-1, n_vols=300, tr=2.0)


def test_detrend_legendre():
    """Check that Legendre detrending removes trends and keeps the mean."""
    n_vols = 200
    rng = np.random.default_rng(0)
    t = np.linspace(-1, 1, n_vols)
    noise = rng.standard_normal((50, n_vols))
    means = rng.uniform(100, 1000, size=(50, 1))
    data = means + 5 * t[None, :] + 3 * (t[None, :] ** 2) + noise

    detrended, basis = utils.detrend_legendre(data, order=2)
    assert basis.shape == (n_vols, 3)
    # Means are kept
    assert np.allclose(detrended.mean(axis=1), data.mean(axis=1))
    # Demeaned output is orthogonal to the whole basis, including the constant
    demeaned = detrended - detrended.mean(axis=1, keepdims=True)
    assert np.allclose(demeaned @ basis, 0, atol=1e-8)

    # Linear combinations of the rows (like PCA time series) are orthogonal too
    weights = rng.standard_normal((5, 50))
    combos = weights @ demeaned
    assert np.allclose(combos @ basis, 0, atol=1e-6)

    # The polynomial trend is removed, so what remains is close to the noise
    assert np.corrcoef(demeaned.ravel(), noise.ravel())[0, 1] > 0.98

    with pytest.raises(ValueError):
        utils.detrend_legendre(data, order=0)

    with pytest.raises(ValueError):
        utils.detrend_legendre(data[:, :3], order=2)


def test_detrend_legendre_sample_mask():
    """With censoring, the polynomials span every volume and are fit to the retained ones."""
    n_vols = 100
    rng = np.random.default_rng(0)
    sample_mask = np.ones(n_vols, dtype=bool)
    sample_mask[[0, 1, 50, 99]] = False
    t = np.linspace(-1, 1, n_vols)
    data = 100 + 5 * t[None, :] + rng.standard_normal((20, n_vols))

    detrended, basis = utils.detrend_legendre(data[:, sample_mask], 2, sample_mask=sample_mask)
    assert basis.shape == (n_vols, 3)
    np.testing.assert_allclose(basis, utils.create_legendre_polynomial_basis_set(n_vols, 3))
    demeaned = detrended - detrended.mean(axis=1, keepdims=True)
    assert np.allclose(demeaned @ basis[sample_mask], 0, atol=1e-8)

    with pytest.raises(ValueError, match="retains 96 volumes"):
        utils.detrend_legendre(data, 2, sample_mask=sample_mask)


def test_check_te_values(caplog):
    """Ensure that check_te_values returns values in seconds."""
    # Values in seconds (preferred per BIDS) - should be returned as-is
    assert utils.check_te_values([0.015, 0.039, 0.063]) == [0.015, 0.039, 0.063]
    assert utils.check_te_values([0.15, 0.35, 0.55]) == [0.15, 0.35, 0.55]

    # EPTI echo times (48 echoes)
    epti_te_ms = [
        6.70,
        7.63,
        8.56,
        9.49,
        10.42,
        11.35,
        12.28,
        13.21,
        14.14,
        15.07,
        16.00,
        16.93,
        17.86,
        18.79,
        19.72,
        20.65,
        21.58,
        22.51,
        23.44,
        24.37,
        25.30,
        26.23,
        27.16,
        28.09,
        29.02,
        29.95,
        30.88,
        31.81,
        32.74,
        33.67,
        34.60,
        35.53,
        36.46,
        37.39,
        38.32,
        39.25,
        40.18,
        41.11,
        42.04,
        42.97,
        43.90,
        44.83,
        45.76,
        46.69,
        47.62,
        48.55,
        49.48,
        50.41,
    ]
    epti_te_sec = [te / 1000 for te in epti_te_ms]
    # Seconds input returns seconds unchanged
    assert utils.check_te_values(epti_te_sec) == epti_te_sec

    # Values in milliseconds (deprecated) - should be converted to seconds with warning
    np.testing.assert_allclose(utils.check_te_values([15, 39, 63]), [0.015, 0.039, 0.063])
    assert (
        "TE values appear to be in milliseconds. Per BIDS convention, echo times should "
        "be provided in seconds. Support for millisecond TE values is deprecated and will "
        "be removed in a future version. Please provide TE values in seconds."
    ) in caplog.text
    np.testing.assert_allclose(utils.check_te_values([2, 3, 4]), [0.002, 0.003, 0.004])

    # EPTI echo times in milliseconds (deprecated) - should be converted to seconds
    result = utils.check_te_values(epti_te_ms)
    np.testing.assert_allclose(result, epti_te_sec)

    # Check that the error is raised when TE values are in mixed units
    with pytest.raises(ValueError):
        utils.check_te_values([0.5, 2, 3])

    # Check that the error is raised when TE values are not in ascending order
    with pytest.raises(ValueError, match="ascending order"):
        utils.check_te_values([0.015, 0.063, 0.039])
    with pytest.raises(ValueError, match="ascending order"):
        utils.check_te_values([15, 63, 39])
    # Repeated TEs are not allowed either
    with pytest.raises(ValueError, match="ascending order"):
        utils.check_te_values([0.015, 0.039, 0.039])


def test_check_t2s_values(caplog):
    """Ensure that check_t2s_values returns values in seconds."""
    # Values in seconds (expected per BIDS) - should be returned as-is
    t2s_sec = np.array([0.015, 0.025, 0.035, 0.045])
    result = utils.check_t2s_values(t2s_sec)
    np.testing.assert_array_equal(result, [0.015, 0.025, 0.035, 0.045])

    # Values in milliseconds (common mistake) - should be converted to seconds with warning
    t2s_ms = np.array([15.0, 25.0, 35.0, 45.0])
    result = utils.check_t2s_values(t2s_ms)
    np.testing.assert_allclose(result, [0.015, 0.025, 0.035, 0.045])
    assert "milliseconds rather than seconds" in caplog.text

    # Array with zeros (common in T2* maps for masked voxels) - values in seconds
    t2s_with_zeros = np.array([0, 0.020, 0.030, 0, 0.040])
    result = utils.check_t2s_values(t2s_with_zeros)
    np.testing.assert_array_equal(result, [0, 0.020, 0.030, 0, 0.040])

    # All zeros - should return as-is with warning
    t2s_all_zeros = np.array([0, 0, 0, 0])
    result = utils.check_t2s_values(t2s_all_zeros)
    np.testing.assert_array_equal(result, [0, 0, 0, 0])

    # Values that are too large - should raise ValueError
    t2s_invalid = np.array([1500, 2500, 3500])
    with pytest.raises(ValueError):
        utils.check_t2s_values(t2s_invalid)


def test_parse_volume_indices():
    """Ensure that parse_volume_indices returns the correct values."""
    assert utils.parse_volume_indices("0,1,2") == [0, 1, 2]
    assert utils.parse_volume_indices("0:3") == [0, 1, 2]
    assert utils.parse_volume_indices("0:3,5,6,10:12") == [0, 1, 2, 5, 6, 10, 11]

    # Check that errors are raised for invalid inputs
    # Step size is not supported
    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices("0:10:2")

    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices("::2")

    # Open-ended range is not supported
    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices(":5")

    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices("5:")

    # Negative indices are not supported (in a range)
    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices("0:-5")

    # Negative indices are not supported (at all)
    with pytest.raises(ValueError, match="Invalid volume indices string"):
        utils.parse_volume_indices("-1")


def test_parse_volume_indices_empty_and_whitespace():
    """None, empty, and whitespace-only strings mean no indices."""
    assert utils.parse_volume_indices(None) == []
    assert utils.parse_volume_indices("") == []
    assert utils.parse_volume_indices("   ") == []
    # Whitespace around entries and duplicates are tolerated
    assert utils.parse_volume_indices(" 3 , 1:3 , 3 ") == [1, 2, 3]


@pytest.mark.parametrize(
    "indices_str, match",
    [
        ("5:3", "is empty"),
        ("4:4", "is empty"),
        ("a", "is not an integer"),
        ("1.5", "is not an integer"),
        ("0:b", "is not an integer"),
        ("0,,5", "Empty entries"),
        ("0,5,", "Empty entries"),
    ],
)
def test_parse_volume_indices_invalid(indices_str, match):
    """Reversed/empty ranges, non-integers, and empty entries raise clear errors."""
    with pytest.raises(ValueError, match=match):
        utils.parse_volume_indices(indices_str)


def test_get_sample_mask_no_censoring():
    """No exclusions give an all-True mask of the post-dummy length."""
    for exclude in (None, "", "  "):
        sample_mask = utils.get_sample_mask(10, dummy_scans=2, exclude=exclude)
        assert sample_mask.dtype == bool
        assert sample_mask.shape == (8,)
        assert sample_mask.all()


def test_get_sample_mask_indices_and_dummy_offset():
    """Exclude indices refer to input volumes and are offset by the dummy scans."""
    sample_mask = utils.get_sample_mask(10, dummy_scans=2, exclude="2,5:7,9")
    # Input volumes 2, 5, 6, 9 -> post-dummy volumes 0, 3, 4, 7
    np.testing.assert_array_equal(np.flatnonzero(~sample_mask), [0, 3, 4, 7])

    # Without dummy scans, indices are used as given
    sample_mask = utils.get_sample_mask(10, exclude="0,9")
    np.testing.assert_array_equal(np.flatnonzero(~sample_mask), [0, 9])


def test_get_sample_mask_across_dummy_boundary(caplog):
    """Indices within the dummy scans are dropped with a warning."""
    sample_mask = utils.get_sample_mask(10, dummy_scans=3, exclude="1:5")
    np.testing.assert_array_equal(np.flatnonzero(~sample_mask), [0, 1])
    assert "fall within the 3 dummy scan(s)" in caplog.text


def test_get_sample_mask_only_dummies(caplog):
    """Excluding only dummy scans is a no-op with a warning."""
    sample_mask = utils.get_sample_mask(10, dummy_scans=3, exclude="0:3")
    assert sample_mask.all()
    assert "All exclude indices overlap with dummy scans" in caplog.text


def test_get_sample_mask_bounds():
    """The last input volume is valid; the number of input volumes is not."""
    sample_mask = utils.get_sample_mask(10, dummy_scans=1, exclude="9")
    np.testing.assert_array_equal(np.flatnonzero(~sample_mask), [8])

    with pytest.raises(ValueError, match=r"Exclude indices \[10\] are out of bounds"):
        utils.get_sample_mask(10, dummy_scans=1, exclude="10")

    with pytest.raises(ValueError, match=r"between 0 and 9"):
        utils.get_sample_mask(10, exclude="5:12")


def test_get_sample_mask_invalid():
    """Excluding every remaining volume, or invalid dummy counts, raise errors."""
    with pytest.raises(ValueError, match="At least one volume must be retained"):
        utils.get_sample_mask(10, dummy_scans=2, exclude="2:10")

    with pytest.raises(ValueError, match="number of dummy scans"):
        utils.get_sample_mask(10, dummy_scans=10)

    with pytest.raises(ValueError, match="number of dummy scans"):
        utils.get_sample_mask(10, dummy_scans=-1)

    with pytest.raises(ValueError, match="at least one volume"):
        utils.get_sample_mask(0)


def test_setup_censoring():
    """The helper returns the sample mask, plus input-volume indices and a fit mask."""
    ref_img = nib.Nifti1Image(np.zeros((2, 2, 2, 10), dtype=np.float32), np.eye(4))

    # Censoring: retained volumes are reported in input-volume (pre-dummy) indices
    sample_mask, retained_input_vols, fit_sample_mask = utils.setup_censoring(
        ref_img,
        dummy_scans=2,
        exclude="2,5:7,9",
    )
    np.testing.assert_array_equal(np.flatnonzero(~sample_mask), [0, 3, 4, 7])
    np.testing.assert_array_equal(retained_input_vols, [3, 4, 7, 8])
    assert fit_sample_mask is sample_mask

    # No censoring (including only dummy scans excluded): fit inputs stay None
    for exclude in (None, "0:2"):
        sample_mask, retained_input_vols, fit_sample_mask = utils.setup_censoring(
            ref_img,
            dummy_scans=2,
            exclude=exclude,
        )
        assert sample_mask.shape == (8,)
        assert sample_mask.all()
        assert retained_input_vols is None
        assert fit_sample_mask is None

    # A 3D reference image has one volume
    ref_img_3d = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    sample_mask, retained_input_vols, fit_sample_mask = utils.setup_censoring(ref_img_3d)
    np.testing.assert_array_equal(sample_mask, [True])
    assert retained_input_vols is None
    assert fit_sample_mask is None


def test_select_data():
    """Voxels and volumes are selected together from 2D and 3D data."""
    data = np.arange(4 * 3 * 5).reshape(4, 3, 5)
    mask = np.array([1, 0, 1, 1])
    sample_mask = np.array([True, False, True, True, False])
    voxels = [0, 2, 3]
    volumes = [0, 2, 3]

    selected = utils.select_data(data, mask, sample_mask)
    np.testing.assert_array_equal(selected, data[voxels][:, :, volumes])
    selected = utils.select_data(data[:, 0, :], mask, sample_mask)
    np.testing.assert_array_equal(selected, data[voxels, 0, :][:, volumes])
    np.testing.assert_array_equal(utils.select_data(data, mask), data[voxels])
    np.testing.assert_array_equal(utils.select_data(data[:, 0, :], mask), data[voxels, 0, :])


def test_make_censoring_table():
    """The censoring table maps post-dummy volumes to input volumes and times."""
    sample_mask = np.array([True, False, False, True, True])
    table = utils.make_censoring_table(sample_mask, dummy_scans=2, tr=2.0)
    assert list(table.columns) == [
        "volume_index",
        "original_volume_index",
        "time",
        "sample_mask",
    ]
    np.testing.assert_array_equal(table["volume_index"], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(table["original_volume_index"], [2, 3, 4, 5, 6])
    np.testing.assert_allclose(table["time"], [0.0, 2.0, 4.0, 6.0, 8.0])
    np.testing.assert_array_equal(table["sample_mask"], [1, 0, 0, 1, 1])

    table = utils.make_censoring_table(sample_mask, tr=None)
    assert table["time"].isna().all()


def test_make_censoring_regressors():
    """Each censored volume gets its own one-hot column."""
    sample_mask = np.array([True, False, False, True, False])
    regressors = utils.make_censoring_regressors(sample_mask)
    assert list(regressors.columns) == [
        "censored_volume_00",
        "censored_volume_01",
        "censored_volume_02",
    ]
    np.testing.assert_array_equal(
        regressors.to_numpy(),
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]],
    )

    # Nothing censored: no columns, but still one row per volume
    assert utils.make_censoring_regressors(np.ones(5, dtype=bool)).shape == (5, 0)

    # Names are padded so that they sort in temporal order
    columns = list(utils.make_censoring_regressors(np.arange(120) >= 101).columns)
    assert columns[0] == "censored_volume_000"
    assert columns[-1] == "censored_volume_100"
    assert columns == sorted(columns)


def test_make_censoring_regressors_equivalent_to_dropping_volumes():
    """Regressing out the one-hot columns gives the same betas as dropping the volumes."""
    rng = np.random.default_rng(0)
    sample_mask = np.ones(40, dtype=bool)
    sample_mask[[3, 4, 20, 39]] = False
    design = np.column_stack([np.ones(40), rng.standard_normal((40, 2))])
    data = rng.standard_normal(40)
    data[~sample_mask] += 1000

    expected = np.linalg.lstsq(design[sample_mask], data[sample_mask], rcond=None)[0]
    regressors = utils.make_censoring_regressors(sample_mask).to_numpy()
    betas = np.linalg.lstsq(np.column_stack([design, regressors]), data, rcond=None)[0]
    np.testing.assert_allclose(betas[:3], expected)


@pytest.mark.parametrize(
    "unit, header_tr, expected",
    [
        ("sec", 2.0, 2.0),
        ("msec", 2000.0, 2.0),
        ("usec", 2_000_000.0, 2.0),
        ("unknown", 2.0, 2.0),
        ("sec", 0.0, None),
    ],
)
def test_get_tr_seconds(unit, header_tr, expected):
    """TRs are converted to seconds based on the header's time units."""
    img = nib.Nifti1Image(np.zeros((2, 2, 2, 3), dtype=np.float32), np.eye(4))
    img.header.set_zooms((1.0, 1.0, 1.0, header_tr))
    img.header.set_xyzt_units(xyz="mm", t=unit)
    tr = utils.get_tr_seconds(img)
    if expected is None:
        assert tr is None
    else:
        assert tr == pytest.approx(expected)


def test_get_tr_seconds_3d():
    """3D images have no TR."""
    img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    assert utils.get_tr_seconds(img) is None


def test_get_censoring_metadata():
    """The censoring sidecar summarizes the censoring pattern."""
    sample_mask = np.array([True, False, False, True, False, True, True, True])
    metadata = utils.get_censoring_metadata(sample_mask, dummy_scans=1, exclude="2:4,6")
    assert metadata["ExcludeInput"] == "2:4,6"
    assert metadata["DummyScans"] == 1
    assert metadata["NumberOfVolumes"] == 8
    assert metadata["NumberOfRetainedVolumes"] == 5
    assert metadata["NumberOfCensoredVolumes"] == 3
    assert metadata["CensoredFraction"] == pytest.approx(3 / 8)
    assert metadata["LongestCensoredRun"] == 2
    for column in ("volume_index", "original_volume_index", "time", "sample_mask"):
        assert "Description" in metadata[column]


def test_interpolate_masked_values_some_failures():
    # 5 voxels in a line (5x1x1). Affine is identity so physical == voxel coords.
    img = nib.Nifti1Image(np.ones((5, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(5, dtype=bool)  # all 5 brain voxels in denoising mask

    data = np.array([99.0, 2.0, 3.0, 4.0, 99.0])
    failures = np.array([True, False, False, False, True])

    result = utils.interpolate_masked_values(data, failures, img, mask)

    # Voxel 0 at x=0: nearest non-failing voxel is voxel 1 at x=1 (val=2.0)
    assert result[0] == 2.0
    # Voxel 4 at x=4: nearest non-failing voxel is voxel 3 at x=3 (val=4.0)
    assert result[4] == 4.0
    # Non-failing voxels are unchanged
    np.testing.assert_array_equal(result[1:4], data[1:4])


def test_interpolate_masked_values_no_failures():
    img = nib.Nifti1Image(np.ones((3, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(3, dtype=bool)
    data = np.array([1.0, 2.0, 3.0])
    failures = np.zeros(3, dtype=bool)

    result = utils.interpolate_masked_values(data, failures, img, mask)

    np.testing.assert_array_equal(result, data)


def test_interpolate_masked_values_all_failures(caplog):
    import logging

    img = nib.Nifti1Image(np.ones((3, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(3, dtype=bool)
    data = np.array([1.0, 2.0, 3.0])
    failures = np.ones(3, dtype=bool)

    with caplog.at_level(logging.WARNING, logger="GENERAL"):
        result = utils.interpolate_masked_values(data, failures, img, mask)

    assert "cannot interpolate" in caplog.text.lower()
    np.testing.assert_array_equal(result, data)


def test_interpolate_masked_values_timeseries():
    # 5 voxels, 2 timepoints; different failing voxel per timepoint
    img = nib.Nifti1Image(np.ones((5, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(5, dtype=bool)

    data = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0])[:, np.newaxis], (1, 2))
    failures = np.zeros((5, 2), dtype=bool)
    failures[0, 0] = True  # t=0: voxel 0 fails
    failures[4, 1] = True  # t=1: voxel 4 fails

    result = utils.interpolate_masked_values(data, failures, img, mask)

    # t=0: voxel 0 gets value of nearest non-failing (voxel 1, val=2.0)
    assert result[0, 0] == 2.0
    # t=1: voxel 4 gets value of nearest non-failing (voxel 3, val=4.0)
    assert result[4, 1] == 4.0
    # Non-failing entries are unchanged
    assert result[4, 0] == 5.0
    assert result[0, 1] == 1.0


def test_interpolate_masked_values_shape_preservation():
    img = nib.Nifti1Image(np.ones((3, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(3, dtype=bool)

    data_1d = np.array([1.0, 2.0, 3.0])
    failures_1d = np.array([True, False, False])
    result_1d = utils.interpolate_masked_values(data_1d, failures_1d, img, mask)
    assert result_1d.shape == data_1d.shape

    data_2d = np.ones((3, 5))
    failures_2d = np.zeros((3, 5), dtype=bool)
    failures_2d[0, :] = True
    result_2d = utils.interpolate_masked_values(data_2d, failures_2d, img, mask)
    assert result_2d.shape == data_2d.shape


def test_interpolate_masked_values_shape_mismatch_raises():
    img = nib.Nifti1Image(np.ones((3, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(3, dtype=bool)
    data = np.array([1.0, 2.0, 3.0])
    failures = np.zeros((3, 2), dtype=bool)  # wrong shape

    with pytest.raises(ValueError, match="failures shape"):
        utils.interpolate_masked_values(data, failures, img, mask)


def test_interpolate_masked_values_mask_sum_mismatch_raises():
    img = nib.Nifti1Image(np.ones((5, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(5, dtype=bool)
    data = np.array([1.0, 2.0, 3.0])  # only 3 rows, but mask has 5 True values
    failures = np.zeros(3, dtype=bool)

    with pytest.raises(ValueError, match="mask has"):
        utils.interpolate_masked_values(data, failures, img, mask)


def test_interpolate_masked_values_precomputed_phys_coords():
    img = nib.Nifti1Image(np.ones((5, 1, 1), dtype=np.uint8), np.eye(4))
    mask = np.ones(5, dtype=bool)
    data = np.array([99.0, 2.0, 3.0, 4.0, 99.0])
    failures = np.array([True, False, False, False, True])

    phys_coords = utils.mask_to_phys_coords(img, mask)
    result = utils.interpolate_masked_values(data, failures, img, mask, phys_coords=phys_coords)

    assert result[0] == 2.0
    assert result[4] == 4.0
    np.testing.assert_array_equal(result[1:4], data[1:4])


def test_load_mask_adaptive_mask(tmp_path):
    """Integer-valued masks with values above 1 should be treated as adaptive masks."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    mask_arr = np.zeros(shape, dtype=np.int16)
    mask_arr[1, 1, 1] = 1
    mask_arr[2, 2, 2] = 3
    mask_arr[3, 3, 3] = 2
    mask_path = tmp_path / "adaptive_mask.nii.gz"
    nb.Nifti1Image(mask_arr, affine).to_filename(mask_path)

    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(
        ref_img,
        mask=str(mask_path),
        t2smap=None,
        n_echos=3,
    )
    out_mask_arr = np.asanyarray(out_mask_img.dataobj)
    assert out_t2s is None
    assert np.array_equal(out_mask_arr, mask_arr > 0)
    # Values should follow the same voxel order as the binary mask
    assert np.array_equal(out_adaptive_mask, mask_arr[mask_arr > 0])
    assert np.issubdtype(out_adaptive_mask.dtype, np.integer)

    # Combined with a T2* map, the adaptive mask should be reduced along with the mask
    t2s_arr = np.zeros(shape, dtype=np.float32)
    t2s_arr[1, 1, 1] = 0.03
    t2s_arr[2, 2, 2] = 0.04
    t2s_path = tmp_path / "t2smap.nii.gz"
    nb.Nifti1Image(t2s_arr, affine).to_filename(t2s_path)
    out_mask_img, out_t2s, out_adaptive_mask = utils.load_mask(
        ref_img,
        mask=str(mask_path),
        t2smap=str(t2s_path),
        n_echos=3,
    )
    assert int(np.asanyarray(out_mask_img.dataobj).sum()) == 2
    assert np.array_equal(out_adaptive_mask, [1, 3])
    assert np.allclose(out_t2s, [0.03, 0.04])

    # Adaptive mask values cannot exceed the number of echoes
    with pytest.raises(ValueError, match="greater than the number of echoes"):
        utils.load_mask(ref_img, mask=str(mask_path), t2smap=None, n_echos=2)


def test_load_mask_nonbinary_float_mask_is_binarized(tmp_path):
    """Non-integer masks (e.g., probabilistic masks) should still be binarized."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    mask_arr = np.zeros(shape, dtype=np.float32)
    mask_arr[1, 1, 1] = 0.5
    mask_arr[2, 2, 2] = 2.5
    mask_path = tmp_path / "mask.nii.gz"
    nb.Nifti1Image(mask_arr, affine).to_filename(mask_path)

    out_mask_img, _, out_adaptive_mask = utils.load_mask(ref_img, mask=str(mask_path), n_echos=3)
    assert out_adaptive_mask is None
    assert np.array_equal(np.asanyarray(out_mask_img.dataobj), mask_arr > 0)


def test_make_adaptive_mask_user_adaptive_mask():
    """A user-provided adaptive mask should be used instead of the adaptive mask methods."""
    rng = np.random.default_rng(0)
    n_samples, n_echos, n_vols = 20, 4, 10
    data = rng.uniform(100, 200, size=(n_samples, n_echos, n_vols))
    user_adaptive_mask = rng.integers(0, n_echos + 1, size=n_samples)
    # Bad data in the third echo of the first sample should limit it to 2 good echoes
    user_adaptive_mask[0] = n_echos
    data[0, 2, :] = 0

    mask, adaptive_mask = utils.make_adaptive_mask(
        data,
        threshold=1,
        methods=["dropout", "decay"],
        adaptive_mask=user_adaptive_mask,
    )
    expected = user_adaptive_mask.copy()
    expected[0] = 2
    assert np.array_equal(adaptive_mask, expected)
    assert np.array_equal(mask, expected > 0)

    # Re-running with the output adaptive mask should not change it
    _, adaptive_mask2 = utils.make_adaptive_mask(data, adaptive_mask=adaptive_mask)
    assert np.array_equal(adaptive_mask2, adaptive_mask)

    with pytest.raises(ValueError, match="does not match"):
        utils.make_adaptive_mask(data, adaptive_mask=user_adaptive_mask[:-1])

    with pytest.raises(ValueError, match="between 0 and the number of echoes"):
        utils.make_adaptive_mask(data, adaptive_mask=user_adaptive_mask + n_echos)


def test_make_adaptive_mask_constant_echoes():
    """Echoes that do not change over time should be considered bad."""
    data = np.random.default_rng(0).uniform(100, 200, size=(4, 4, 10))
    data[1, :, :] = np.array([400, 300, 200, 100])[:, None]  # every echo is constant
    data[2, 3, :] = 100  # only the last echo is constant
    data[3, 0, :] = 100  # only the first echo is constant

    mask, adaptive_mask = utils.make_adaptive_mask(data, methods=["none"])
    np.testing.assert_array_equal(adaptive_mask, [4, 0, 3, 0])
    np.testing.assert_array_equal(mask, [True, False, True, False])

    # A single volume cannot change over time, so it should not be flagged
    _, adaptive_mask = utils.make_adaptive_mask(data[..., :1], methods=["none"])
    np.testing.assert_array_equal(adaptive_mask, [4, 4, 4, 4])


def test_is_adaptive_mask():
    """Only integer-valued masks with values above 1 should be detected as adaptive masks."""
    assert utils._is_adaptive_mask(np.array([0, 1, 2, 3]))
    assert not utils._is_adaptive_mask(np.array([0, 1, 1, 0]))
    assert not utils._is_adaptive_mask(np.array([0.0, 0.5, 2.5]))
    # Empty masks and masks with non-finite values are not adaptive masks
    assert not utils._is_adaptive_mask(np.zeros(4))
    assert not utils._is_adaptive_mask(np.array([0, 2, np.inf]))


def test_load_mask_adaptive_mask_without_n_echos(tmp_path):
    """Adaptive masks should load without validation against the number of echoes."""
    import nibabel as nb

    shape = (5, 5, 5)
    affine = np.eye(4)
    ref_img = nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)

    mask_arr = np.zeros(shape, dtype=np.int16)
    mask_arr[1, 1, 1] = 5
    mask_arr[2, 2, 2] = 2
    mask_path = tmp_path / "adaptive_mask.nii.gz"
    nb.Nifti1Image(mask_arr, affine).to_filename(mask_path)

    _, _, out_adaptive_mask = utils.load_mask(ref_img, mask=str(mask_path))
    assert np.array_equal(out_adaptive_mask, mask_arr[mask_arr > 0])
