"""Utilities for tedana package."""

import logging
import os.path as op
import platform
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
from bokeh import __version__ as bokeh_version
from mapca import __version__ as mapca_version
from matplotlib import __version__ as matplotlib_version
from nibabel import __version__ as nibabel_version
from nibabel.affines import apply_affine
from nilearn import __version__ as nilearn_version
from numpy import __version__ as numpy_version
from pandas import __version__ as pandas_version
from robustica import __version__ as robustica_version
from scipy import __version__ as scipy_version
from scipy import ndimage
from scipy.spatial import KDTree
from scipy.special import lpmv
from sklearn import __version__ as sklearn_version
from sklearn.utils import check_array
from threadpoolctl import __version__ as threadpoolctl_version
from tqdm import __version__ as tqdm_version

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


def _resolve_backend(backend):
    """Resolve a requested execution backend without importing CUDA on the CPU path.

    This shared resolver lets individual workflow steps opt into accelerators
    while keeping CUDA optional for CPU-only installations.

    Parameters
    ----------
    backend : {"cpu", "cuda", "auto"}
        Requested execution backend. ``"cpu"`` always selects the CPU.
        ``"cuda"`` requires CuPy, at least one CUDA device, and the CUDA
        toolkit headers CuPy needs to compile kernels. ``"auto"`` selects CUDA
        when available and otherwise falls back to the CPU.

    Returns
    -------
    resolved_backend : {"cpu", "cuda"}
        Available backend selected for the requested configuration.

    Raises
    ------
    ValueError
        If ``backend`` is not ``"cpu"``, ``"cuda"``, or ``"auto"``.
    RuntimeError
        If ``backend`` is ``"cuda"`` and CuPy cannot be imported, no CUDA
        device is available, or CuPy cannot compile and run a kernel.

    Warns
    -----
    Logs a warning when ``backend`` is ``"auto"`` and CUDA is unavailable.
    """
    backend = backend.lower()
    if backend not in {"cpu", "cuda", "auto"}:
        raise ValueError("backend must be one of 'cpu', 'cuda', or 'auto'")
    if backend == "cpu":
        return "cpu"

    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA devices were detected")

        # CuPy compiles kernels on first use, which fails without the CUDA
        # toolkit headers even when a device is present, so run a tiny kernel.
        float(cp.exp(cp.zeros(1)).sum())
        LGR.info(f"Running with {cp.cuda.runtime.getDeviceCount()} GPUs")
    except Exception as exc:
        if backend == "cuda":
            raise RuntimeError(
                "The CUDA backend requires CuPy, an available CUDA device, and the CUDA "
                "toolkit headers. Install tedana with its GPU extra (tedana[gpu]) to install "
                "an appropriate version of CuPy and the CUDA toolkit."
            ) from exc
        LGR.warning("CUDA backend unavailable (%s); falling back to CPU.", exc)
        return "cpu"

    return "cuda"


def make_adaptive_mask(
    data,
    n_independent_echos=None,
    threshold=1,
    methods=["dropout"],
    adaptive_mask=None,
):
    """Make map of `data` specifying longest echo a voxel can be sampled with.

    Parameters
    ----------
    data : (Mb x E x T) array_like
        Multi-echo data array, where `Mb` is samples in base mask, `E` is echos, and `T` is time.
    n_independent_echos : :obj:`int`, optional
        Number of independent echoes to use in goodness of fit metrics (fstat).
        Primarily used for EPTI acquisitions.
        If None, number of echoes will be used. Default is None.
    threshold : :obj:`int`, optional
        Minimum echo count to retain in the mask.
        Default is 1, which is equivalent to not thresholding.
    methods : :obj:`list`, optional
        List of methods to use for adaptive mask generation. Default is ["dropout"].
        Valid methods are "decay", "dropout", and "none".
        Ignored if ``adaptive_mask`` is provided.
    adaptive_mask : (Mb,) array_like of int or None, optional
        A precomputed adaptive mask (e.g., from a previous run of tedana),
        with one value per sample in the base mask.
        If provided, it is used in place of the ``methods``, so that the
        adaptive mask is not eroded further by re-running the
        data-dependent methods on it.
        It is only reduced where the data are NaN, zero, negative, or constant over time,
        as with every adaptive mask.
        Default is None.

    Returns
    -------
    mask : (Mb,) :obj:`numpy.ndarray`
        Boolean array of samples in mask that have sufficient signal in at least ``threshold``
        echos.
    adaptive_mask : (Mb,) :obj:`numpy.ndarray`
        Valued array indicating the number of echos with sufficient signal in a given voxel.

    Notes
    -----
    Echoes with NaN, zero, or negative values, or with values that do not change over time,
    are always considered "bad".

    The adaptive mask can also flag "bad" echoes via two methods: dropout and decay.
    Either or both methods are applied to the mean magnitude across time for each voxel and echo.

    Dropout

    Remove voxels with relatively low mean magnitudes from the mask.

    This method uses distributions of values across the mask.
    Therefore, it is sensitive to the quality of the mask.
    A bad mask may result in a bad adaptive mask.

    This method is implemented as follows:

    a.  Calculate the 33rd percentile of values in the first echo,
        based on voxel-wise mean over time.
    b.  Identify the voxel where the first echo's mean value is equal to the 33rd percentile.
        Basically, this identifies "exemplar" voxel reflecting the 33rd percentile.

        -   The 33rd percentile is arbitrary.
        -   If more than one voxel has a value exactly equal to the 33rd percentile,
            keep all of them.
    c.  For the exemplar voxel from the first echo, calculate 1/3 of the mean value for each echo.

        -   This is the threshold for "good" data.
        -   The 1/3 value is arbitrary.
        -   If there was more than one exemplar voxel, retain the the highest value for each echo.
    d.  For each voxel, identify the last echo with a mean value greater than the
        corresponding echo's threshold.

        -   Preceding echoes (including ones with mean values less than the threshold)
            are considered "good" data. That means, if echoes 1-3 in a voxel are
            [good, good, bad] the adaptive mask will assign a 2, and if they are
            [good, bad, good], the adaptive mask will assign a 3.

    Decay

    Determine the echo at which the signal stops decreasing for each voxel.
    If a voxel's signal stops decreasing as echo time increases, then we can infer that the
    voxel has either fully dephased (i.e., "bottomed out") or been contaminated by noise.
    This essentially identifies the last echo with "good" data.
    For a scan that collects many echoes for T2* estimation or has a relatively short echo
    spacing, it is possible that a later echo will have a higher value,
    but the overall trend still shows a decay.
    This method should not be used in those situations.

    The element-wise minimum value between any selected methods is used to construct the adaptive
    mask.
    """
    n_samples, n_echos, n_vols = data.shape

    if adaptive_mask is not None:
        adaptive_mask = np.asarray(adaptive_mask)
        if adaptive_mask.shape != (n_samples,):
            raise ValueError(
                f"Shape of adaptive mask {adaptive_mask.shape} does not match "
                f"number of samples in data ({n_samples})."
            )

        if np.any(adaptive_mask < 0) or np.any(adaptive_mask > n_echos):
            raise ValueError(
                f"Adaptive mask values must be between 0 and the number of echoes ({n_echos})."
            )

        LGR.info("Using user-provided adaptive mask. Adaptive mask methods will not be applied.")
        RepLGR.info(
            "A user-provided adaptive mask, in which each voxel's value reflects the number "
            "of echoes with 'good' data, was used."
        )
    elif (methods is None) or (len(methods) == 1 and methods[0].lower() == "none"):
        LGR.warning(
            "No methods provided for adaptive mask generation. "
            "Only removing voxels with negative, NaN, or constant values"
        )
        RepLGR.info(
            "An adaptive mask was then generated that retained echoes with negative or NaN values."
        )
    else:
        RepLGR.info(
            f"An adaptive mask was then generated using the {'+'.join(methods)} method(s), "
            "in which each voxel's value reflects the number of echoes with 'good' data."
        )
    assert all([method.lower() in ["decay", "dropout", "none"] for method in methods])

    adaptive_masks = []

    # Generate a base adaptive mask that flags any NaN, zero, or negative values
    bad_data_vals = np.isnan(data) + (data <= 0)
    bad_vox_echoes = np.any(bad_data_vals, axis=-1)
    if n_vols > 1:
        # Also flag constant time series, which would produce NaNs when z-scored
        bad_vox_echoes |= np.all(data == data[..., :1], axis=-1)

    good_vox_echoes = 1 - bad_vox_echoes.astype(int)
    base_adaptive_mask = np.zeros(n_samples, dtype=int)
    for echo_idx in range(n_echos):
        # For voxels that were in the mask for the immediately previous echo
        # If they are still good in the current echo, increment the adaptive
        # mask value
        base_adaptive_mask[
            (base_adaptive_mask == (echo_idx)) * (good_vox_echoes[:, echo_idx] == 1)
        ] = (echo_idx + 1)

    adaptive_masks.append(base_adaptive_mask)

    if adaptive_mask is not None:
        # Use the precomputed adaptive mask instead of the data-dependent methods
        adaptive_masks.append(adaptive_mask.astype(int))
        methods = []

    if ("dropout" in methods) or ("decay" in methods):
        echo_means = data.mean(axis=-1)  # temporal mean of echos

    if "dropout" in methods:
        # take temporal mean of echos and extract non-zero values in first echo
        first_echo = echo_means[echo_means[:, 0] != 0, 0]

        # get 33rd %ile of `first_echo` and find corresponding index
        # NOTE: percentile is arbitrary
        if np.lib.NumpyVersion(np.__version__) >= "1.22.0":
            perc = np.percentile(first_echo, 33, method="higher")
        else:
            perc = np.percentile(first_echo, 33, interpolation="higher")
        perc_val = echo_means[:, 0] == perc

        # extract values from all echos at relevant index
        # NOTE: threshold of 1/3 voxel value is arbitrary
        lthrs = np.squeeze(echo_means[perc_val].T) / 3

        # if multiple samples were extracted per echo, keep the one w/the highest signal
        if lthrs.ndim > 1:
            lthrs = lthrs[:, lthrs.sum(axis=0).argmax()]

        LGR.info("Echo-wise intensity thresholds for adaptive mask: %s", lthrs)

        # Find the last good echo for each voxel
        # Start with every voxel's value==0, increment up the echoes, and
        # change to a new value every time a later good echo is found
        dropout_adaptive_mask = np.zeros(n_samples, dtype=np.int16)
        for echo_idx in range(n_echos):
            idx = np.abs(echo_means[:, echo_idx]) > lthrs[echo_idx]
            dropout_adaptive_mask[idx] = echo_idx + 1

        adaptive_masks.append(dropout_adaptive_mask)

        adaptive_masks.append(dropout_adaptive_mask)

    if "decay" in methods:
        # Determine where voxels stop decreasing in signal from echo to echo
        echo_diffs = np.hstack((np.full((n_samples, 1), -1), np.diff(echo_means, axis=1)))
        diff_mask = echo_diffs >= 0  # flag where signal is not decreasing
        last_decreasing_echo = diff_mask.argmax(axis=1)
        last_decreasing_echo[last_decreasing_echo == 0] = n_echos  # if no increase, set to n_echos
        adaptive_masks.append(last_decreasing_echo)

    # Retain the most conservative of the selected adaptive mask estimates
    adaptive_mask = np.minimum.reduce(adaptive_masks)

    # TODO: Use visual report to make checking the reduced mask easier
    if np.any(adaptive_mask < threshold):
        n_bad_voxels = np.sum(adaptive_mask < threshold)
        LGR.warning(
            f"{n_bad_voxels} voxels in user-defined mask do not have good signal. "
            "Removing voxels from mask."
        )
        adaptive_mask[adaptive_mask < threshold] = 0

    if isinstance(n_independent_echos, int):
        # For EPTI sequences, the way we use adaptive mask thresholding fails
        # because sequential echoes have overlapping information and
        # there is no clear mapping between the independent sources and the echoes.
        # Since EPTI has less dropout, it is unclear how often this will cause issues.
        # To track this, we are flagging voxels that might mark less independent signal.
        # If such voxels appear often, this would show we might need to alter how the mask is used.
        # The thresh where there might not be 3 independent sources of data within the good echoes
        # For n_echos=100 & n_independent_echos=3, threshold_dof=66.
        # For n_echos=100 & n_independent_echos=4, threshold_dof=50
        threshold_3dof = np.floor(2 * n_echos / n_independent_echos)
        n_3dof_voxels = np.sum(np.logical_and(adaptive_mask < threshold_3dof, adaptive_mask >= 1))
        perc_3dof_voxels = 100 * n_3dof_voxels / np.sum(adaptive_mask >= 1)
        if perc_3dof_voxels > 0:
            LGR.warning(
                f"{n_3dof_voxels} voxels ({np.round(perc_3dof_voxels, decimals=1)}%) have fewer "
                f"than {np.round(threshold_3dof)} "
                "good voxels. These voxels will be used in all analyses, "
                "but might not include 3 independent echo measurements."
            )

        # There's a separate warning about DOF if it's possible there's a DOF reduction.
        if n_independent_echos > 3:
            # The threshold where the loss of good echoes might affect the DOF
            # For n_echos=100 & n_independent_echos=4, threshold_dof=75
            threshold_dof = np.floor((n_independent_echos - 1) * n_echos / n_independent_echos)
            n_dof_voxels = np.sum(
                np.logical_and(adaptive_mask < threshold_dof, adaptive_mask >= 1)
            )
            perc_dof_voxels = 100 * n_dof_voxels / np.sum(adaptive_mask >= 1)
            LGR.warning(
                f"{n_dof_voxels} voxels ({np.round(perc_dof_voxels, decimals=1)}%) have fewer "
                f"than {np.round(threshold_dof)} good voxels. "
                f"The degrees of freedom for fits across echoes will remain {n_independent_echos} "
                f"even if there might be fewer independent echo measurements."
            )
    modified_mask = adaptive_mask.astype(bool)

    return modified_mask, adaptive_mask


def unmask(data, mask):
    """
    Unmasks `data` using non-zero entries of `mask`.

    Parameters
    ----------
    data : (M [x E [x T]]) array_like
        Masked array, where `M` is the number of `True` values in `mask`
    mask : (S,) array_like
        Boolean array of `S` samples that was used to mask `data`. It should
        have exactly `M` True values.

    Returns
    -------
    out : (S [x E [x T]]) :obj:`numpy.ndarray`
        Unmasked `data` array
    """
    if data.shape[0] != mask.sum():
        raise ValueError(
            f"Number of data samples ({data.shape[0]}) does not match number of mask samples "
            f"({mask.sum()})."
        )

    mask = mask.astype(bool)
    out = np.zeros(mask.shape + data.shape[1:], dtype=data.dtype)
    out[mask] = data
    return out


def dice(arr1, arr2, axis=None):
    """
    Compute Dice's similarity index between two numpy arrays.

    Arrays will be
    binarized before comparison.

    This method was first proposed in :footcite:t:`dice1945measures` and
    :footcite:t:`sorensen1948method`.

    Parameters
    ----------
    arr1, arr2 : array_like
        Input arrays, arrays to binarize and compare.
    axis : None or int, optional
        Axis along which the DSIs are computed.
        The default is to compute the DSI of the flattened arrays.

    Returns
    -------
    dsi : :obj:`float`
        Dice-Sorenson index.

    Notes
    -----
    This implementation was based on
    https://gist.github.com/brunodoamaral/e130b4e97aa4ebc468225b7ce39b3137.

    References
    ----------
    .. footbibliography::
    """
    arr1 = np.array(arr1 != 0).astype(int)
    arr2 = np.array(arr2 != 0).astype(int)

    if arr1.shape != arr2.shape:
        raise ValueError("Shape mismatch: arr1 and arr2 must have the same shape.")

    if axis is not None and axis > (arr1.ndim - 1):
        raise ValueError(f"Axis provided {axis} not supported by the input arrays.")

    arr_sum = arr1.sum(axis=axis) + arr2.sum(axis=axis)
    intersection = np.logical_and(arr1, arr2)
    # Count number of zero-elements in the denominator and report
    total_zeros = np.count_nonzero(arr_sum == 0)
    if total_zeros > 0:
        LGR.warning(
            f"{total_zeros} of {arr_sum.size} components have empty maps, resulting in Dice "
            "values of 0. "
            "Please check your component table for dice columns with 0-values."
        )

    numerator = 2.0 * intersection.sum(axis=axis)
    dsi = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, arr_sum, out=dsi, where=arr_sum != 0)

    return dsi


def andb(arrs):
    """
    Sum arrays in `arrs`.

    Parameters
    ----------
    arrs : :obj:`list`
        List of boolean or integer arrays to be summed

    Returns
    -------
    result : :obj:`numpy.ndarray`
        Integer array of summed `arrs`
    """
    # coerce to integer and ensure all arrays are the same shape
    arrs = [check_array(arr, dtype=int, ensure_2d=False, allow_nd=True) for arr in arrs]
    if not np.all([arr1.shape == arr2.shape for arr1 in arrs for arr2 in arrs]):
        raise ValueError("All input arrays must have same shape.")

    # sum across arrays
    result = np.sum(arrs, axis=0)

    return result


def get_spectrum(data: np.array, tr: float = 1.0, sample_mask=None):
    """
    Return the power spectrum and corresponding frequencies.

    Done when provided with a component time course and repitition time.
    Without censoring, this is the squared magnitude of the FFT. With censoring,
    it is a floating-mean Lomb-Scargle periodogram of the retained volumes at their
    original acquisition times (see :func:`lomb_scargle_power`).

    Parameters
    ----------
    data : (S, ) array_like
        A timeseries S, on which you would like to perform an fft.
        With censoring, either the full-length series (censored values are ignored)
        or the retained values only.
    tr : :obj:`float`
        Repetition time (TR) of the data
    sample_mask : (T,) array_like of bool or None, optional
        Volumes retained (True) or censored (False). If None or all True, the FFT
        is used. Default is None.
    """
    if sample_mask is not None:
        sample_mask = np.asarray(sample_mask, dtype=bool)

    if sample_mask is None or sample_mask.all():
        # adapted from @dangom
        power_spectrum = np.abs(np.fft.rfft(data)) ** 2
        freqs = np.fft.rfftfreq(len(data), tr)
        return power_spectrum, freqs

    power_spectrum, freqs = lomb_scargle_power(np.asarray(data)[:, None], tr, sample_mask)
    return power_spectrum[:, 0], freqs


def lomb_scargle_frequencies(n_vols, tr):
    """Return the frequency grid used for Lomb-Scargle periodograms.

    Parameters
    ----------
    n_vols : :obj:`int`
        Number of volumes in the full (uncensored) time series.
    tr : :obj:`float`
        Repetition time, in seconds.

    Returns
    -------
    freqs : (F,) :obj:`numpy.ndarray`
        Frequencies ``k / (n_vols * tr)`` for ``k = 1 .. n_vols // 2``. This is the
        FFT grid of the full series without the zero frequency, so it reaches the
        nominal Nyquist frequency for even ``n_vols``.
    """
    return np.arange(1, n_vols // 2 + 1) / (n_vols * tr)


def lomb_scargle_power(data, tr, sample_mask):
    """Compute floating-mean Lomb-Scargle periodograms of censored time series.

    Parameters
    ----------
    data : (T x C) or (R x C) array_like
        Time series in columns, either full length (``T`` rows; censored rows are
        ignored) or retained rows only (``R = sample_mask.sum()`` rows).
    tr : :obj:`float`
        Repetition time, in seconds.
    sample_mask : (T,) array_like of bool
        Volumes retained (True) or censored (False). Defines the acquisition times of
        the retained rows and the frequency grid.

    Returns
    -------
    power : (F x C) :obj:`numpy.ndarray`
        Unnormalized Lomb-Scargle power (``scipy.signal.lombscargle`` with
        ``normalize=False`` and ``floating_mean=True``). Columns with no variance
        have zero power.
    freqs : (F,) :obj:`numpy.ndarray`
        Frequencies in Hz, from :func:`lomb_scargle_frequencies`.

    Notes
    -----
    The periodogram is evaluated at the actual times of the retained volumes, so
    censored volumes are neither interpolated nor treated as contiguous. Its power is
    not on the same scale as an FFT power spectrum.
    """
    from scipy.signal import lombscargle

    sample_mask = np.asarray(sample_mask, dtype=bool)
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D (time x series), not {data.ndim}D")

    n_vols, n_retained = sample_mask.size, int(sample_mask.sum())
    if data.shape[0] == n_vols:
        data = data[sample_mask]
    elif data.shape[0] != n_retained:
        raise ValueError(
            f"data have {data.shape[0]} rows, but the sample mask has {n_vols} volumes "
            f"({n_retained} retained)."
        )

    if n_retained < 3:
        raise ValueError(
            f"At least 3 retained volumes are needed for a Lomb-Scargle periodogram, "
            f"not {n_retained}."
        )

    if tr is None or tr <= 0:
        raise ValueError(f"A positive repetition time is required, not {tr}.")

    times = np.flatnonzero(sample_mask) * float(tr)
    freqs = lomb_scargle_frequencies(n_vols, tr)
    power = np.zeros((freqs.size, data.shape[1]))
    for i_col in range(data.shape[1]):
        y = data[:, i_col]
        if not np.all(np.isfinite(y)):
            raise ValueError("Lomb-Scargle input contains non-finite values.")

        if np.ptp(y) == 0:
            continue

        power[:, i_col] = lombscargle(
            times,
            y,
            2 * np.pi * freqs,
            normalize=False,
            floating_mean=True,
        )

    return power, freqs


def threshold_map(img, min_cluster_size, threshold=None, binarize=True, sided="bi"):
    """
    Cluster-extent threshold and binarize image.

    Parameters
    ----------
    img : img_like or array_like
        Image object or 3D/4D array to be clustered.
        If 4D, the last dimension is treated as independent volumes, and clustering is
        performed separately for each 3D volume.
    min_cluster_size : int
        Minimum cluster size (in voxels)
    threshold : float or None or (V,) array_like, optional
        Cluster-defining threshold for img. If None (default), assume img is already
        thresholded. If float, the same threshold is used for all volumes. If array_like
        and img is 4D, it must have length equal to the number of volumes in the last
        dimension; each threshold is applied to the corresponding volume.
    binarize : bool, optional
        Default is True.
    sided : {'bi', 'two', 'one'}, optional
        How to apply thresholding. One-sided thresholds on the positive side.
        Two-sided thresholds positive and negative values together. Bi-sided
        thresholds positive and negative values separately. Default is 'bi'.

    Returns
    -------
    clust_thresholded : (M) :obj:`numpy.ndarray`
        Cluster-extent thresholded (and optionally binarized) map.
        If img is 4D, returns a 4D array with the same shape.
    """
    if not isinstance(img, np.ndarray):
        # Avoid `get_fdata()` here: it forces float64 and an eager copy.
        # `dataobj` preserves on-disk dtype and is typically cheaper.
        arr = np.asanyarray(img.dataobj)
    else:
        # Avoid copying; we don't mutate `arr` in-place.
        arr = np.asanyarray(img)

    # 4D support: apply 3D clustering independently per volume
    if arr.ndim == 4:
        n_vols = arr.shape[-1]
        if threshold is None or np.isscalar(threshold):
            thresholds = [threshold] * n_vols
        else:
            thresholds_arr = np.asarray(threshold)
            if thresholds_arr.ndim != 1 or thresholds_arr.shape[0] != n_vols:
                raise ValueError(
                    "If `img` is 4D and `threshold` is array_like, it must have shape "
                    f"({n_vols},). Got {thresholds_arr.shape}."
                )
            thresholds = thresholds_arr.tolist()

        out = np.zeros(arr.shape, dtype=bool if binarize else int)
        for i_vol in range(n_vols):
            out[..., i_vol] = threshold_map(
                arr[..., i_vol],
                min_cluster_size=min_cluster_size,
                threshold=thresholds[i_vol],
                binarize=binarize,
                sided=sided,
            )
        return out

    if arr.ndim != 3:
        raise ValueError(f"`img` must be 3D or 4D. Got array with shape {arr.shape}.")

    if binarize:
        clust_thresholded = np.zeros(arr.shape, bool)
    else:
        clust_thresholded = np.zeros(arr.shape, int)

    if sided == "two":
        test_arr = np.abs(arr)
    else:
        # Avoid copying; comparisons below don't mutate.
        test_arr = arr

    # Positive values (or absolute values) first
    if threshold is not None:
        thresh_arr = test_arr >= threshold
    else:
        thresh_arr = test_arr > 0

    # 6 connectivity
    struc = ndimage.generate_binary_structure(3, 1)
    labeled, _ = ndimage.label(thresh_arr, struc)
    unique, counts = np.unique(labeled, return_counts=True)
    clust_sizes = dict(zip(unique, counts))
    clust_sizes = {k: v for k, v in clust_sizes.items() if v >= min_cluster_size}
    for i_clust in clust_sizes.keys():
        if np.all(thresh_arr[labeled == i_clust] == 1):
            if binarize:
                clust_thresholded[labeled == i_clust] = True
            else:
                clust_thresholded[labeled == i_clust] = arr[labeled == i_clust]

    # Now negative values *if bi-sided*
    if sided == "bi":
        if threshold is not None:
            thresh_arr = test_arr <= (-1 * threshold)
        else:
            thresh_arr = test_arr < 0

        labeled, _ = ndimage.label(thresh_arr, struc)
        unique, counts = np.unique(labeled, return_counts=True)
        clust_sizes = dict(zip(unique, counts))
        clust_sizes = {k: v for k, v in clust_sizes.items() if v >= min_cluster_size}
        for i_clust in clust_sizes.keys():
            if np.all(thresh_arr[labeled == i_clust] == 1):
                if binarize:
                    clust_thresholded[labeled == i_clust] = True
                else:
                    clust_thresholded[labeled == i_clust] = arr[labeled == i_clust]

    return clust_thresholded


def get_legendre_dtrank(n_vols: int, tr: float) -> int:
    """Choose the number of Legendre polynomials for detrending from the scan duration.

    Parameters
    ----------
    n_vols : :obj:`int`
        The number of time points in the fMRI time series
    tr : :obj:`float`
        Repetition time, in seconds.

    Returns
    -------
    dtrank : :obj:`int`
        Number of Legendre polynomials, including the constant.

    Notes
    -----
    This follows AFNI's rule, in which the highest polynomial order is
    ``1 + floor(duration / 150)``, where duration is the length of the scan in seconds.
    The number of polynomials is one more than the highest order, because the constant
    is order 0.
    """
    if tr is None:
        raise ValueError(
            "The TR must be provided to choose the number of Legendre polynomials "
            "from the scan duration."
        )

    # Round because TRs are stored in headers with limited precision
    duration = round(float(n_vols * tr), 3)
    dtrank = 2 + int(duration // 150)
    if dtrank >= n_vols:
        raise ValueError(
            f"Detrending a {duration}-second scan requires {dtrank} polynomials, but there "
            f"are only {n_vols} volumes. Check that the TR ({tr}) is in seconds."
        )

    return dtrank


def create_legendre_polynomial_basis_set(n_vols: int, dtrank: int) -> npt.NDArray:
    """
    Create Legendre polynomial basis set for detrending time series.

    Parameters
    ----------
    n_vols : :obj:`int`
        The number of time points in the fMRI time series
    dtrank : :obj:`int`
        Number of Legendre polynomials, including the constant,
        so the highest polynomial order is ``dtrank - 1``.
        Use :func:`get_legendre_dtrank` to choose this from the scan duration.

    Returns
    -------
    legendre_arr : (T X R) :obj:`np.ndarray`
        A time by rank matrix of the first dtrank Legendre polynomials.
        These include:
        Order 0: y = 1
        Order 1: y = x
        Order 2: y = 0.5*(3*x^2 - 1)
        Order 3: y = 0.5*(5*x^3 - 3*x)
        Order 4: y = 0.125*(35*x^4 - 30*x^2 + 3)
        Order 5: y = 0.125*(63*x^5 - 70*x^3 + 15x)
    """
    bounds = np.linspace(-1, 1, n_vols)
    legendre_arr = np.column_stack([lpmv(0, vv, bounds) for vv in range(dtrank)])

    return legendre_arr


def get_detrend_order(detrend, n_vols, tr):
    """Resolve a requested detrending order into an integer.

    Parameters
    ----------
    detrend : :obj:`int`, "auto", or None
        Highest Legendre polynomial order to remove.
        "auto" uses AFNI's rule, ``1 + floor(duration / 150 s)``.
        None or 0 means no detrending beyond removing the mean.
    n_vols : :obj:`int`
        Number of volumes.
    tr : :obj:`float`
        Repetition time, in seconds.

    Returns
    -------
    order : :obj:`int`
        Highest Legendre polynomial order to remove. 0 means no detrending.
    """
    if detrend is None:
        return 0

    if detrend == "auto":
        return get_legendre_dtrank(n_vols, tr) - 1

    order = int(detrend)
    if order < 0:
        raise ValueError(f"Detrending order must be non-negative, not {order}.")

    return order


def detrend_legendre(data, order, sample_mask=None):
    """Remove Legendre polynomial trends from time series, keeping each series' mean.

    Polynomials of orders 0 through ``order`` are fit jointly to each time series,
    the fitted values are subtracted, and the series' mean is added back.
    The result, minus its mean, is orthogonal to every polynomial in the basis,
    so any time series built as a linear combination of the detrended rows
    (for example, PCA or ICA component time series) is orthogonal to the basis as well.

    Parameters
    ----------
    data : (S x T) array_like
        Time series, with time in the last dimension.
        With ``sample_mask``, the retained volumes only.
    order : :obj:`int`
        Highest Legendre polynomial order to remove. Must be at least 1.
    sample_mask : (T_full,) array_like of bool or None, optional
        Temporal censoring mask (True = retained) over the full time series.
        The polynomials span every volume, so they keep their shape over time,
        but they are fit to the retained volumes only. Default is None.

    Returns
    -------
    detrended : (S x T) :obj:`numpy.ndarray`
        Detrended time series, with the original means.
    basis : (T_full x order + 1) :obj:`numpy.ndarray`
        The Legendre polynomial basis, including the constant term, for every volume.
    """
    if order < 1:
        raise ValueError(f"Detrending order must be at least 1, not {order}.")

    data = np.asarray(data, dtype=float)
    n_vols = data.shape[-1]
    if sample_mask is None:
        sample_mask = np.ones(n_vols, dtype=bool)

    sample_mask = np.asarray(sample_mask, dtype=bool)
    if sample_mask.sum() != n_vols:
        raise ValueError(
            f"The sample mask retains {sample_mask.sum()} volumes, but the data have {n_vols}."
        )

    if n_vols <= order + 1:
        raise ValueError(
            f"Cannot remove Legendre polynomials up to order {order} from "
            f"{n_vols} time points."
        )

    basis = create_legendre_polynomial_basis_set(sample_mask.size, dtrank=order + 1)
    retained_basis = basis[sample_mask]
    betas = np.linalg.lstsq(retained_basis, data.T, rcond=None)[0]
    detrended = data - np.dot(retained_basis, betas).T
    detrended += data.mean(axis=-1, keepdims=True)

    return detrended, basis


def cross_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation between each column of a and each column of b.

    Parameters
    ----------
    a : (T x M) array_like
        First set of variables.
    b : (T x N) array_like
        Second set of variables.

    Returns
    -------
    corr : (M x N) array_like
        Correlation matrix where entry (i, j) is the Pearson r between a[:, i] and b[:, j].
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    full = np.corrcoef(a.T, b.T)
    return full[: a.shape[1], a.shape[1] :]


def check_t2s_values(t2s_map):
    """Check and convert T2* map values to seconds.

    This function checks if a precalculated T2* map is in seconds (expected
    per BIDS convention) or milliseconds. Typical brain T2* values at 3T are
    approximately 0.015-0.070 seconds (15-70 ms).

    Parameters
    ----------
    t2s_map : array_like
        T2* map values to check. Expected to be in seconds per BIDS convention.

    Returns
    -------
    array_like
        T2* map values in seconds for internal use.

    Raises
    ------
    ValueError
        If T2* values appear to be in unexpected units.

    Notes
    -----
    The heuristic used is:

    - If median non-zero T2* < 1: values are assumed to be in seconds (correct
      per BIDS), returned as-is
    - If median non-zero T2* >= 1 and < 1000: values are assumed to be in
      milliseconds, a deprecation warning is logged, and values are converted
      to seconds
    - If median non-zero T2* >= 1000: values are considered invalid

    This function is designed to handle the common case where users provide
    T2* maps in milliseconds rather than seconds, which can cause severely
    biased optimal combination weighting.
    """
    t2s_map = np.asarray(t2s_map)

    # Get non-zero values for checking
    nonzero_mask = t2s_map != 0
    if not np.any(nonzero_mask):
        LGR.warning("T2* map contains only zeros.")
        return t2s_map

    nonzero_values = t2s_map[nonzero_mask]

    # Check for negative values
    if np.any(nonzero_values < 0):
        LGR.warning(
            "T2* map contains negative values. These will be set to zero during processing."
        )

    # Use median of positive values for unit detection
    positive_values = nonzero_values[nonzero_values > 0]
    if len(positive_values) == 0:
        LGR.warning("T2* map contains no positive values.")
        return t2s_map

    median_t2s = np.median(positive_values)

    # Typical T2* values at 3T: 0.015-0.070 seconds (15-70 ms)
    # At 1.5T values can be higher (~0.08-0.1 s), at 7T lower (~0.01-0.03 s)
    # Use 1 second as threshold - brain T2* should never be >= 1 second
    if median_t2s < 1:
        # Values appear to be in seconds (expected per BIDS) - return as-is
        LGR.debug(f"T2* map values appear to be in seconds (median={median_t2s:.4f}s).")
        return t2s_map
    elif median_t2s < 1000:
        # Values appear to be in milliseconds - convert to seconds
        LGR.warning(
            f"T2* map median value is {median_t2s:.2f}, which suggests values are in "
            "milliseconds rather than seconds. Per BIDS convention, T2* maps should be "
            "in seconds. Converting to seconds. Support for millisecond T2* values is "
            "deprecated and will be removed in a future version."
        )
        return t2s_map / 1000.0
    else:
        # Values are unexpectedly large
        raise ValueError(
            f"T2* map median value is {median_t2s:.2f}, which is outside the expected range. "
            "T2* maps should be in seconds (typical values: 0.01-0.1s per BIDS convention) "
            "or milliseconds (typical values: 10-100ms). Please check your T2* map units."
        )


def setup_loggers(logname=None, repname=None, quiet=False, debug=False):
    """Set up loggers for tedana.

    Parameters
    ----------
    logname : str, optional
        Name of log file, by default None
    repname : str, optional
        Name of report file, by default None
    quiet : bool, optional
        Whether to suppress logging to console, by default False
    debug : bool, optional
        Whether to set logging level to debug, by default False
    """
    # Set up the general logger
    log_formatter = logging.Formatter(
        "%(asctime)s\t%(module)s.%(funcName)-12s\t%(levelname)-8s\t%(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    stream_formatter = logging.Formatter(
        "%(levelname)-8s %(module)s:%(funcName)s:%(lineno)d %(message)s"
    )
    # set up general logging file and open it for writing
    if logname:
        log_handler = logging.FileHandler(logname)
        log_handler.setFormatter(log_formatter)
        LGR.addHandler(log_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(stream_formatter)
    LGR.addHandler(stream_handler)

    if quiet:
        LGR.setLevel(logging.WARNING)
    elif debug:
        LGR.setLevel(logging.DEBUG)
    else:
        LGR.setLevel(logging.INFO)

    # Loggers for report and references
    text_formatter = logging.Formatter("%(message)s")
    if repname:
        rep_handler = logging.FileHandler(repname)
        rep_handler.setFormatter(text_formatter)
        RepLGR.setLevel(logging.INFO)
        RepLGR.addHandler(rep_handler)
        RepLGR.propagate = False


def teardown_loggers():
    """Close loggers."""
    for local_logger in (RepLGR, LGR):
        for handler in local_logger.handlers[:]:
            handler.close()
            local_logger.removeHandler(handler)


def get_resource_path():
    """Return the path to general resources, terminated with separator.

    Resources are kept outside package folder in "datasets".
    Based on function by Yaroslav Halchenko used in Neurosynth Python package.
    """
    return op.abspath(op.join(op.dirname(__file__), "resources") + op.sep)


def get_system_version_info():
    """
    Return information about the system tedana is being run on.

    Returns
    -------
    dict
        Info about system where tedana is run on and
        and python and python library versioning info for key
        modules used by tedana.
    """
    system_info = platform.uname()

    python_libraries = {
        "bokeh": bokeh_version,
        "matplotlib": matplotlib_version,
        "mapca": mapca_version,
        "nibabel": nibabel_version,
        "nilearn": nilearn_version,
        "numpy": numpy_version,
        "pandas": pandas_version,
        "robustica": robustica_version,
        "scikit-learn": sklearn_version,
        "scipy": scipy_version,
        "threadpoolctl": threadpoolctl_version,
        "tqdm": tqdm_version,
    }

    return {
        "System": system_info.system,
        "Node": system_info.node,
        "Release": system_info.release,
        "Version": system_info.version,
        "Machine": system_info.machine,
        "Processor": system_info.processor,
        "Python": sys.version,
        "Python_Libraries": python_libraries,
    }


def check_te_values(te_values):
    """Check and convert TE values to seconds for internal use.

    This function checks if TE values are provided in seconds (preferred per
    BIDS convention) or milliseconds. Echo times are returned in seconds
    for internal processing.

    Parameters
    ----------
    te_values : list
        TE values to check. Per BIDS convention, these should be in seconds.

    Returns
    -------
    list
        TE values in seconds for internal use.

    Raises
    ------
    ValueError
        If TE values are not positive, appear to be in unexpected units, or are
        not in ascending order.

    Notes
    -----
    The heuristic used is:

    - If all TE values are between 0 and 1: values are assumed to be in seconds
      (correct per BIDS), returned as-is
    - If all TE values are >= 1: values are assumed to be in milliseconds, a
      deprecation warning is logged, and values are converted to seconds
    - Mixed values or negative values raise an error
    - TE values must be in ascending order, matching the echo order of the
      input data files
    """
    te_values = np.array(te_values)
    if all((te_values > 0) & (te_values < 1)):
        # Values appear to be in seconds (expected per BIDS) - return as-is
        LGR.debug("TE values appear to be in seconds.")
        checked_te_values = te_values.tolist()
    elif all(te_values >= 1):
        # Values appear to be in milliseconds (deprecated) - convert to seconds
        LGR.warning(
            "TE values appear to be in milliseconds. Per BIDS convention, echo times should "
            "be provided in seconds. Support for millisecond TE values is deprecated and will "
            "be removed in a future version. Please provide TE values in seconds."
        )
        checked_te_values = (te_values / 1000).tolist()
    else:
        raise ValueError(
            "TE values must be positive and either all in seconds (values < 1, preferred per "
            "BIDS convention) or all in milliseconds (values >= 1, deprecated)."
        )

    if not np.all(np.diff(te_values) > 0):
        raise ValueError(
            "TE values must be in ascending order, matching the order of the input data files."
        )

    return checked_te_values


def log_newsletter_info():
    """Log information about the tedana newsletter."""
    # Add log encouraging users to subscribe to the tedana newsletter
    LGR.info(
        "Don't forget to subscribe to the tedana newsletter for updates! "
        "This is a very low volume email list."
    )
    LGR.info("https://groups.google.com/g/tedana-newsletter")


def parse_volume_indices(indices_str):
    """Parse volume indices string into a list of integers.

    As in Python lists, ranges are start-inclusive and end-exclusive
    (for example, '0:5' includes the first [0] through fifth [4] timepoints).

    Supports:
    - None or an empty string: []
    - Individual indices: '0,5,10'
    - Ranges: '0:5'
    - Mixed: '0,5:10,15,20:25'

    Does not support:
    - Negative indices: '-1,-2,-3'
    - Open-ended ranges: '0:' or ':5'
    - Ranges with step size: '0:5:2' or '::2'
    - Empty or reversed ranges: '4:4' or '5:3'
    - Empty entries: '0,,5' or '0,5,'

    Parameters
    ----------
    indices_str : str or None
        Comma-separated string of indices and ranges

    Returns
    -------
    list of int
        Sorted list of unique volume indices
    """
    if indices_str is None or not indices_str.strip():
        return []

    def _parse_index(token):
        token = token.strip()
        try:
            index = int(token)
        except ValueError:
            raise ValueError(
                f"Invalid volume indices string ({indices_str}). '{token}' is not an integer."
            ) from None

        if index < 0:
            raise ValueError(
                f"Invalid volume indices string ({indices_str}). "
                "Negative indices are not supported."
            )

        return index

    indices = set()
    for item in indices_str.split(","):
        item = item.strip()
        if item == "":
            raise ValueError(
                f"Invalid volume indices string ({indices_str}). "
                "Empty entries (e.g., from repeated or trailing commas) are not supported."
            )

        if ":" in item:
            # Handle range
            parts = item.split(":")
            if len(parts) > 2:
                raise ValueError(
                    f"Invalid volume indices string ({indices_str}). "
                    "Step sizes are not supported."
                )
            elif parts[0].strip() == "" or parts[1].strip() == "":
                raise ValueError(
                    f"Invalid volume indices string ({indices_str}). "
                    "Open-ended ranges are not supported."
                )

            start, end = _parse_index(parts[0]), _parse_index(parts[1])
            if end <= start:
                raise ValueError(
                    f"Invalid volume indices string ({indices_str}). "
                    f"Range '{item}' is empty; the end of a range must be greater than its start."
                )

            # Range is end-exclusive (like Python lists)
            indices.update(range(start, end))
        else:
            indices.add(_parse_index(item))

    return sorted(indices)


def get_sample_mask(n_input_vols, dummy_scans=0, exclude=None):
    """Build the temporal sample mask from dummy scans and excluded volumes.

    Parameters
    ----------
    n_input_vols : :obj:`int`
        Number of volumes in the input data, *before* dummy scans are removed.
    dummy_scans : :obj:`int`, optional
        Number of dummy scans removed from the beginning of the data. Default is 0.
    exclude : :obj:`str` or None, optional
        Volume indices to censor, in the format accepted by :func:`parse_volume_indices`.
        Indices refer to the input volumes, *before* dummy scans are removed.
        Indices that fall within the dummy scans are ignored, with a warning.
        Default is None (no censoring).

    Returns
    -------
    sample_mask : (T,) :obj:`numpy.ndarray` of bool
        Mask over the post-dummy volumes (``T = n_input_vols - dummy_scans``).
        True means the volume is retained for estimation; False means it is censored.

    Notes
    -----
    Post-dummy volume ``i`` corresponds to input volume ``i + dummy_scans``.
    """
    if n_input_vols < 1:
        raise ValueError(f"The data must have at least one volume, not {n_input_vols}.")

    if not 0 <= dummy_scans < n_input_vols:
        raise ValueError(
            f"The number of dummy scans ({dummy_scans}) must be non-negative and less than "
            f"the number of volumes in the data ({n_input_vols})."
        )

    n_vols = n_input_vols - dummy_scans
    sample_mask = np.ones(n_vols, dtype=bool)

    exclude_idx = np.array(parse_volume_indices(exclude), dtype=int)
    if exclude_idx.size == 0:
        return sample_mask

    out_of_bounds = exclude_idx[exclude_idx >= n_input_vols]
    if out_of_bounds.size > 0:
        raise ValueError(
            f"Exclude indices {out_of_bounds.tolist()} are out of bounds. "
            f"Indices refer to the input volumes (before dummy scans are removed), "
            f"so they must be between 0 and {n_input_vols - 1}."
        )

    in_dummies = exclude_idx[exclude_idx < dummy_scans]
    if in_dummies.size > 0:
        LGR.warning(
            f"Exclude indices {in_dummies.tolist()} fall within the {dummy_scans} dummy "
            "scan(s), which are already removed, so they will be ignored."
        )

    censored = exclude_idx[exclude_idx >= dummy_scans] - dummy_scans
    if censored.size == 0:
        LGR.warning(
            f"All exclude indices overlap with dummy scans ({dummy_scans}), "
            "so no volumes will be censored."
        )
        return sample_mask

    sample_mask[censored] = False
    if not sample_mask.any():
        raise ValueError(
            "All volumes remaining after dummy scan removal are excluded. "
            "At least one volume must be retained."
        )

    return sample_mask


def setup_censoring(ref_img, dummy_scans=0, exclude=None):
    """Build the sample mask and the volume selections that the workflows need for censoring.

    Parameters
    ----------
    ref_img : :obj:`nibabel.spatialimages.SpatialImage`
        Reference image for the input data, *before* dummy scans are removed.
        Its number of volumes (1 for a 3D image) is the number of input volumes.
    dummy_scans : :obj:`int`, optional
        Number of dummy scans removed from the beginning of the data. Default is 0.
    exclude : :obj:`str` or None, optional
        Volume indices to censor, in the format accepted by :func:`parse_volume_indices`.
        Indices refer to the input volumes, *before* dummy scans are removed.
        Default is None (no censoring).

    Returns
    -------
    sample_mask : (T,) :obj:`numpy.ndarray` of bool
        Mask over the post-dummy volumes, where True means retained.
        See :func:`get_sample_mask`.
    retained_input_vols : :obj:`numpy.ndarray` of int or None
        Indices of the retained volumes in the input data (i.e., counting dummy scans),
        for building the initial mask from retained volumes only.
        None if no volume is censored.
    fit_sample_mask : (T,) :obj:`numpy.ndarray` of bool or None
        ``sample_mask`` if any volume is censored, otherwise None.
        Functions that fit models take this, so runs without censoring are unchanged.
    """
    n_input_vols = ref_img.shape[3] if ref_img.ndim == 4 else 1
    sample_mask = get_sample_mask(n_input_vols, dummy_scans=dummy_scans, exclude=exclude)
    if sample_mask.all():
        return sample_mask, None, None

    retained_input_vols = np.flatnonzero(sample_mask) + dummy_scans
    return sample_mask, retained_input_vols, sample_mask


def get_tr_seconds(img):
    """Return an image's repetition time in seconds, using the header's time units.

    Parameters
    ----------
    img : :obj:`nibabel.spatialimages.SpatialImage`
        A 4D image.

    Returns
    -------
    tr : :obj:`float` or None
        Repetition time in seconds, or None if the image is not 4D or the header's TR
        is not positive. Millisecond and microsecond time units are converted to
        seconds; seconds and unknown units are used as is.
    """
    if img.ndim != 4:
        return None

    tr = float(img.header.get_zooms()[3])
    if tr <= 0:
        return None

    time_unit = None
    if hasattr(img.header, "get_xyzt_units"):
        time_unit = img.header.get_xyzt_units()[1]

    if time_unit == "msec":
        tr /= 1000.0
    elif time_unit == "usec":
        tr /= 1_000_000.0

    return tr


def _longest_run(values):
    """Return the length of the longest run of True values in a 1D boolean array."""
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)

    return longest


def select_data(data, mask, sample_mask=None):
    """Select voxels and retained volumes with a single copy of the data.

    Indexing the voxels and the volumes separately would make an intermediate copy.

    Parameters
    ----------
    data : (Mb [x E] x T) :obj:`numpy.ndarray`
        Data array, where `Mb` is samples in base mask, `E` is echos, and `T` is time.
    mask : (Mb,) :obj:`numpy.ndarray` of bool
        Voxels to select.
    sample_mask : (T,) :obj:`numpy.ndarray` of bool or None, optional
        Volumes to select. If None, all volumes are selected. Default is None.

    Returns
    -------
    (M [x E] x R) :obj:`numpy.ndarray`
        A copy of the selected data, where `M` is selected voxels and `R` is selected
        volumes.
    """
    mask = np.asarray(mask, dtype=bool)
    if sample_mask is None:
        return data[mask, ...]

    sample_mask = np.asarray(sample_mask, dtype=bool)
    if data.ndim == 2:
        return data[np.ix_(mask, sample_mask)]

    return data[np.ix_(mask, np.arange(data.shape[1]), sample_mask)]


def make_censoring_table(sample_mask, dummy_scans=0, tr=None):
    """Build the per-volume censoring table.

    Parameters
    ----------
    sample_mask : (T,) array_like of bool
        Mask over the post-dummy volumes, where True means retained.
    dummy_scans : :obj:`int`, optional
        Number of dummy scans removed from the beginning of the data. Default is 0.
    tr : :obj:`float` or None, optional
        Repetition time, in seconds. If None, the ``time`` column is all missing.

    Returns
    -------
    censoring_table : :obj:`pandas.DataFrame`
        Table with one row per post-dummy volume and the columns
        ``volume_index`` (0-based, post-dummy), ``original_volume_index``
        (0-based, input volume), ``time`` (seconds from the first post-dummy volume),
        and ``sample_mask`` (1 = retained, 0 = censored).
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    volume_index = np.arange(sample_mask.size)
    if tr is None:
        time = np.full(sample_mask.size, np.nan)
    else:
        time = volume_index * float(tr)

    return pd.DataFrame(
        {
            "volume_index": volume_index,
            "original_volume_index": volume_index + dummy_scans,
            "time": time,
            "sample_mask": sample_mask.astype(int),
        }
    )


def make_censoring_regressors(sample_mask):
    """Build one-hot regressors for the censored volumes.

    Parameters
    ----------
    sample_mask : (T,) array_like of bool
        Mask over the post-dummy volumes, where True means retained.

    Returns
    -------
    regressors : :obj:`pandas.DataFrame`
        Table with one row per post-dummy volume and one column per censored volume,
        named ``censored_volume_00``, ``censored_volume_01``, etc., in temporal order.
        Each column is 1 at its censored volume and 0 elsewhere.
        There are no columns if no volume is censored.

    Notes
    -----
    Including all of these regressors in a linear model gives the same estimates for the
    other regressors as dropping the censored volumes.
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    censored_idx = np.flatnonzero(~sample_mask)
    width = max(2, len(str(censored_idx.size - 1)))
    return pd.DataFrame(
        np.eye(sample_mask.size, dtype=int)[:, censored_idx],
        columns=[f"censored_volume_{i:0{width}d}" for i in range(censored_idx.size)],
    )


def get_censoring_metadata(sample_mask, dummy_scans=0, exclude=None):
    """Build the JSON sidecar for the censoring table.

    Parameters
    ----------
    sample_mask : (T,) array_like of bool
        Mask over the post-dummy volumes, where True means retained.
    dummy_scans : :obj:`int`, optional
        Number of dummy scans removed from the beginning of the data. Default is 0.
    exclude : :obj:`str` or None, optional
        The volume indices string the user provided.

    Returns
    -------
    metadata : :obj:`dict`
        Column descriptions and a summary of the censoring.
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    n_vols = sample_mask.size
    n_censored = int((~sample_mask).sum())
    return {
        "volume_index": {
            "LongName": "Volume index",
            "Description": "0-based index of the volume after dummy scans are removed.",
        },
        "original_volume_index": {
            "LongName": "Original volume index",
            "Description": "0-based index of the volume in the input data.",
        },
        "time": {
            "LongName": "Volume onset time",
            "Description": (
                "Time of the volume relative to the first volume after dummy scans "
                "are removed (volume_index multiplied by the repetition time)."
            ),
            "Units": "s",
        },
        "sample_mask": {
            "LongName": "Sample mask",
            "Description": (
                "Whether the volume was retained for estimation (1) or censored (0). "
                "Censored volumes are excluded from all model fitting, but remain in "
                "the output time series to keep the original time axis. "
                "They must still be excluded from downstream analyses."
            ),
            "Levels": {"1": "retained", "0": "censored"},
        },
        "ExcludeInput": exclude,
        "DummyScans": int(dummy_scans),
        "NumberOfVolumes": int(n_vols),
        "NumberOfRetainedVolumes": int(n_vols - n_censored),
        "NumberOfCensoredVolumes": n_censored,
        "CensoredFraction": n_censored / n_vols,
        "LongestCensoredRun": _longest_run(~sample_mask),
    }


def _is_adaptive_mask(mask_data):
    """Determine whether mask data look like an adaptive mask.

    Parameters
    ----------
    mask_data : numpy.ndarray
        Data from a user-provided mask image.

    Returns
    -------
    bool
        True if the positive values in the mask are all integers and at least one is
        greater than 1.
    """
    in_mask_vals = mask_data[mask_data > 0]
    if in_mask_vals.size == 0 or not np.all(np.isfinite(in_mask_vals)):
        return False

    return bool(np.all(in_mask_vals == np.round(in_mask_vals)) and in_mask_vals.max() > 1)


def load_mask(ref_img, mask=None, t2smap=None, n_echos=None, volumes=None):
    """Load mask from user-defined mask or T2* map.

    Parameters
    ----------
    ref_img : nibabel.Nifti1Image
    mask : str or None
        Path to a mask file.
        If the mask contains integer values greater than 1, it is treated as an adaptive mask
        (e.g., one generated by a previous run of tedana), where each voxel's value is the
        number of echoes with good signal.
        Otherwise, it is binarized, with positive values indicating voxels in the mask.
    t2smap : str or None
        Path to T2* map file
    n_echos : int or None, optional
        Number of echoes in the data. Used to validate adaptive masks. Default is None.
    volumes : array_like of int or None, optional
        Indices of the ``ref_img`` volumes to use when the mask is computed with
        ``compute_epi_mask`` (i.e., when neither ``mask`` nor ``t2smap`` is provided).
        Used to keep censored volumes out of the mask. Ignored for 3D ``ref_img``.
        If None, all volumes are used. Default is None.

    Returns
    -------
    mask_img : nibabel.Nifti1Image
        Binary mask image
    t2s : numpy.ndarray or None
        Masked T2* map data in seconds, or None if no T2* map was provided.
    adaptive_mask : numpy.ndarray or None
        Masked adaptive mask values, with one integer value per voxel in ``mask_img``,
        or None if ``mask`` was not an adaptive mask.
    """
    import nibabel as nb
    from nilearn.masking import apply_mask, compute_epi_mask

    from tedana import io

    t2s = None
    adaptive_mask_data = None
    if mask:
        # Load and convert user-defined mask to NIfTI1 (e.g., AFNI format)
        user_mask_img = io._convert_to_nifti1(nb.load(mask), max_dim=3)
        user_mask_data = user_mask_img.get_fdata()
        if _is_adaptive_mask(user_mask_data):
            max_val = int(user_mask_data.max())
            if n_echos is not None and max_val > n_echos:
                raise ValueError(
                    f"The mask file ({mask}) appears to be an adaptive mask, "
                    f"but its maximum value ({max_val}) is greater than "
                    f"the number of echoes ({n_echos})."
                )

            LGR.info(
                "User-defined mask contains integer values greater than 1. "
                "Treating it as an adaptive mask."
            )
            adaptive_mask_data = np.where(user_mask_data > 0, user_mask_data, 0).astype(np.int16)

    if mask and not t2smap:
        # TODO: add affine check
        LGR.info("Using user-defined mask")
        RepLGR.info("A user-defined mask was applied to the data.")
        # Convert mask to binary (assuming non-zero values indicate mask inclusion)
        mask = user_mask_data > 0
        mask_img = nb.Nifti1Image(mask, user_mask_img.affine, user_mask_img.header)
    elif t2smap and not mask:
        LGR.info("Assuming user-defined T2* map is masked and using it to generate mask")
        t2s_img = io._convert_to_nifti1(nb.load(t2smap), max_dim=3)
        t2s_loaded = t2s_img.get_fdata()
        mask = (t2s_loaded != 0).astype(np.uint8)
        mask_img = nb.Nifti1Image(mask, ref_img.affine)
        t2s = apply_mask(t2s_img, mask_img)
        t2s = check_t2s_values(t2s)
    elif t2smap and mask:
        LGR.info("Combining user-defined mask and T2* map to generate mask")
        t2s_img = io._convert_to_nifti1(nb.load(t2smap), max_dim=3)
        t2s_loaded = t2s_img.get_fdata()
        # Convert mask to binary (assuming non-zero values indicate mask inclusion)
        mask = user_mask_data > 0
        mask[t2s_loaded == 0] = 0  # reduce mask based on T2* map
        mask_img = nb.Nifti1Image(mask, user_mask_img.affine, user_mask_img.header)
        t2s = apply_mask(t2s_img, mask_img)
        t2s = check_t2s_values(t2s)
    else:
        LGR.warning(
            "Computing EPI mask from first echo using nilearn's compute_epi_mask function. "
            "Most external pipelines include more reliable masking functions. "
            "It is strongly recommended to provide an external mask, "
            "and to visually confirm that mask accurately conforms to data boundaries."
        )
        epi_img = ref_img
        if volumes is not None and ref_img.ndim == 4:
            from nilearn.image import index_img

            epi_img = index_img(ref_img, np.asarray(volumes, dtype=int))

        mask_img = compute_epi_mask(epi_img)
        RepLGR.info(
            "An initial mask was generated from the first echo using "
            "nilearn's compute_epi_mask function."
        )

    adaptive_mask = None
    if adaptive_mask_data is not None:
        adaptive_mask_img = nb.Nifti1Image(adaptive_mask_data, mask_img.affine)
        adaptive_mask = apply_mask(adaptive_mask_img, mask_img).astype(int)

    return mask_img, t2s, adaptive_mask


def _nn_replace(data, failures, phys_coords):
    """Replace failing entries with nearest non-failing neighbor values (in-place).

    Parameters
    ----------
    data : (M,) :obj:`numpy.ndarray`
        Values to potentially replace, modified in-place.
    failures : (M,) :obj:`numpy.ndarray` of bool
        True where values should be replaced.
    phys_coords : (M, 3) :obj:`numpy.ndarray`
        Physical coordinates in mm for each voxel.
    """
    if not failures.any():
        return
    good = ~failures
    if not good.any():
        LGR.warning(
            "All voxels failed the monoexponential fit; cannot interpolate missing values."
        )
        return
    tree = KDTree(phys_coords[good])
    _, idx = tree.query(phys_coords[failures])
    data[failures] = data[good][idx]


def mask_to_phys_coords(img, mask):
    """Compute physical (mm) coordinates for voxels selected by a boolean mask.

    Parameters
    ----------
    img : :obj:`nibabel.nifti1.Nifti1Image`
        Image whose affine converts voxel indices to mm coordinates.
    mask : (S,) :obj:`numpy.ndarray` of bool
        Boolean mask over all brain voxels; True selects voxels to include.

    Returns
    -------
    phys_coords : (M, 3) :obj:`numpy.ndarray`
        Physical coordinates in mm for each of the M True voxels in ``mask``.
    """
    brain_mask = img.get_fdata().astype(bool)
    brain_coords = np.argwhere(brain_mask)  # (S, 3)
    voxel_coords = brain_coords[mask]  # (M, 3)
    return apply_affine(img.affine, voxel_coords)  # (M, 3) in mm


def interpolate_masked_values(data, failures, img, mask, phys_coords=None):
    """Replace failing voxels with nearest-neighbor values from non-failing voxels.

    Parameters
    ----------
    data : (M,) or (M, T) :obj:`numpy.ndarray`
        T2* or S0 values for masked voxels, where M is the number of True
        values in ``mask``.
    failures : (M,) or (M, T) :obj:`numpy.ndarray` of bool
        True where the curvefit failed for the corresponding voxel
        (and timepoint for 2D input).
    img : :obj:`nibabel.nifti1.Nifti1Image`
        Brain mask image. Its data determines which voxels are in the brain
        mask and its affine converts voxel indices to physical (mm) coordinates.
        Ignored when ``phys_coords`` is provided.
    mask : (S,) :obj:`numpy.ndarray` of bool
        Denoising mask (``mask_denoise``), where S is the number of brain
        voxels in ``img`` and M is the number of True values in this array.
        Ignored when ``phys_coords`` is provided.
    phys_coords : (M, 3) :obj:`numpy.ndarray`, optional
        Pre-computed physical coordinates for the M masked voxels (e.g. from a
        previous call or from :func:`mask_to_phys_coords`).  When supplied,
        the ``img``/``mask`` coordinate computation is skipped, avoiding
        redundant work when interpolating multiple arrays with the same mask.

    Returns
    -------
    result : (M,) or (M, T) :obj:`numpy.ndarray`
        Copy of ``data`` with failing voxels replaced by the value of the
        nearest non-failing voxel in physical space.

    Raises
    ------
    ValueError
        If ``failures.shape`` does not match ``data.shape``, or if
        ``mask.sum()`` does not equal ``data.shape[0]`` (when ``phys_coords``
        is not provided).
    """
    if failures.shape != data.shape:
        raise ValueError(
            f"failures shape {failures.shape} does not match data shape {data.shape}."
        )
    if phys_coords is None:
        if mask.sum() != data.shape[0]:
            raise ValueError(
                f"mask has {int(mask.sum())} True values but data has {data.shape[0]} rows."
            )
        phys_coords = mask_to_phys_coords(img, mask)

    result = data.copy()
    if failures.ndim == 1:
        _nn_replace(result, failures, phys_coords)
    else:
        for t in range(failures.shape[1]):
            _nn_replace(result[:, t], failures[:, t], phys_coords)
    return result
