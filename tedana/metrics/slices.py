"""Metrics of slice-acquisition structure in component maps."""

import json
import logging
import os.path as op
from typing import Dict, List, Tuple, Union

import nibabel as nb
import numpy as np
import numpy.typing as npt
from scipy import stats

LGR = logging.getLogger("GENERAL")

SLICE_AXES = {"i": 0, "j": 1, "k": 2}


def group_slice_times(slice_times: npt.ArrayLike, tolerance: float = 1e-3) -> npt.NDArray:
    """Assign slices acquired at the same time to the same acquisition group.

    Parameters
    ----------
    slice_times : (S,) array_like
        Acquisition time of each slice, in seconds.
    tolerance : float, optional
        Slices whose acquisition times differ by less than this many seconds are
        assigned to the same group. Default is 1 ms.

    Returns
    -------
    groups : (S,) numpy.ndarray of int
        Acquisition-group label for each slice, numbered in order of acquisition.
    """
    slice_times = np.asarray(slice_times, dtype=float)
    order = np.argsort(slice_times, kind="stable")
    new_group = np.r_[False, np.diff(slice_times[order]) >= tolerance]
    groups = np.empty(slice_times.size, dtype=int)
    groups[order] = np.cumsum(new_group)
    return groups


def load_slice_info(
    *,
    slice_timing: Union[str, List[float], npt.NDArray],
    n_slices_by_axis: Tuple[int, int, int],
    tr: float,
    slice_time_reference: Union[float, None] = None,
) -> Dict:
    """Determine slice-acquisition groups from slice timing information.

    Parameters
    ----------
    slice_timing : str or array_like
        Either a path to a BIDS JSON sidecar (optionally as a one-element list)
        or the slice acquisition times in seconds.
        From a sidecar, ``SliceTiming`` and ``SliceEncodingDirection`` (default ``"k"``) are used.
        If the sidecar has no ``SliceTiming``, but has ``MultibandAccelerationFactor``,
        slices whose indices are equal modulo ``n_slices / MultibandAccelerationFactor``
        are treated as one acquisition group.
        Slice times given as values are assumed to follow the third (``k``) axis.
    n_slices_by_axis : tuple of int
        The spatial dimensions of the data.
    tr : float
        Repetition time, in seconds.
    slice_time_reference : float or None, optional
        If slice-timing correction was applied to the data, the time (in seconds) to which slices
        were shifted (e.g., fMRIPrep's ``StartTime``). This enables the STC transfer
        term in :func:`calculate_slice_group_structure`. Default is None.

    Returns
    -------
    slice_info : dict
        Dictionary with the keys "axis" (the slice axis), "groups" (the acquisition group of each
        slice), and "shifts" (the slice-timing correction shift of each slice, in volumes,
        or None).
    """
    direction = "k"
    multiband_factor = None
    if (
        isinstance(slice_timing, (list, tuple))
        and len(slice_timing) == 1
        and isinstance(slice_timing[0], str)
        and slice_timing[0].endswith(".json")
    ):
        slice_timing = slice_timing[0]

    if isinstance(slice_timing, str):
        if not op.isfile(slice_timing):
            raise ValueError(f"Slice timing file does not exist: {slice_timing}")

        with open(slice_timing) as fobj:
            metadata = json.load(fobj)

        direction = metadata.get("SliceEncodingDirection", "k")
        multiband_factor = metadata.get("MultibandAccelerationFactor")
        slice_times = metadata.get("SliceTiming")
        if slice_times is None and multiband_factor is None:
            raise ValueError(
                f"{slice_timing} has neither 'SliceTiming' nor 'MultibandAccelerationFactor'.",
            )
    else:
        slice_times = slice_timing

    if direction.rstrip("-") not in SLICE_AXES:
        raise ValueError(f"Unsupported SliceEncodingDirection: {direction}")

    axis = SLICE_AXES[direction.rstrip("-")]
    n_slices = n_slices_by_axis[axis]
    shifts = None
    if slice_times is not None:
        slice_times = np.asarray(slice_times, dtype=float)
        if slice_times.size != n_slices:
            raise ValueError(
                f"Number of slice times ({slice_times.size}) does not match the number of "
                f"slices along axis {axis} ({n_slices})."
            )

        if direction.endswith("-"):
            # The first entry corresponds to the last slice along the axis
            slice_times = slice_times[::-1]

        groups = group_slice_times(slice_times)
        if slice_time_reference is not None:
            shifts = (slice_times - slice_time_reference) / tr
    else:
        multiband_factor = int(multiband_factor)
        if n_slices % multiband_factor:
            raise ValueError(
                f"Number of slices ({n_slices}) is not divisible by the multiband factor "
                f"({multiband_factor})."
            )

        groups = np.arange(n_slices) % (n_slices // multiband_factor)
        if slice_time_reference is not None:
            LGR.warning("slice_time_reference is ignored because no slice times are available.")

    n_groups = np.unique(groups).size
    if n_groups > n_slices / 2:
        LGR.warning(
            f"Slice acquisition groups contain {n_slices / n_groups:.2f} slices on average. "
            "Slice-group metrics need groups of several slices (i.e., multiband data) "
            "and will be NaN."
        )

    return {"axis": axis, "groups": groups, "shifts": shifts}


def _residual_profiles(
    maps: npt.NDArray,
    slice_index: npt.NDArray,
    n_slices: int,
    min_voxels: int,
    median_window: int,
) -> npt.NDArray:
    """Log per-slice map energy relative to the whole map, minus its running median."""
    n_vox = np.bincount(slice_index, minlength=n_slices)
    energy = np.zeros((n_slices, maps.shape[1]))
    np.add.at(energy, slice_index, maps**2)
    good = n_vox >= min_voxels
    profiles = np.full((n_slices, maps.shape[1]), np.nan)
    mean_energy = energy[good].sum(axis=0) / n_vox[good].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        profiles[good] = np.log((energy[good] / n_vox[good, None]) / mean_energy)

    # Remove the smooth anatomical trend along the slice axis
    residuals = np.full_like(profiles, np.nan)
    good_idx = np.where(good)[0]
    half = median_window // 2
    for i_pos, i_slice in enumerate(good_idx):
        lo, hi = max(0, i_pos - half), min(good_idx.size, i_pos + half + 1)
        residuals[i_slice] = profiles[i_slice] - np.median(profiles[good_idx[lo:hi]], axis=0)

    return residuals


def _stc_transfer(mixing: npt.NDArray, shifts: npt.NDArray) -> npt.NDArray:
    """Compute the expected log-energy change of each component and slice from misalignment.

    For a component time course with power spectrum P(f), misaligning it by d volumes scales its
    parameter estimates by g(d) = sum_f P(f) cos(2 pi f d) / sum_f P(f).

    Returns
    -------
    transfer : (S x C) numpy.ndarray
        2 * log|g(d_s)| for each slice s and component.
    """
    n_vols = mixing.shape[0]
    power = np.abs(np.fft.rfft(mixing - mixing.mean(axis=0), axis=0)) ** 2
    weights = np.full(power.shape[0], 2.0)
    weights[0] = 0
    if n_vols % 2 == 0:
        weights[-1] = 1

    freqs = np.fft.rfftfreq(n_vols)
    power = power * weights[:, None]
    gain = np.cos(2 * np.pi * shifts[:, None] * freqs[None, :]) @ power / power.sum(axis=0)
    return 2 * np.log(np.maximum(np.abs(gain), 1e-3))


def _group_f(residuals: npt.NDArray, labels: npt.NDArray, n_covariates: int) -> Tuple:
    """One-way ANOVA of residuals on group labels."""
    n_groups = labels.max() + 1
    counts = np.bincount(labels, minlength=n_groups)
    means = np.bincount(labels, weights=residuals, minlength=n_groups) / counts
    grand = residuals.mean()
    ss_between = (counts * (means - grand) ** 2).sum()
    ss_total = ((residuals - grand) ** 2).sum()
    df_between = n_groups - 1 - n_covariates
    df_within = residuals.size - n_groups
    if df_between < 1 or df_within < 1 or ss_total == ss_between:
        return np.nan, np.nan, np.nan

    f_value = (ss_between / df_between) / ((ss_total - ss_between) / df_within)
    return f_value, stats.f.sf(f_value, df_between, df_within), means.std()


def calculate_slice_group_structure(
    *,
    maps: npt.NDArray,
    mask: Union[nb.Nifti1Image, npt.NDArray],
    slice_info: Dict,
    mixing: Union[npt.NDArray, None] = None,
    min_voxels: int = 50,
    median_window: int = 7,
) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Test whether component map energy differs between slice-acquisition groups.

    Artifacts that arise during acquisition (e.g., multiband leakage, or intra-volume motion
    that per-volume realignment cannot correct) affect all slices acquired at the same time.
    They therefore show up as map energy that varies between slice-acquisition groups,
    which appears as horizontal striping in sagittal and coronal views.

    For each map, the log of the mean squared weight in each slice, relative to the whole map,
    is detrended along the slice axis with a running median. The residual profile is then tested
    against the slice-acquisition groups with a one-way ANOVA.

    Parameters
    ----------
    maps : (M x C) array_like
        Component maps (e.g., standardized parameter estimates), where M is voxels in ``mask``.
    mask : 3D img_like or (X x Y x Z) array_like
        Mask defining the voxels in ``maps``, in the acquisition grid of the data.
    slice_info : dict
        Output of :func:`load_slice_info`.
    mixing : (T x C) array_like or None, optional
        Mixing matrix. Required when ``slice_info["shifts"]`` is not None.
        In that case, the profile change expected from slice-timing correction
        (``phi * transfer``, with ``phi`` in [0, 1] fitted per component)
        is removed before the test. Default is None.
    min_voxels : int, optional
        Slices with fewer voxels in the mask are excluded. Default is 50.
    median_window : int, optional
        Window (in slices) of the running median used to remove the smooth trend along the slice
        axis. Default is 7.

    Returns
    -------
    f_values : (C,) numpy.ndarray
        ANOVA F-statistics.
    p_values : (C,) numpy.ndarray
        P-values for the F-statistics.
    amplitudes : (C,) numpy.ndarray
        Standard deviation of the slice-group means of the residual profile, in log-energy
        units. This is the effect size: 0.3 means map energy varies by roughly 30% between groups.

    Notes
    -----
    The F-test treats slices as independent. With periodic multiband groups the F-statistic is a
    ratio of periodogram power at the multiband harmonics to the remaining power, so
    autocorrelation along the slice axis does not inflate it.
    On null maps (phase-randomized time courses) the p-values are calibrated.

    Slice-timing correction with Fourier interpolation does not attenuate a continuous signal.
    However, if a component's time course is misaligned with a slice (e.g., a volume-locked
    artifact after slice-timing correction), its parameter estimates in that slice are scaled by
    a factor that depends on the slice's time shift and the component's power spectrum.
    The optional transfer term removes that pattern.
    """
    if isinstance(mask, nb.Nifti1Image):
        mask = np.asanyarray(mask.dataobj)

    mask = np.asarray(mask) > 0
    axis = slice_info["axis"]
    groups = np.asarray(slice_info["groups"])
    n_slices = mask.shape[axis]
    if maps.shape[0] != mask.sum():
        raise ValueError(
            f"Number of voxels in maps ({maps.shape[0]}) does not match mask ({mask.sum()})."
        )

    if groups.size != n_slices:
        raise ValueError(
            f"Number of slice groups ({groups.size}) does not match the number of slices "
            f"({n_slices})."
        )

    n_components = maps.shape[1]
    f_values = np.full(n_components, np.nan)
    p_values = np.full(n_components, np.nan)
    amplitudes = np.full(n_components, np.nan)
    slice_index = np.where(mask)[axis]
    residuals = _residual_profiles(maps, slice_index, n_slices, min_voxels, median_window)
    good = np.all(np.isfinite(residuals), axis=1)
    labels = np.unique(groups[good], return_inverse=True)[1]
    if labels.size == 0 or (labels.max() + 1) > good.sum() / 2:
        LGR.warning("Too few slices per acquisition group to calculate slice-group metrics.")
        return f_values, p_values, amplitudes

    transfer = None
    if slice_info.get("shifts") is not None:
        if mixing is None:
            raise ValueError("mixing is required to model slice-timing correction.")

        transfer = _stc_transfer(mixing, np.asarray(slice_info["shifts"])[good])

    for i_comp in range(n_components):
        resid = residuals[good, i_comp]
        n_covariates = 0
        if transfer is not None:
            trans = transfer[:, i_comp] - transfer[:, i_comp].mean()
            denom = trans @ trans
            phi = np.clip((trans @ (resid - resid.mean())) / denom, 0, 1) if denom > 0 else 0
            if phi > 0:
                resid = resid - phi * transfer[:, i_comp]
                n_covariates = 1

        f_values[i_comp], p_values[i_comp], amplitudes[i_comp] = _group_f(
            resid,
            labels,
            n_covariates,
        )

    return f_values, p_values, amplitudes
