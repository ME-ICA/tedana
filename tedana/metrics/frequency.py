"""Frequency-related metrics."""

import logging

import numpy as np
from scipy import ndimage, sparse

from tedana.metrics._utils import gap_fill

LGR = logging.getLogger("GENERAL")


def calculate_hfc(
    *,
    mixing: np.ndarray,
    tr: float,
    f_hp: float = 0.01,
    sample_mask: np.ndarray = None,
) -> np.ndarray:
    """Calculate the high-frequency content (HFC) score for each component.

    Determines the normalized frequency at which the lower and higher
    frequencies of each component's power spectrum contribute equally to the
    total power above ``f_hp`` Hz.  Values near 1 indicate that most power
    sits close to the Nyquist frequency (likely noise); values near 0 indicate
    low-frequency, BOLD-like components.

    Parameters
    ----------
    mixing : (T x C) array_like
        ICA mixing matrix where T is time points and C is components.
    tr : float
        Repetition time of the fMRI data in seconds.
    f_hp : float, optional
        High-pass cutoff frequency in Hz.  Frequencies at or below this value
        are excluded before computing the score.  Default is 0.01 Hz.
    sample_mask : (T,) array_like of bool or None, optional
        Volumes retained (True) or censored (False). If any volume is censored,
        ``mixing`` may have either T rows or only the retained rows, and the power
        spectrum is a floating-mean Lomb-Scargle periodogram at the retained volumes'
        acquisition times instead of an FFT. If None or all True, the FFT is used.
        Default is None.

    Returns
    -------
    hfc : (C,) numpy.ndarray
        High-frequency content score for each component, on a scale from 0
        (all power at ``f_hp``) to 1 (all power at Nyquist).
        Components with no power above ``f_hp`` (Lomb-Scargle only) are NaN.
    """
    mixing = np.asarray(mixing, dtype=float)

    sampling_rate = 1.0 / tr
    nyquist_freq = sampling_rate / 2.0

    if sample_mask is not None and not np.asarray(sample_mask, dtype=bool).all():
        return _calculate_hfc_lomb_scargle(
            mixing=mixing,
            tr=tr,
            f_hp=f_hp,
            sample_mask=np.asarray(sample_mask, dtype=bool),
            nyquist_freq=nyquist_freq,
        )

    # One-sided power spectrum; skip the DC bin (index 0)
    fft_vals = np.fft.rfft(mixing, axis=0)
    mixing_fft = np.abs(fft_vals[1:, :]) ** 2  # (F, C)

    # Use the actual rFFT bin centers so odd-length series do not incorrectly
    # force the highest non-DC bin to the Nyquist frequency.
    frequencies = np.fft.rfftfreq(mixing.shape[0], d=tr)[1:]

    # Restrict to frequencies above the high-pass cutoff
    included = np.where(frequencies > f_hp)[0]
    mixing_fft = mixing_fft[included, :]
    frequencies = frequencies[included]

    # Normalize frequency axis to [0, 1] within the retained band
    frequencies_normalized = (frequencies - f_hp) / (nyquist_freq - f_hp)

    # Cumulative power fraction across frequency for each component
    fcumsum_fract = np.cumsum(mixing_fft, axis=0) / np.sum(mixing_fft, axis=0)

    # Frequency at which cumulative power reaches 50 %
    cutoff_idx = np.argmin(np.abs(fcumsum_fract - 0.5), axis=0)
    hfc = frequencies_normalized[cutoff_idx]
    return hfc


def _calculate_hfc_lomb_scargle(*, mixing, tr, f_hp, sample_mask, nyquist_freq):
    """Calculate HFC from Lomb-Scargle periodograms of censored component time series.

    Uses the same cutoff convention (frequencies strictly above ``f_hp``) and
    frequency normalization as the FFT path. HFC depends only on cumulative power
    fractions, so the periodogram's normalization does not affect it.
    """
    from tedana.utils import lomb_scargle_power

    power, frequencies = lomb_scargle_power(mixing, tr, sample_mask)

    included = frequencies > f_hp
    power = power[included, :]
    frequencies = frequencies[included]
    hfc = np.full(mixing.shape[1], np.nan)
    if frequencies.size == 0:
        return hfc

    frequencies_normalized = (frequencies - f_hp) / (nyquist_freq - f_hp)
    total_power = power.sum(axis=0)
    has_power = total_power > 0
    if has_power.any():
        fcumsum_fract = np.cumsum(power[:, has_power], axis=0) / total_power[has_power]
        cutoff_idx = np.argmin(np.abs(fcumsum_fract - 0.5), axis=0)
        hfc[has_power] = frequencies_normalized[cutoff_idx]

    return hfc


def _gap_fill_operator(sample_mask: np.ndarray) -> sparse.csr_matrix:
    """Return the sparse (T x T) matrix that applies :func:`gap_fill` on the full time grid.

    Each retained volume keeps its value.
    Each censored volume is a weighted average of the nearest retained volumes on either side,
    or a copy of the nearest retained volume at the edges of the run.
    Columns for censored volumes are zero.
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    n_vols = sample_mask.size
    retained = np.flatnonzero(sample_mask)
    censored = np.flatnonzero(~sample_mask)

    # Nearest retained volume on each side of each censored volume, clipped at the edges
    right_idx = np.searchsorted(retained, censored)
    left = retained[np.clip(right_idx - 1, 0, retained.size - 1)]
    right = retained[np.clip(right_idx, 0, retained.size - 1)]
    span = right - left
    right_weight = np.divide(
        censored - left,
        span,
        out=np.zeros(censored.size),
        where=span > 0,
    )
    right_weight = np.clip(right_weight, 0, 1)

    rows = np.concatenate([retained, censored, censored])
    cols = np.concatenate([retained, left, right])
    vals = np.concatenate([np.ones(retained.size), 1 - right_weight, right_weight])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_vols, n_vols))


def _gap_fill_transfer(sample_mask: np.ndarray, block_elements: int = 2**18) -> np.ndarray:
    """Return how gap filling maps a stationary spectrum to an expected periodogram.

    Gap filling (keep the retained volumes, interpolate the censored ones, remove the mean)
    is a fixed linear operator ``A``.
    For a circularly stationary series whose expected periodogram is ``lam``
    (length T, over all T DFT frequencies), the expected periodogram of the gap-filled series
    is ``W @ lam``.

    Parameters
    ----------
    sample_mask : (T,) array_like of bool
        Volumes retained (True) or censored (False).
    block_elements : int, optional
        Approximate number of complex values held at once while building ``W``,
        which bounds the working memory beyond ``W`` itself. Default is 2**18 (4 MB).

    Returns
    -------
    transfer : (T // 2 + 1, T) numpy.ndarray
        ``W = |F A F^-1|^2``, where ``F`` is the DFT matrix, with rows for the nonnegative
        frequencies of :func:`numpy.fft.rfftfreq`.

    Notes
    -----
    ``W`` itself takes about ``4 * T ** 2`` bytes (about 400 MB for 10,000 volumes).
    It is built a block of frequencies at a time from the sparse interpolation matrix,
    so no other ``T x T`` array is created.
    Removing the mean only zeroes the zero-frequency row of ``F A``.
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    n_vols = sample_mask.size
    n_freqs = n_vols // 2 + 1
    operator_t = _gap_fill_operator(sample_mask).T.tocsr()
    time_idx = np.arange(n_vols)
    block = max(1, block_elements // n_vols)

    transfer = np.empty((n_freqs, n_vols))
    for start in range(0, n_freqs, block):
        freq_idx = np.arange(start, min(start + block, n_freqs))
        # Rows of the DFT matrix for this block of frequencies
        dft_rows = np.exp(-2j * np.pi * np.outer(time_idx, freq_idx) / n_vols)
        # (F A)[block] = (A^T F[block]^T)^T, then F^-1 on the right is an inverse DFT along rows
        kernel = np.fft.ifft((operator_t @ dft_rows).T, axis=1)
        transfer[freq_idx] = np.abs(kernel) ** 2

    transfer[0] = 0
    return transfer


def _correct_gap_fill_power(
    power: np.ndarray,
    transfer: np.ndarray,
    n_vols: int,
    n_iter: int = 3,
    smooth: int = 5,
    floor: float = 0.05,
) -> np.ndarray:
    """Undo the expected effect of gap filling on periodograms.

    The spectrum is estimated by smoothing the periodogram.
    The expected ratio of gap-filled to uncensored power at each frequency under that
    spectrum is computed from ``transfer``; the periodogram is divided by it, and the spectrum
    is re-estimated from the result, ``n_iter`` times.

    Parameters
    ----------
    power : (F x C) array_like
        Periodograms of the gap-filled series, at the ``F = T // 2 + 1`` rfft frequencies.
    transfer : (F x T) array_like
        Output of :func:`_gap_fill_transfer`.
    n_vols : int
        T, the number of volumes on the full time grid.
    n_iter : int, optional
        Number of spectrum updates. Default is 3.
    smooth : int, optional
        Width, in frequency bins, of the moving average that estimates the spectrum.
        Default is 5.
    floor : float, optional
        Smallest allowed ratio, which limits how much any frequency can be amplified.
        Default is 0.05.

    Returns
    -------
    corrected : (F x C) numpy.ndarray
        Periodograms with the expected gap-filling loss divided out.
    """
    n_freqs = power.shape[0]

    def _spectrum(arr):
        spec = ndimage.uniform_filter1d(arr, smooth, axis=0, mode="nearest")
        spec[0] = spec[1]
        return np.maximum(spec, np.finfo(float).tiny)

    spectrum = _spectrum(power)
    ratio = np.ones_like(power)
    for _ in range(n_iter):
        # Mirror the one-sided spectrum onto the negative frequencies
        full = np.concatenate([spectrum, spectrum[1 : n_vols - n_freqs + 1][::-1]], axis=0)
        ratio = np.clip((transfer @ full) / spectrum, floor, None)
        spectrum = _spectrum(power / ratio)

    return power / ratio


def calculate_phf(
    *,
    mixing: np.ndarray,
    tr: float,
    f_cut: float = 0.1,
    f_hp: float = 0.01,
    sample_mask: np.ndarray = None,
) -> np.ndarray:
    """Calculate the high-frequency power fraction (PHF) for each component.

    PHF is the fraction of each component's power above ``f_hp`` Hz that lies
    above ``f_cut`` Hz.
    Unlike :func:`calculate_hfc`, whose scale is a fraction of the Nyquist
    frequency, the cutoff here is a fixed frequency in Hz, so a given PHF
    threshold means the same thing at every repetition time.

    Parameters
    ----------
    mixing : (T x C) or (R x C) array_like
        Mixing matrix where T is time points and C is components.
        With censoring, it may instead hold only the R retained time points.
    tr : float
        Repetition time of the fMRI data in seconds.
    f_cut : float, optional
        Frequency, in Hz, above which power counts as high-frequency.
        Default is 0.1 Hz.
    f_hp : float, optional
        High-pass cutoff frequency in Hz.  Frequencies at or below this value
        are excluded before computing the fraction.  Default is 0.01 Hz.
    sample_mask : (T,) array_like of bool or None, optional
        Volumes retained (True) or censored (False).
        If any volume is censored, the censored volumes are filled by linear interpolation
        between the nearest retained volumes, the periodogram is taken on the full time grid,
        and the power that interpolation is expected to remove is restored (see Notes).
        Default is None, which retains every volume.

    Returns
    -------
    phf : (C,) numpy.ndarray
        Fraction of power above ``f_cut``, from 0 (no power above
        ``f_cut``) to 1 (all power above ``f_cut``).
        All values are NaN if the Nyquist frequency is at or below ``2 * f_cut``
        (TR >= 2.5 s for the default cutoff).

    Notes
    -----
    ``PHF > 0.5`` is equivalent to the component's median frequency (the
    frequency below which half of its power above ``f_hp`` lies) being above
    ``f_cut``.

    Cardiac and respiratory signals are not band-limited before sampling, so they
    can alias below ``f_cut``, where no spectral metric can distinguish them
    from BOLD fluctuations.
    Once the Nyquist frequency is at or below ``2 * f_cut``, respiration usually aliases
    below the cutoff, and the band above the cutoff is no wider than the band below it,
    so PHF no longer separates fast noise from BOLD, and NaN is returned.

    With censoring, the series is gap-filled rather than analyzed with a Lomb-Scargle
    periodogram.
    Lomb-Scargle ordinates at irregular sampling times are not orthogonal, so their sum is
    not the series' total power, and frequencies above the retained volumes' effective
    Nyquist frequency add aliased power to both parts of the fraction.
    Straight lines across the gaps carry little power above ``f_cut``, so on its own,
    interpolation biases PHF down, increasingly with the amount censored.
    Interpolation is a fixed linear operator, so for a stationary series its expected effect
    on the periodogram follows from the series' spectrum.
    The spectrum is estimated from the smoothed periodogram, the expected loss at each
    frequency is divided out, and the spectrum is re-estimated, three times.
    """
    if f_cut <= f_hp:
        raise ValueError(f"f_cut ({f_cut}) must be greater than f_hp ({f_hp}).")

    mixing = np.asarray(mixing, dtype=float)
    if mixing.ndim == 1:
        mixing = mixing[:, np.newaxis]

    censored = False
    if sample_mask is not None:
        sample_mask = np.asarray(sample_mask, dtype=bool)
        if sample_mask.ndim != 1:
            raise ValueError("sample_mask must be one-dimensional.")

        if sample_mask.sum() < 2:
            raise ValueError("sample_mask must retain at least two volumes.")

        if mixing.shape[0] not in (sample_mask.size, sample_mask.sum()):
            raise ValueError(
                f"mixing has {mixing.shape[0]} rows, but sample_mask has {sample_mask.size} "
                f"volumes, of which {sample_mask.sum()} are retained."
            )

        censored = not sample_mask.all()

    nyquist_freq = 1.0 / (2.0 * tr)
    if nyquist_freq <= 2 * f_cut:
        LGR.warning(
            f"The Nyquist frequency ({nyquist_freq:.3f} Hz) is at or below twice the PHF "
            f"cutoff ({f_cut} Hz). Respiratory noise then usually aliases below the cutoff, "
            "where PHF cannot separate it from BOLD, so PHF is not calculated. Returning NaN."
        )
        return np.full(mixing.shape[1], np.nan)

    if censored:
        mixing = gap_fill(arr=mixing, sample_mask=sample_mask)

    # One-sided power spectrum of the mean-centered series
    n_vols = mixing.shape[0]
    power = np.abs(np.fft.rfft(mixing - mixing.mean(axis=0), axis=0)) ** 2
    if censored:
        power = _correct_gap_fill_power(power, _gap_fill_transfer(sample_mask), n_vols=n_vols)

    if n_vols % 2 == 0:
        # Every other bin pools a positive and a negative frequency, but the Nyquist bin
        # does not, so halve it to give each bin the same weight per unit variance.
        power[-1, :] /= 2

    frequencies = np.fft.rfftfreq(n_vols, d=tr)
    total_power = power[frequencies > f_hp, :].sum(axis=0)
    high_power = power[frequencies > f_cut, :].sum(axis=0)
    return np.divide(
        high_power,
        total_power,
        out=np.full(total_power.shape, np.nan),
        where=total_power > 0,
    )
