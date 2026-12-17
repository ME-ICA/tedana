"""Functions to optimally combine data across echoes."""

import logging

import numpy as np

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


def _combine_t2s(data, tes, ft2s, report=True):
    """Combine data across echoes using weighted averaging according to estimates of T2*.

    The T2* estimates may be voxel- or voxel- and volume-wise.

    This method was proposed in :footcite:t:`posse1999enhancement`.

    Parameters
    ----------
    data : (Mb x E x T) array_like
        Masked data.
    tes : (1 x E) array_like
        Echo times in seconds.
    ft2s : (Mb [x T] X 1) array_like
        Either voxel-wise or voxel- and volume-wise estimates of T2*.
    report : bool, optional
        Whether to log a description of this step or not. Default is True.

    Returns
    -------
    combined : (Mb x T) :obj:`numpy.ndarray`
        Data combined across echoes according to T2* estimates.

    References
    ----------
    .. footbibliography::
    """
    if report:
        RepLGR.info(
            "Multi-echo data were then optimally combined using the "
            "T2* combination method \\citep{posse1999enhancement}."
        )

    weights = _t2s_weights(tes, ft2s)
    return _apply_weights(data, weights)


def _combine_paid(data, tes, report=True, sample_mask=None):
    """Combine data across echoes using the PAID combination method.

    This method uses SNR/signal and TE via the parallel-acquired inhomogeneity desensitized (PAID)
    ME-fMRI combination method :footcite:t:`poser2006bold`.

    Parameters
    ----------
    data : (Mb x E x T) array_like
        Masked data, where `Mb` is samples in base mask, `E` is echos, and `T` is time.
    tes : (1 x E) array_like
        Echo times in seconds.
    report : bool, optional
        Whether to log a description of this step or not. Default is True.
    sample_mask : (T,) array_like of bool or None, optional
        Volumes used to estimate the SNR weights (True = retained).
        The weights are applied to every volume. If None, all volumes are used.
        Default is None.

    Returns
    -------
    combined : (Mb x T) :obj:`numpy.ndarray`
        Data combined across echoes according to SNR/signal.

    References
    ----------
    .. footbibliography::
    """
    if report:
        RepLGR.info(
            "Multi-echo data were then optimally combined using the "
            "parallel-acquired inhomogeneity desensitized (PAID) "
            "combination method \\citep{poser2006bold}."
        )

    weights = _paid_weights(data, tes, sample_mask=sample_mask)
    return _apply_weights(data, weights)


def _paid_weights(data, tes, sample_mask=None):
    """Compute PAID combination weights, normalized to sum to one across echoes.

    Parameters
    ----------
    data : (Mb x E x T) array_like
        Masked data, where `Mb` is samples in base mask, `E` is echos, and `T` is time.
    tes : (1 x E) array_like
        Echo times in seconds.
    sample_mask : (T,) array_like of bool or None, optional
        Volumes used to estimate the SNR weights (True = retained).
        If None, all volumes are used. Default is None.

    Returns
    -------
    weights : (Mb x E) :obj:`numpy.ndarray`
        Combination weights, which sum to one across echoes in each sample.
    """
    weight_data = data if sample_mask is None else data[..., sample_mask]
    mean_signal = weight_data.mean(axis=-1)
    signal_std = weight_data.std(axis=-1)
    snr = np.zeros_like(mean_signal, dtype=float)
    np.divide(mean_signal, signal_std, out=snr, where=signal_std != 0)
    alpha = snr * tes

    # Voxels that are constant over time (e.g., with few retained volumes) have zero SNR
    # weights in every echo, which np.average cannot normalize. Weight those voxels by TE
    # alone, which is equivalent to assuming equal SNR across echoes.
    zero_weight_voxels = np.all(alpha == 0, axis=1)
    if zero_weight_voxels.any():
        LGR.warning(
            f"{zero_weight_voxels.sum()} voxels have zero PAID weights in every echo "
            "(no signal variance over the volumes used for weighting), so they are "
            "weighted by echo time alone."
        )
        alpha[zero_weight_voxels, :] = np.broadcast_to(
            tes,
            (zero_weight_voxels.sum(), alpha.shape[1]),
        )

    return alpha / alpha.sum(axis=1, keepdims=True)


def _t2s_weights(tes, ft2s):
    """Compute T2*-based combination weights, normalized to sum to one across echoes.

    Parameters
    ----------
    tes : (1 x E) array_like
        Echo times in seconds.
    ft2s : (Mb [x T] X 1) array_like
        Either voxel-wise or voxel- and volume-wise estimates of T2*.

    Returns
    -------
    weights : (Mb x E [x T]) :obj:`numpy.ndarray`
        Combination weights, which sum to one across echoes in each sample (and volume).
    """
    alpha = tes * np.exp(-tes / ft2s)
    if alpha.ndim == 3:
        # Voxel- and volume-wise T2* estimates
        # alpha is currently (Mb x T x E) but should be (Mb x E x T) like the data
        alpha = np.swapaxes(alpha, 1, 2)

        # If all values across echos are 0, set to 1 to avoid divide-by-zero errors
        ax0_idx, ax2_idx = np.where(np.all(alpha == 0, axis=1))
        alpha[ax0_idx, :, ax2_idx] = 1.0

    alpha_sum = alpha.sum(axis=1, keepdims=True)
    if np.any(alpha_sum == 0):
        raise ZeroDivisionError("Weights sum to zero, can't be normalized")

    return alpha / alpha_sum


def _apply_weights(data, weights):
    """Average data across echoes with normalized combination weights.

    Parameters
    ----------
    data : (Mb x E x T) array_like
        Masked data.
    weights : (Mb x E [x T]) array_like
        Combination weights, which sum to one across echoes.
        If 2D, the same weights are applied to every volume.

    Returns
    -------
    combined : (Mb x T) :obj:`numpy.ndarray`
        Data combined across echoes.
    """
    if weights.ndim == 2:
        return np.einsum("me,met->mt", weights, data)

    return np.sum(weights * data, axis=1)


def make_optcom(
    data,
    tes,
    adaptive_mask,
    t2s=None,
    combmode="t2s",
    sample_mask=None,
    return_weights=False,
):
    r"""Optimally combine BOLD data across TEs.

    Optimally combine BOLD data across TEs, using only those echos with reliable signal
    across at least three echos. If the number of echos providing reliable signal is greater
    than three but less than the total number of collected echos, we assume that later
    echos do not provided meaningful signal.

    Parameters
    ----------
    data : (Mb x E x T) :obj:`numpy.ndarray`
        Concatenated BOLD data, where `Mb` is samples in base mask, `E` is echos, and `T` is time.
    tes : (E,) :obj:`numpy.ndarray`
        Array of TEs, in seconds.
    adaptive_mask : (Mb,) :obj:`numpy.ndarray`
        Array where each value indicates the number of echoes with good signal
        for that voxel. This mask may be thresholded; for example, with values
        less than 3 set to 0.
        For more information on thresholding, see `make_adaptive_mask`.
    t2s : (Mb [x T]) :obj:`numpy.ndarray` or None, optional
        Estimated T2* values. Only required if combmode = 't2s'.
        Default is None.
    combmode : {'t2s', 'paid'}, optional
        How to combine data. Either 'paid' or 't2s'. If 'paid', argument 't2s'
        is not required. Default is 't2s'.
    sample_mask : (T,) array_like of bool or None, optional
        Volumes to use when estimating combination weights (True = retained).
        Only used by the ``'paid'`` method, whose weights are estimated from the data;
        the weights are then applied to every volume. If None, all volumes are used.
        Default is None.
    return_weights : bool, optional
        Whether to also return the combination weights. Default is False.

    Returns
    -------
    combined : (Mb x T) :obj:`numpy.ndarray`
        Optimally combined data.
    weights : (Mb x E [x T]) :obj:`numpy.ndarray`
        The weights used to combine the echoes.
        Only returned if ``return_weights`` is True.
        In each sample, the weights sum to one across the echoes used for that sample
        and are zero for the echoes that are not used,
        so ``combined`` is the sum over echoes of ``weights * data``.
        The weights are zero in every echo for samples outside the adaptive mask.
        The array is 3D (with one set of weights per volume) only if ``combmode`` is 't2s'
        and ``t2s`` has voxel- and volume-wise estimates.

    Notes
    -----
    This function supports both the ``'t2s'`` method :footcite:p:`posse1999enhancement`
    and the ``'paid'`` method :footcite:p:`poser2006bold`.
    The ``'t2s'`` method operates according to the following logic:

    1.  Estimate voxel- and TE-specific weights based on estimated :math:`T_2^*`:

            .. math::
                w(T_2^*)_n = \frac{TE_n * exp(\frac{-TE}\
                {T_{2(est)}^*})}{\sum TE_n * exp(\frac{-TE}{T_{2(est)}^*})}
    2.  Perform weighted average per voxel and TR across TEs based on weights
        estimated in the previous step.

    References
    ----------
    .. footbibliography::

    See Also
    --------
    :func:`tedana.utils.make_adaptive_mask` : The function used to create the ``adaptive_mask``
                                              parameter.
    """
    if data.ndim != 3:
        raise ValueError("Input data must be 3D (S x E x T)")

    if len(tes) != data.shape[1]:
        raise ValueError(
            "Number of echos provided does not match second "
            f"dimension of input data: {len(tes)} != {data.shape[1]}"
        )

    if adaptive_mask.ndim != 1:
        raise ValueError("Mask is not 1D")
    elif adaptive_mask.shape[0] != data.shape[0]:
        raise ValueError(
            "Mask and data do not have same number of "
            f"voxels/samples: {adaptive_mask.shape[0]} != {data.shape[0]}"
        )

    if sample_mask is not None:
        sample_mask = np.asarray(sample_mask, dtype=bool)
        if sample_mask.shape != (data.shape[2],):
            raise ValueError(
                f"sample_mask must have one value per volume ({data.shape[2]}), "
                f"not shape {sample_mask.shape}"
            )

        if not sample_mask.any():
            raise ValueError("sample_mask must retain at least one volume.")

    if combmode not in ["t2s", "paid"]:
        raise ValueError("Argument 'combmode' must be either 't2s' or 'paid'")
    elif combmode == "t2s" and t2s is None:
        raise ValueError("Argument 't2s' must be supplied if 'combmode' is set to 't2s'.")
    elif combmode == "paid" and t2s is not None:
        LGR.warning(
            "Argument 't2s' is not required if 'combmode' is 'paid'. "
            "'t2s' array will not be used."
        )

    if combmode == "paid":
        LGR.info(
            "Optimally combining data with parallel-acquired "
            "inhomogeneity desensitized (PAID) method"
        )
    else:
        if t2s.shape[0] != data.shape[0]:
            raise ValueError(
                "T2* estimates and data do not have same number of "
                f"voxels/samples: {t2s.shape[0]} != {data.shape[0]}"
            )

        if t2s.ndim == 1:
            msg = "Optimally combining data with voxel-wise T2* estimates"
        else:
            msg = "Optimally combining data with voxel- and volume-wise T2* estimates"
        LGR.info(msg)

    echos_to_run = np.unique(adaptive_mask)
    # When there is one good echo, use two
    if 1 in echos_to_run:
        echos_to_run = np.sort(np.unique(np.append(echos_to_run, 2)))
    echos_to_run = echos_to_run[echos_to_run >= 2]

    tes = np.array(tes)[np.newaxis, ...]  # (1 x E) array_like
    if combmode == "paid":
        RepLGR.info(
            "Multi-echo data were then optimally combined using the "
            "parallel-acquired inhomogeneity desensitized (PAID) "
            "combination method \\citep{poser2006bold}."
        )
    else:
        RepLGR.info(
            "Multi-echo data were then optimally combined using the "
            "T2* combination method \\citep{posse1999enhancement}."
        )

    n_samples, n_echos, n_vols = data.shape
    if combmode == "t2s" and t2s.ndim > 1:
        weights = np.zeros((n_samples, n_echos, n_vols))
    else:
        weights = np.zeros((n_samples, n_echos))

    for echo_num in echos_to_run:
        if echo_num == 2:
            # Use the first two echoes for cases where there are
            # either one or two good echoes
            voxel_idx = np.where(np.logical_and(adaptive_mask > 0, adaptive_mask <= echo_num))[0]
        else:
            voxel_idx = np.where(adaptive_mask == echo_num)[0]

        if combmode == "paid":
            weights[voxel_idx, :echo_num, ...] = _paid_weights(
                data[voxel_idx, :echo_num, :],
                tes[:, :echo_num],
                sample_mask=sample_mask,
            )
        else:
            weights[voxel_idx, :echo_num, ...] = _t2s_weights(
                tes[:, :echo_num],
                t2s[voxel_idx, ..., np.newaxis],
            )

    combined = _apply_weights(data, weights)
    if return_weights:
        return combined, weights

    return combined
