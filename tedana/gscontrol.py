"""Global signal control methods."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from tedana import io, utils

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


def _get_fit_volumes(sample_mask, n_vols):
    """Return an index that selects the volumes to fit.

    Parameters
    ----------
    sample_mask : (T,) array_like of bool or None
        Temporal censoring mask (True = retained).
    n_vols : :obj:`int`
        Number of volumes in the data.

    Returns
    -------
    :obj:`slice` or (T,) :obj:`numpy.ndarray` of bool
        A slice of every volume (which does not copy the data) if nothing is censored,
        or the boolean mask otherwise.
    """
    if sample_mask is None:
        return slice(None)

    sample_mask = np.asarray(sample_mask, dtype=bool)
    if sample_mask.shape != (n_vols,):
        raise ValueError(
            f"The sample mask has shape {sample_mask.shape}, but the data have {n_vols} "
            "volumes."
        )

    return sample_mask


def gscontrol_raw(
    *,
    data_cat: np.ndarray,
    data_optcom: np.ndarray,
    n_echos: int,
    io_generator: io.OutputGenerator,
    tr: float,
    dtrank: Optional[int] = None,
    sample_mask: Optional[np.ndarray] = None,
):
    """Remove global signal from individual echo ``data_cat`` and ``data_optcom`` time series.

    This function uses the spatial global signal estimation approach to
    to removal global signal out of individual echo time series datasets. The
    spatial global signal is estimated from the optimally combined data after
    detrending with the first ``dtrank`` Legendre polynomials.

    Parameters
    ----------
    data_cat : (Mb x E x T) array_like
        Input functional data, where `Mb` is samples in base mask, `E` is echos,
        and `T` is time.
    data_optcom : (Mb x T) array_like
        Optimally combined functional data (i.e., the output of `make_optcom`)
    n_echos : :obj:`int`
        Number of echos in data. Should be the same as ``E`` dimension of ``data_cat``
    io_generator : :obj:`tedana.io.OutputGenerator`
        The output generator for this workflow
    tr : :obj:`float`
        Repetition time, in seconds. Used to choose ``dtrank`` when it is None.
    dtrank : :obj:`int` or None, optional
        Number of Legendre polynomials used for detrending, including the constant,
        so the highest polynomial order is ``dtrank - 1``.
        If None, the highest order is ``1 + floor(duration / 150)``,
        where duration is the length of the scan in seconds. Default: None
    sample_mask : (T,) array_like of bool or None, optional
        Temporal censoring mask (True = retained). If given, everything is estimated from
        the retained volumes, and the correction is applied to every volume.
        If None, all volumes are used. Default is None.

    Returns
    -------
    data_cat_nogs : (Mb x E x T) array_like
        Input ``data_cat`` with global signal removed from time series.
    data_optcom_nogs : (Mb x T) array_like
        Input ``data_optcom`` with global signal removed from time series.

    Notes
    -----
    With censoring, the Legendre polynomials cover the full scan, but they are fit to
    the retained volumes at their original positions in time. The time course of the
    global signal comes from a separate spatial regression for each volume, so censored
    volumes get a value too, without affecting the other volumes.

    This function writes out several files:

    ========================================    =================================================
    IOGenerator Label                           Content
    ========================================    =================================================
    "has gs combined img"                       Optimally combined data before global signal
                                                removal
    "gs img"                                    Spatial global signal map
    "confounds tsv"                             A "global_signal" column with the time course
                                                of the global signal is added to this TSV.
    "removed gs combined img"                   Optimally combined data after global signal
                                                removal
    ========================================    =================================================
    """
    LGR.info("Applying amplitude-based T1 equilibration correction")
    RepLGR.info(
        "Global signal regression was applied to the multi-echo and optimally combined datasets."
    )
    if data_cat.shape[0] != data_optcom.shape[0]:
        raise ValueError(
            f"First dimensions of data_cat ({data_cat.shape[0]}) and "
            f"data_optcom ({data_optcom.shape[0]}) do not match"
        )
    elif data_cat.shape[1] != n_echos:
        raise ValueError(
            f"Second dimension of data_cat ({data_cat.shape[1]}) "
            f"does not match n_echos ({n_echos})"
        )
    elif data_cat.shape[2] != data_optcom.shape[1]:
        raise ValueError(
            f"Third dimension of data_cat ({data_cat.shape[2]}) does not match second dimension "
            f"of data_optcom ({data_optcom.shape[1]})"
        )

    n_vols = data_optcom.shape[-1]
    fit_vols = _get_fit_volumes(sample_mask, n_vols)
    io_generator.save_file(data_optcom, "has gs combined img")

    if dtrank is None:
        # Round because TRs are stored in headers with limited precision
        duration = round(float(n_vols * tr), 3)
        dtrank = 2 + int(duration // 150)
        if dtrank >= n_vols:
            raise ValueError(
                f"Detrending a {duration}-second scan requires {dtrank} polynomials, but there "
                f"are only {n_vols} volumes. Check that the TR ({tr}) is in seconds."
            )

    # The regression has one coefficient per polynomial, plus one for the global signal
    if sample_mask is not None and np.sum(sample_mask) <= dtrank + 1:
        raise ValueError(
            f"Global signal regression with {dtrank} polynomials requires more than "
            f"{dtrank + 1} retained volumes, but there are only {np.sum(sample_mask)}."
        )

    LGR.info(f"Detrending with Legendre polynomials up to order {dtrank - 1}")
    RepLGR.info(
        "The global signal was estimated after detrending the optimally combined data with "
        f"Legendre polynomials up to order {dtrank - 1}."
    )
    if sample_mask is not None:
        RepLGR.info(
            "The global signal regression was fit to the retained volumes and applied to "
            "every volume."
        )

    # Legendre polynomial basis for denoising
    legendre_arr = utils.create_legendre_polynomial_basis_set(n_vols, dtrank=dtrank)

    # compute mean, std, mask local to this function
    # inefficient, but makes this function a bit more modular
    temporal_mean = data_optcom[:, fit_vols].mean(axis=-1)  # temporal mean
    temporal_mean_mask = temporal_mean != 0
    temporal_mean = temporal_mean[temporal_mean_mask][:, np.newaxis]

    # Mean-center optimally combined data over time
    data_optcom_masked = data_optcom[temporal_mean_mask] - temporal_mean

    # Detrend the data using the Legendre basis functions
    optcom_fit = data_optcom_masked[:, fit_vols]
    betas = np.linalg.lstsq(legendre_arr[fit_vols, :], optcom_fit.T, rcond=None)[0]
    optcom_detr = optcom_fit - np.dot(betas.T, legendre_arr[fit_vols, :].T)

    # The spatial global signal is the minimum of the detrended data
    gs_spatial = (optcom_detr).min(axis=1)
    gs_spatial -= gs_spatial.mean()
    io_generator.save_file(gs_spatial, "gs img", mask=temporal_mean_mask)

    # Find time course of the spatial global signal, with one fit per volume
    # Make basis with the Legendre basis
    gs_ts = np.linalg.lstsq(np.atleast_2d(gs_spatial).T, data_optcom_masked, rcond=None)[0]
    gs_ts = stats.zmap(gs_ts, gs_ts[:, fit_vols], axis=None)

    glsig_df = pd.DataFrame(data=gs_ts.T, columns=["global_signal"])
    io_generator.add_df_to_file(glsig_df, "confounds tsv")
    glbase = np.atleast_2d(np.hstack([gs_ts.T, legendre_arr]))

    # Project global signal (but not Legendre bases) out of optimally combined data
    betas = np.linalg.lstsq(glbase[fit_vols, :], optcom_fit.T, rcond=None)[0]
    gs_fitted = np.dot(glbase[:, :1], betas[:1, :]).T
    data_optcom_nogs = data_optcom_masked - gs_fitted

    # Calculate the variance explained by the global signal
    varexpl = 100 * (1 - ((data_optcom_nogs[:, fit_vols] ** 2).sum() / (optcom_fit**2).sum()))
    LGR.info(f"Variance in optimally combined data explained by global signal: {varexpl:.02f}%")

    data_optcom_nogs += temporal_mean
    data_optcom_nogs = utils.unmask(data_optcom_nogs, temporal_mean_mask)
    io_generator.save_file(data_optcom_nogs, "removed gs combined img")

    # Project global signal (but not Legendre bases) out of each echo
    data_cat_nogs = data_cat.copy()  # don't overwrite data_cat
    for echo in range(n_echos):
        data_echo_masked = data_cat_nogs[temporal_mean_mask, echo, :]
        # Mean center echo's data over time
        echo_mean = data_echo_masked[:, fit_vols].mean(axis=-1, keepdims=True)
        data_echo_masked -= echo_mean

        # Fit regression, then remove global signal
        betas = np.linalg.lstsq(
            glbase[fit_vols, :],
            data_echo_masked[:, fit_vols].T,
            rcond=None,
        )[0]
        echo_nogs = data_echo_masked - np.dot(glbase[:, :1], betas[:1, :]).T + echo_mean
        data_cat_nogs[:, echo, :] = utils.unmask(echo_nogs, temporal_mean_mask)

    return data_cat_nogs, data_optcom_nogs


def minimum_image_regression(
    *,
    data_optcom: np.ndarray,
    mixing: np.ndarray,
    mask: np.ndarray,
    component_table: pd.DataFrame,
    classification_tags: list,
    io_generator: io.OutputGenerator,
    sample_mask: Optional[np.ndarray] = None,
):
    """Perform minimum image regression (MIR) to remove T1-like effects from BOLD-like components.

    While this method has not yet been described in detail in any publications,
    we recommend that users cite :footcite:t:`kundu2013integrated`.

    Parameters
    ----------
    data_optcom : (Mb x T) array_like
        Optimally combined time series data
    mixing : (T x C) array_like
        Mixing matrix for converting input data to component space, where ``C``
        is components and ``T`` is the same as in ``data_optcom``
    mask : (Mb,) array_like
        Boolean mask array
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table. One row for each component, with a column for
        each metric. The index should be the component number.
    classification_tags : :obj:`list` of :obj:`str`
        List of classification tags used in the decision tree.
        This is used to separate "accepted" and "ignored" components.
    io_generator : :obj:`tedana.io.OutputGenerator`
        The output generating object for this workflow
    sample_mask : (T,) array_like of bool or None, optional
        Temporal censoring mask (True = retained). If given, everything is estimated from
        the retained volumes, and the correction is applied to every volume.
        If None, all volumes are used. Default is None.

    Notes
    -----
    Minimum image regression operates by constructing a amplitude-normalized form of the multi-echo
    high Kappa (MEHK) time series from BOLD-like ICA components,
    and then taking the voxel-wise minimum over time.
    This "minimum map" serves as a voxel-wise estimate of the T1-like effect in the time series.
    From this minimum map, a T1-like global signal (i.e., a 1D time series) is estimated.
    The component time series in the mixing matrix are then corrected for the T1-like effect by
    regressing out the global signal time series from each.
    Finally, the multi-echo denoised (MEDN) and MEHK time series are reconstructed from the
    corrected mixing matrix and are written out to new files.

    With censoring, the means, standard deviations, minimum map, and regression
    coefficients come from the retained volumes. The global signal comes from a separate
    spatial regression for each volume, so censored volumes get a value too, without
    affecting the other volumes.

    This function writes out several files:

    ========================================    =================================================
    IOGenerator Label                           Content
    ========================================    =================================================
    "t1 like img"                               T1-like effect
    "confounds tsv"                             A "mir_global_signal" column with the time course
                                                of the T1-like effect is added to this TSV.
    "mir denoised img"                          Denoised version of T1-corrected time series
    "ICA MIR mixing tsv"                        T1 global signal-corrected mixing matrix

    if io_generator.verbose==True
    "ICA accepted mir denoised img"             T1-corrected BOLD (high-Kappa) time series
    "ICA accepted mir component weights img"    T1 global signal-corrected components
    ========================================    =================================================

    References
    ----------
    .. footbibliography::
    """
    LGR.info("Performing minimum image regression to remove spatially-diffuse noise")
    RepLGR.info(
        "Minimum image regression was then applied to the data in order to remove spatially "
        "diffuse noise \\citep{kundu2013integrated}."
    )
    if sample_mask is not None:
        RepLGR.info(
            "The minimum image regression was fit to the retained volumes and applied to "
            "every volume."
        )

    all_comps = component_table.index.values
    # Get accepted and ignored components
    # Tedana has removed the "ignored" classification,
    # so we must separate "accepted" components based on the classification tag(s).
    ignore_tags = ["low variance", "accept borderline"]
    if not any(tag in [c.lower() for c in classification_tags] for tag in ignore_tags):
        LGR.warning(
            "Decision tree does not contain classification tags indicating low variance "
            f"components ({', '.join(ignore_tags)})."
        )
        ign = np.array([], dtype=int)
    else:
        pattern = "|".join(ignore_tags)  # Create a pattern that matches any of the ignore tags

        # Select rows where the 'classification_tags' column contains any of the ignore tags
        ign = component_table[
            component_table.classification_tags.str.lower().str.contains(
                pattern, na=False, regex=True
            )
        ].index.values

    acc = component_table[component_table.classification == "accepted"].index.values
    # Ignored components are classified as "accepted", so we need to remove them from the list
    acc = sorted(np.setdiff1d(acc, ign))
    not_ign = sorted(np.setdiff1d(all_comps, ign))

    fit_vols = _get_fit_volumes(sample_mask, data_optcom.shape[-1])
    mixing_fit = mixing[fit_vols, :]
    data_optcom_masked = data_optcom[mask, :]
    optcom_fit = data_optcom_masked[:, fit_vols]
    optcom_mean = optcom_fit.mean(axis=-1)[:, np.newaxis]
    optcom_std = optcom_fit.std(axis=-1)[:, np.newaxis]

    # Compute temporal regression
    data_optcom_z = stats.zmap(data_optcom_masked, optcom_fit, axis=-1)
    optcom_fit_z = data_optcom_z[:, fit_vols]
    # component parameter estimates
    comp_pes = np.linalg.lstsq(mixing_fit, optcom_fit_z.T, rcond=None)[0].T
    # Get residuals (ignored/low-variance components and unmodeled noise)
    resid = data_optcom_z - np.dot(comp_pes[:, not_ign], mixing[:, not_ign].T)

    # Build time series of just BOLD-like components (i.e., MEHK) and save T1-like effect
    mehk_ts = np.dot(comp_pes[:, acc], mixing[:, acc].T)
    t1_map = mehk_ts[:, fit_vols].min(axis=-1)  # map of T1-like effect
    t1_map -= t1_map.mean()
    io_generator.save_file(t1_map, "t1 like img", mask=mask)
    t1_map = t1_map[:, np.newaxis]

    # Find the global signal based on the T1-like effect, with one fit per volume
    gs_ts = np.linalg.lstsq(t1_map, data_optcom_z, rcond=None)[0]
    glsig_df = pd.DataFrame(data=gs_ts.T, columns=["mir_global_signal"])
    io_generator.add_df_to_file(glsig_df, "confounds tsv")

    # Calculate the T1-like global signal
    gs_fit = gs_ts[:, fit_vols]
    gs_betas = np.linalg.lstsq(gs_fit.T, mehk_ts[:, fit_vols].T, rcond=None)[0]
    t1_gs_data = np.dot(gs_betas.T, gs_ts)

    # Calculate the variance explained by the T1-like global signal
    resid_fit = optcom_fit_z - t1_gs_data[:, fit_vols]
    varexpl = 100 * (1 - ((resid_fit**2).sum() / (optcom_fit_z**2).sum()))
    LGR.info(
        f"Variance in optimally combined data explained by T1-like global signal: {varexpl:.02f}%"
    )

    # Remove T1-like global signal from MEHK time series
    mehk_no_t1_gs = mehk_ts - t1_gs_data

    # Make denoised version of T1-corrected time series
    medn_ts = optcom_mean + ((mehk_no_t1_gs + resid) * optcom_std)
    io_generator.save_file(medn_ts, "mir denoised img", mask=mask)

    # Orthogonalize mixing matrix w.r.t. T1-GS
    mixing_betas = np.linalg.lstsq(gs_fit.T, mixing_fit, rcond=None)[0]
    mixing_not1gs = mixing.T - np.dot(mixing_betas.T, gs_ts)
    mixing_not1gs_z = stats.zmap(mixing_not1gs, mixing_not1gs[:, fit_vols], axis=-1)
    mixing_not1gs_z = np.vstack((np.atleast_2d(np.ones(max(gs_ts.shape))), gs_ts, mixing_not1gs_z))

    # Write T1-corrected components and mixing matrix
    mixing_df = pd.DataFrame(data=mixing_not1gs.T, columns=component_table["Component"].values)
    io_generator.save_file(mixing_df, "ICA MIR mixing tsv")

    if io_generator.verbose:
        hik_ts = mehk_no_t1_gs * optcom_std  # rescale
        io_generator.save_file(hik_ts, "ICA accepted mir denoised img", mask=mask)

        comp_pes_norm = np.linalg.lstsq(
            mixing_not1gs_z[:, fit_vols].T,
            optcom_fit_z.T,
            rcond=None,
        )[0].T
        io_generator.save_file(
            comp_pes_norm[:, 2:],
            "ICA accepted mir component weights img",
            mask=mask,
        )
