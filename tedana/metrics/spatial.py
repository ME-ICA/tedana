"""Spatial metrics for components."""

import logging

import numpy as np
import numpy.typing as npt
from nilearn import image
from scipy import ndimage, stats

from tedana.metrics.dependence import calculate_weights

LGR = logging.getLogger("GENERAL")

# With fewer residual degrees of freedom than this, squared t-statistics are so heavy-tailed
# that a few voxels can determine edge_t.
MIN_RESIDUAL_DOF = 10


def make_rim_mask(*, mask: npt.NDArray, n_layers: int = 1) -> npt.NDArray:
    """Identify the outer voxel layers of a mask.

    A voxel is in the rim if it is within ``n_layers`` face-connected steps of a voxel outside
    the mask.
    Voxels on the edge of the field of view count as bordering the outside.
    Voxels next to a hole in the mask are also in the rim.

    Parameters
    ----------
    mask : (X x Y x Z) array_like
        Boolean mask.
    n_layers : int, optional
        Number of voxel layers in the rim. Default is 1.

    Returns
    -------
    rim : (X x Y x Z) :obj:`numpy.ndarray`
        Boolean array that is True for voxels in the rim.
    """
    mask = np.asarray(mask).astype(bool)
    eroded = ndimage.binary_erosion(mask, iterations=n_layers, border_value=0)
    return mask & ~eroded


def calculate_edge_t(
    *,
    data_optcom: npt.NDArray,
    mixing: npt.NDArray,
    mask_img,
    n_layers: int = 1,
) -> npt.NDArray:
    """Calculate the residual-variance-scaled edge enrichment of each component map.

    For each voxel, the squared standardized parameter estimate is divided by the voxel's
    residual variance after fitting the full mixing matrix, which gives a value proportional
    to the squared t-statistic from ordinary least squares.
    ``edge_t`` is the share of this squared-t energy in the outer rim of ``mask_img``,
    divided by the rim's share of voxels.

    Parameters
    ----------
    data_optcom : (Mb x T) array_like
        Optimally combined data, already masked with ``mask_img``.
        This should include every voxel with usable data in at least one echo
        (i.e., the mask used for denoising).
        The more conservative mask used for classification leaves out much of the edge of the
        brain.
    mixing : (T x C) array_like
        Mixing matrix.
    mask_img : img_like
        Mask defining the samples in ``data_optcom``, and from which the rim is defined.
    n_layers : int, optional
        Number of voxel layers in the rim. Default is 1.

    Returns
    -------
    edge_t : (C) :obj:`numpy.ndarray`
        Edge enrichment for each component.
        Maps with no spatial structure (noise) have values near 1.
        Higher values mean that the map's energy, relative to noise, is concentrated in the
        outer rim of the mask.
        All values are NaN if the rim contains no voxels or all voxels, or if there are fewer
        than 10 residual degrees of freedom (volumes - 1 - rank of the mixing matrix).

    Notes
    -----
    Scaling by residual variance matters because voxels at the edge of the brain have much
    less residual variance than interior voxels once the components are fit.
    Without it, unstructured maps have edge enrichment values well below 1.

    The rim comes from the mask of usable data, rather than from a separate brain mask,
    because a brain mask can extend past the usable signal.
    In that case, few voxels in the brain mask's outer layer have data.
    The drawback is that voxels next to holes from signal dropout, or at the edge of the
    field of view, count as edges.
    """
    mask = np.asanyarray(image.load_img(mask_img).dataobj) > 0
    if mask.sum() != data_optcom.shape[0]:
        raise ValueError(
            f"Number of voxels in mask_img ({mask.sum()}) does not match the number of samples "
            f"in data_optcom ({data_optcom.shape[0]})."
        )

    assert data_optcom.shape[1] == mixing.shape[0]

    n_vols, n_components = mixing.shape
    mixing_z = stats.zscore(mixing, axis=0)
    residual_dof = n_vols - 1 - np.linalg.matrix_rank(mixing_z)
    if residual_dof < MIN_RESIDUAL_DOF:
        LGR.warning(
            f"edge_t needs at least {MIN_RESIDUAL_DOF} residual degrees of freedom, but there are "
            f"{residual_dof} ({n_vols} volumes and {n_components} components). Returning NaNs."
        )
        return np.full(n_components, np.nan)

    rim = make_rim_mask(mask=mask, n_layers=n_layers)[mask]

    # Residual variance of each z-scored voxel after fitting the full mixing matrix.
    # The data have unit variance and the residuals are orthogonal to the fit, so this is
    # 1 - var(fit), which can be calculated without building the voxel-by-time residuals.
    weights = calculate_weights(data_optcom=data_optcom, mixing=mixing)
    mixing_corr = (mixing_z.T @ mixing_z) / n_vols
    residual_var = 1 - np.sum((weights @ mixing_corr) * weights, axis=1)

    # Drop constant voxels (NaN) and voxels that are fit to within numerical precision
    good = residual_var > 100 * np.finfo(weights.dtype).eps
    rim = rim[good]
    if (rim.sum() == 0) or (rim.sum() == rim.size):
        LGR.warning(
            "The outer rim of the mask contains no samples or all samples, so edge_t cannot "
            "be calculated. Returning NaNs."
        )
        return np.full(n_components, np.nan)

    t_squared = weights[good] ** 2 / residual_var[good, None]
    rim_share = t_squared[rim].sum(axis=0) / t_squared.sum(axis=0)
    return rim_share / rim.mean()
