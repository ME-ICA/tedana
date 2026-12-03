"""Spatial metrics for components."""

import logging

import numpy as np
import numpy.typing as npt
from nilearn import image
from scipy import ndimage, stats

from tedana.metrics.dependence import calculate_weights

LGR = logging.getLogger("GENERAL")


def make_rim_mask(*, brain_mask: npt.NDArray, n_layers: int = 1) -> npt.NDArray:
    """Identify the outer voxel layers of a brain mask.

    A voxel is in the rim if it is within ``n_layers`` face-connected steps of a voxel outside
    the brain mask.
    Voxels on the edge of the field of view count as bordering the outside.

    Parameters
    ----------
    brain_mask : (X x Y x Z) array_like
        Boolean brain mask.
    n_layers : int, optional
        Number of voxel layers in the rim. Default is 1.

    Returns
    -------
    rim : (X x Y x Z) :obj:`numpy.ndarray`
        Boolean array that is True for voxels in the rim.
    """
    brain_mask = np.asarray(brain_mask).astype(bool)
    eroded = ndimage.binary_erosion(brain_mask, iterations=n_layers, border_value=0)
    return brain_mask & ~eroded


def calculate_edge_t(
    *,
    data_optcom: npt.NDArray,
    mixing: npt.NDArray,
    mask_img,
    brain_mask_img,
    n_layers: int = 1,
) -> npt.NDArray:
    """Calculate the residual-variance-scaled edge enrichment of each component map.

    For each voxel, the squared standardized parameter estimate is divided by the voxel's
    residual variance after fitting the full mixing matrix, which gives a value proportional
    to the squared t-statistic.
    ``edge_t`` is the share of this squared-t energy in the outer rim of the brain mask,
    divided by the rim's share of voxels.

    Parameters
    ----------
    data_optcom : (Mb x T) array_like
        Optimally combined data, already masked with ``mask_img``.
        This should include every voxel with usable data in at least one echo
        (i.e., the mask used for denoising).
        The more conservative mask used for classification leaves out much of the edge of the
        brain, so it would leave few voxels in the rim.
    mixing : (T x C) array_like
        Mixing matrix.
    mask_img : img_like
        Mask defining the samples in ``data_optcom``.
    brain_mask_img : img_like
        Brain mask from which the rim is defined.
        Usually the base mask of the workflow, which contains ``mask_img``.
        Using the base mask, rather than the adaptive mask, means that holes from signal
        dropout do not count as edges.
    n_layers : int, optional
        Number of voxel layers in the rim. Default is 1.

    Returns
    -------
    edge_t : (C) :obj:`numpy.ndarray`
        Edge enrichment for each component.
        Maps with no spatial structure (noise) have values near 1.
        Higher values mean that the map's energy, relative to noise, is concentrated in the
        outer rim of the brain.

    Notes
    -----
    Scaling by residual variance matters because voxels at the edge of the brain have much
    less residual variance than interior voxels once the components are fit.
    Without it, unstructured maps have edge enrichment values well below 1.
    """
    mask = np.asanyarray(image.load_img(mask_img).dataobj) > 0
    brain_img = image.load_img(brain_mask_img)
    brain = np.asanyarray(brain_img.dataobj) > 0
    if mask.shape != brain.shape:
        raise ValueError(
            f"Shapes of mask_img {mask.shape} and brain_mask_img {brain.shape} do not match."
        )

    if mask.sum() != data_optcom.shape[0]:
        raise ValueError(
            f"Number of voxels in mask_img ({mask.sum()}) does not match the number of samples "
            f"in data_optcom ({data_optcom.shape[0]})."
        )

    assert data_optcom.shape[1] == mixing.shape[0]

    rim = make_rim_mask(brain_mask=brain, n_layers=n_layers)[mask]

    # Residual variance of each z-scored voxel after fitting the full mixing matrix
    weights = calculate_weights(data_optcom=data_optcom, mixing=mixing)
    data_z = stats.zscore(data_optcom, axis=-1)
    mixing_z = stats.zscore(mixing, axis=0)
    residual_var = np.var(data_z - weights @ mixing_z.T, axis=-1)

    good = np.isfinite(residual_var) & (residual_var > 0) & np.all(np.isfinite(weights), axis=1)
    rim = rim[good]
    n_components = mixing.shape[1]
    if (rim.sum() == 0) or (rim.sum() == rim.size):
        LGR.warning(
            "The brain-mask rim contains no samples or all samples, so edge_t cannot be "
            "calculated. Returning NaNs."
        )
        return np.full(n_components, np.nan)

    t_squared = weights[good] ** 2 / residual_var[good, None]
    rim_share = t_squared[rim].sum(axis=0) / t_squared.sum(axis=0)
    return rim_share / rim.mean()
