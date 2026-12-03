"""ICA and related signal decomposition methods for tedana."""

import logging
import warnings

import numpy as np
from packaging.version import Version
from robustica import RobustICA, abs_pearson_dist
from scipy import linalg, stats
from sklearn import __version__ as sklearn_version
from sklearn import manifold
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from tedana.config import (
    DEFAULT_ICA_METHOD,
    DEFAULT_N_MAX_ITER,
    DEFAULT_N_MAX_RESTART,
    DEFAULT_N_ROBUST_RUNS,
    WARN_IQ,
    WARN_N_ROBUST_RUNS,
)

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")

# Number of standard FastICA iterations before damped_fastica halves the step size
N_STANDARD_ITER = 50


def tedica(
    data,
    n_components,
    fixed_seed,
    ica_method=DEFAULT_ICA_METHOD,
    n_robust_runs=DEFAULT_N_ROBUST_RUNS,
    maxit=DEFAULT_N_MAX_ITER,
    maxrestart=DEFAULT_N_MAX_RESTART,
    n_threads=1,
):
    """Perform ICA on `data` with the user selected ica method and returns mixing matrix.

    Parameters
    ----------
    data : (Mc x T) :obj:`numpy.ndarray`
        Dimensionally reduced optimally combined functional data, where `Mc` is
        samples in classification mask, `T` is time
    n_components : :obj:`int`
        Number of components retained from PCA decomposition.
    fixed_seed : :obj:`int`
        Seed for ensuring reproducibility of ICA results.
    ica_method : :obj: `str`
        selected ICA method, can be fastica or robustica.
    n_robust_runs : :obj: `int`
        selected number of robust runs when robustica is used. Default is 30.
    maxit : :obj:`int`, optional
        Maximum number of iterations for ICA. Default is 500.
    maxrestart : :obj:`int`, optional
        Maximum number of restarted decompositions to perform with different random seeds if ICA
        fails to converge.
        ICA will stop running if there is convergence prior to reaching this limit.
        Default is 10.
    n_threads : :obj:`int`, optional
        Number of threads to use for parallel computation. Default is 1.

    Returns
    -------
    mixing : (T x C) :obj:`numpy.ndarray`
        Z-scored mixing matrix for converting input data to component space,
        where `C` is components and `T` is the same as in `data`
    fixed_seed : :obj:`int`
        Random seed from final decomposition.
    """
    warnings.filterwarnings(action="ignore", module="scipy", message="^internal gelsd")
    RepLGR.info(
        "Independent component analysis was then used to "
        "decompose the dimensionally reduced dataset."
    )

    ica_method = ica_method.lower()

    # Default r_ica results to None to avoid errors in the case of fastica
    c_labels, similarity_t_sne = None, None
    index_quality, fastica_convergence_warning_count = None, None

    if ica_method == "robustica":
        (
            mixing,
            fixed_seed,
            c_labels,
            similarity_t_sne,
            fastica_convergence_warning_count,
            index_quality,
        ) = r_ica(
            data,
            n_components=n_components,
            fixed_seed=fixed_seed,
            n_robust_runs=n_robust_runs,
            max_it=maxit,
            n_threads=n_threads,
        )
    elif ica_method == "fastica":
        mixing, fixed_seed = f_ica(
            data,
            n_components=n_components,
            fixed_seed=fixed_seed,
            maxit=maxit,
            maxrestart=maxrestart,
        )
    else:
        raise ValueError("The selected ICA method is invalid!")

    return (
        mixing,
        fixed_seed,
        c_labels,
        similarity_t_sne,
        fastica_convergence_warning_count,
        index_quality,
    )


def r_ica(data, n_components, fixed_seed, n_robust_runs, max_it, n_threads=1):
    """Perform robustica on `data` and returns mixing matrix.

    Parameters
    ----------
    data : (Mc x T) :obj:`numpy.ndarray`
        Dimensionally reduced optimally combined functional data, where `S` is
        samples in classification mask, `T` is time
    n_components : :obj:`int`
        Number of components retained from PCA decomposition.
    fixed_seed : :obj:`int`
        Seed for ensuring reproducibility of ICA results.
    n_robust_runs : :obj:`int`
        selected number of robust runs when robustica is used. Default is 30.
    maxit : :obj:`int`, optional
        Maximum number of iterations for ICA. Default is 500.
    n_threads : :obj:`int`, optional
        Number of threads to use for parallel computation. Default is 1.

    Returns
    -------
    mixing : (T x C) :obj:`numpy.ndarray`
        Z-scored mixing matrix for converting input data to component space,
        where `C` is components and `T` is the same as in `data`
    fixed_seed : :obj:`int`
        Random seed from final decomposition.
    c_labels : (n_pca_components x n_robust_runs,) :obj:`numpy.ndarray`
        A one dimensional array that has the cluster label of each run.
    similarity_t_sne : (n_pca_components x n_robust_runs,2) :obj:`numpy.ndarray`
        An array containing the 2D coordinates of projected data.
    fastica_convergence_warning_count : :obj:`int`
        The number of iterations of fastICA that failed to converge.
    index_quality : :obj:`float`
        The mean cluster index quality for robustICA.
        robustICA cites https://doi.org/10.1109/NNSP.2003.1318025 for the measure
    """
    if n_robust_runs > WARN_N_ROBUST_RUNS:
        LGR.warning(
            "The selected n_robust_runs is a very big number! The process will take a long time!"
        )

    RepLGR.info("RobustICA package was used for ICA decomposition \\citep{anglada2022robustica}.")

    if fixed_seed == -1:
        fixed_seed = np.random.randint(low=1, high=1000)

    robust_method = "DBSCAN"
    robust_ica_converged = False
    while not robust_ica_converged:
        try:
            robust_ica = RobustICA(
                n_components=n_components,
                robust_runs=n_robust_runs,
                whiten="arbitrary-variance",
                max_iter=max_it,
                random_state=fixed_seed,
                robust_dimreduce=False,
                fun="logcosh",
                robust_method=robust_method,
                n_jobs=n_threads,
            )

            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter(
                    "always", category=ConvergenceWarning
                )  # Ensure all warnings are captured
                s, mixing = robust_ica.fit_transform(data)

            # Count specific FastICA convergence warnings
            fastica_convergence_warning_count = 0
            for w in caught_warnings:
                if issubclass(
                    w.category, ConvergenceWarning
                ) and "FastICA did not converge" in str(w.message):
                    fastica_convergence_warning_count += 1

            nonconverge_message = (
                "For RobustICA, FastICA did not converge in "
                f"{fastica_convergence_warning_count} of {n_robust_runs} interations."
            )
            if fastica_convergence_warning_count / n_robust_runs > 0.25:
                LGR.warning(
                    f"{nonconverge_message} "
                    "Failing >1/4 of the time means inputted data are not appropriate for ICA. "
                    "Consider rerunning with fewer initial PCA components."
                )
            elif fastica_convergence_warning_count / n_robust_runs > 0.1:
                # Log a warning if there's non-convergence in >10% of the attempted iterations
                LGR.warning(
                    f"{nonconverge_message} "
                    "Consider rerunning with fewer initial PCA components."
                )
            elif fastica_convergence_warning_count > 0:
                # Log info if there's non-convergence in <=10% of the attempted iterations
                LGR.info(f"{nonconverge_message}")

            q = robust_ica.evaluate_clustering(
                robust_ica.S_all,
                robust_ica.clustering.labels_,
                robust_ica.signs_,
                robust_ica.orientation_,
            )
            robust_ica_converged = True

        except Exception:
            if robust_method == "DBSCAN":
                # if RobustICA failed wtih DBSCAN, run again with AgglomerativeClustering
                robust_method = "AgglomerativeClustering"
                LGR.warning(
                    "DBSCAN clustering method did not converge. "
                    "Agglomerative clustering will be tried now."
                )
            else:
                raise ValueError("RobustICA failed to converge")

    LGR.info(
        f"The {robust_method} clustering algorithm was used for clustering "
        f"components across different runs"
    )

    # Excluding outliers (cluster -1) from the index quality calculation
    index_quality = np.array(np.mean(q[q["cluster_id"] >= 0].iq))

    if index_quality < WARN_IQ:
        LGR.warning(
            f"The resultant mean Index Quality is low ({index_quality}). "
            "It is recommended to rerun the process with a different seed."
        )

    # Excluding outliers (cluster -1) when calculating the mixing matrix
    mixing = mixing[:, q["cluster_id"] >= 0]
    mixing = stats.zscore(mixing, axis=0)

    LGR.info(
        f"RobustICA with {n_robust_runs} robust runs and seed {fixed_seed} was used. "
        f"{mixing.shape[1]} components identified. "
        f"The mean Index Quality is {index_quality}."
    )

    no_outliers = np.count_nonzero(robust_ica.clustering.labels_ == -1)
    if no_outliers:
        LGR.info(
            f"The {robust_method} clustering algorithm detected outliers when clustering "
            f"components for different runs. These outliers are excluded when calculating "
            f"the index quality and the mixing matrix to maximise the robustness of the "
            f"decomposition."
        )

    c_labels = robust_ica.clustering.labels_

    perplexity = min(robust_ica.S_all.shape[1] - 1, 80)

    perplexity = perplexity - 1 if perplexity < 81 else 80

    # Configure t-SNE parameters based on sklearn version check
    # https://github.com/ME-ICA/tedana/pull/1276 for more details
    t_sne_args = {
        "n_components": 2,
        "perplexity": perplexity,
        "init": "random",
        "random_state": 10,
    }
    if Version(sklearn_version) >= Version("1.5.0"):
        t_sne_args["max_iter"] = 2500
    else:
        t_sne_args["n_iter"] = 2500

    t_sne = manifold.TSNE(**t_sne_args)
    p_dissimilarity = abs_pearson_dist(robust_ica.S_all)
    similarity_t_sne = t_sne.fit_transform(p_dissimilarity)

    return (
        mixing,
        fixed_seed,
        c_labels,
        similarity_t_sne,
        fastica_convergence_warning_count,
        index_quality,
    )


def _decorrelate(unmixing):
    """Return the orthogonal matrix closest to `unmixing`.

    This uses SVD because averaging two unmixing matrices can produce a nearly singular matrix,
    for which the eigendecomposition used by `sklearn` overflows.
    """
    u, _, vt = linalg.svd(unmixing)
    return u @ vt


def damped_fastica(
    data,
    whitening,
    seed,
    maxit,
    n_standard_iter=N_STANDARD_ITER,
    tol=1e-4,
):
    """Perform FastICA with smaller steps after the first iterations.

    Parameters
    ----------
    data : (S x T) :obj:`numpy.ndarray`
        Data to decompose, where `S` is samples and `T` is time.
    whitening : (C x T) :obj:`numpy.ndarray`
        Whitening matrix from `sklearn`'s FastICA, where `C` is components.
    seed : :obj:`int`
        Random seed for the initial unmixing matrix.
        The same seed gives the same initial matrix as `sklearn`'s FastICA.
    maxit : :obj:`int`
        Maximum number of iterations, including the standard ones.
        The step size is only halved if this is greater than `n_standard_iter`.
    n_standard_iter : :obj:`int`, optional
        Number of standard iterations to perform before halving the step size. Default is 50.
    tol : :obj:`float`, optional
        Tolerance for convergence. Default is 1e-4, as in `sklearn`.

    Returns
    -------
    mixing : (T x C) :obj:`numpy.ndarray`
        Mixing matrix, scaled so that the sources have unit variance.
    n_iter : :obj:`int`
        Number of iterations performed.
    converged : :obj:`bool`
        Whether the decomposition converged.

    Notes
    -----
    Standard FastICA can overshoot the solution, so that the components keep changing without
    settling.
    Here, each iteration after the first `n_standard_iter` only goes halfway,
    by averaging the old and new unmixing matrices.
    Convergence is still assessed with the full step, so the criterion is the same as in standard
    FastICA.
    """
    n_components = whitening.shape[0]
    whitened = whitening @ (data - data.mean(axis=0)).T * np.sqrt(data.shape[0])

    rng = np.random.RandomState(seed)
    unmixing = _decorrelate(rng.normal(size=(n_components, n_components)))
    converged = False
    for n_iter in range(1, maxit + 1):
        g = np.tanh(unmixing @ whitened)
        g_prime = 1 - np.mean(g**2, axis=1, keepdims=True)
        new_unmixing = _decorrelate(g @ whitened.T / whitened.shape[1] - g_prime * unmixing)

        # Cosine of the angle between each component's old and new unmixing weights
        cosine = np.sum(new_unmixing * unmixing, axis=1, keepdims=True)
        converged = np.max(np.abs(np.abs(cosine) - 1)) < tol
        if converged or n_iter <= n_standard_iter:
            unmixing = new_unmixing
        else:
            # The sign of a component is arbitrary, so match signs before averaging
            unmixing = _decorrelate(unmixing + np.sign(cosine) * new_unmixing)

        if converged:
            break

    mixing = linalg.pinv(unmixing @ whitening) / np.sqrt(data.shape[0])
    return mixing, n_iter, converged


def f_ica(data, n_components, fixed_seed, maxit, maxrestart):
    """Perform FastICA on `data` and returns mixing matrix.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        Dimensionally reduced optimally combined functional data, where `S` is
        samples and `T` is time
    n_components : :obj:`int`
        Number of components retained from PCA decomposition
    fixed_seed : :obj:`int`
        Seed for ensuring reproducibility of ICA results
    maxit : :obj:`int`, optional
        Maximum number of iterations for ICA. Default is 500.
    maxrestart : :obj:`int`, optional
        Maximum number of restarted decompositions to perform with different random seeds if ICA
        fails to converge.
        ICA will stop running if there is convergence prior to reaching this limit.
        Default is 10.

    Returns
    -------
    mixing : (T x C) :obj:`numpy.ndarray`
        Z-scored mixing matrix for converting input data to component space,
        where `C` is components and `T` is the same as in `data`
    fixed_seed : :obj:`int`
        Random seed from final decomposition.

    Notes
    -----
    Uses `sklearn` implementation of FastICA for decomposition.
    If it fails to converge, :func:`damped_fastica` is tried with the same seed before restarting
    with a new seed, unless `maxit` is too low for the step size to be halved.
    """
    if fixed_seed == -1:
        fixed_seed = np.random.randint(low=1, high=1000)

    for i_attempt in range(maxrestart + 1):
        ica = FastICA(
            n_components=n_components,
            algorithm="parallel",
            fun="logcosh",
            max_iter=maxit,
            random_state=fixed_seed,
        )

        with warnings.catch_warnings(record=True) as w:
            # Cause all warnings to always be triggered in order to capture
            # convergence failures.
            warnings.simplefilter("always")

            ica.fit(data)

            failed = False
            for warning in w:
                if issubclass(warning.category, ConvergenceWarning):
                    failed = True
                elif issubclass(warning.category, UserWarning):
                    LGR.warning(f"FastICA warning: {warning.message}")

            if failed:
                LGR.warning(
                    f"ICA with random seed {fixed_seed} failed to converge after {ica.n_iter_} "
                    "iterations"
                )
                if maxit > N_STANDARD_ITER:
                    LGR.info(f"Trying random seed {fixed_seed} again with smaller steps")
                    mixing, n_iter, converged = damped_fastica(
                        data,
                        whitening=ica.whitening_,
                        seed=fixed_seed,
                        maxit=maxit,
                    )
                    if converged:
                        LGR.info(
                            f"ICA with random seed {fixed_seed} and smaller steps converged "
                            f"in {n_iter} iterations"
                        )
                        RepLGR.info(
                            "Standard FastICA did not converge, so the step size was halved "
                            f"after {N_STANDARD_ITER} iterations."
                        )
                        break

                    LGR.warning(
                        f"ICA with random seed {fixed_seed} and smaller steps failed to "
                        f"converge after {n_iter} iterations"
                    )
                else:
                    mixing = ica.mixing_

                if i_attempt < maxrestart:
                    fixed_seed += 1
                    LGR.warning(f"Random seed updated to {fixed_seed}")
            else:
                LGR.info(
                    f"ICA with random seed {fixed_seed} converged in {ica.n_iter_} iterations"
                )
                mixing = ica.mixing_
                break

    mixing = stats.zscore(mixing, axis=0)
    return mixing, fixed_seed
