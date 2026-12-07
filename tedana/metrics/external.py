"""Metrics based on fits of component time series to external time series."""

import inspect
import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from tedana import utils
from tedana.metrics._utils import phase_randomize
from tedana.stats import fit_model

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


class RegressError(Exception):
    """Passes errors that are raised when `validate_extern_regress` fails."""

    pass


def load_validate_external_regressors(
    *,
    external_regressors: str,
    external_regressor_config: Dict,
    n_vols: int,
    dummy_scans: int,
) -> Tuple[pd.DataFrame, Dict]:
    """Load and validate external regressors and descriptors in dictionary.

    Parameters
    ----------
    external_regressors: :obj:`str`
        Path and name of tsv file that includes external regressor time series
    external_regressor_config: :obj:`dict`
        A dictionary with info for fitting external regressors to component time series
    n_vols: :obj:`int`
        Number of timepoints in the fMRI time series.
    dummy_scans: :obj:`int`
        Number of dummy scans in the fMRI time series.

    Returns
    -------
    external_regressors: :obj:`pandas.DataFrame`
        Each column is a labelled regressor and the number of rows should
        match the number of timepoints in the fMRI time series
    external_regressor_config: :obj:`dict`
        A validated dictionary with info for fitting external regressors to component time series.
        If regex patterns like '^mot_.*$' are used to define regressor names,
        this is replaced with a list of the match column names used in external_regressors
    """
    try:
        external_regressors = pd.read_table(external_regressors)
    except FileNotFoundError:
        raise ValueError(f"Cannot load tsv file with external regressors: {external_regressors}")

    external_regressors, external_regressor_config = validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=dummy_scans,
    )

    return external_regressors, external_regressor_config


def validate_extern_regress(
    *,
    external_regressors: pd.DataFrame,
    external_regressor_config: List[Dict],
    n_vols: int,
    dummy_scans: int,
) -> List[Dict]:
    """Confirm external regressor dictionary matches data and expands regular expressions.

    Most keys in external_regressor_config are valided in component_selector.validate_tree
    which is run when a component selector object is initialized.
    This function validates external_regressor_config against the dataset-specific
    external_regressors time series.
    If the config names specific column labels with the f_stats_partial_models key,
    then this confirms those column labels are used in external_regressors
    Also checks if the number of time points in the external regressors matches
    the number of time point in the fMRI data.

    Parameters
    ----------
    external_regressors : :obj:`pandas.DataFrame`
        Each column is a labelled regressor and the number of rows should
        match the number of timepoints in the fMRI time series
    external_regressor_config : :obj:`list[dict]`
        Information describing the external regressors and
        method to use for fitting and statistical tests.
        Each element in the list is a dict defining the regressors
        and statistical models for a test.
    n_vols : :obj:`int`
        The number of time points in the fMRI time series.
    dummy_scans : :obj:`int`
        The number of dummy scans in the fMRI time series.

    Returns
    -------
    external_regressor_config: :obj:`list[dict]`
        A validated list of dictionaries with info for fitting external regressors
        to component time series.
        If regex patterns like '^mot_.*$' are used to define regressor names,
        these are replaced with a list of the matching column names used in external_regressors

    Raises
    ------
    RegressorError if any validation test fails
    """
    # err_msg is used to collect all errors in validation rather than require this to be run
    # multiple times to see all validation errors.
    # Will either collect errors and raise at the end of the function
    # or raise errors that prevent the rest of the function from completing
    err_msg = ""

    external_regressor_names = set(external_regressors.columns)

    def expand_regress_regex(regressor_templates, external_regressor_names, err_msg):
        """Match or regex expand regressor names from config."""
        expanded_regressor_names = set()
        for tmp_regressor_name in regressor_templates:
            # If a regressor name is a regular expression, use re to match and expand
            # by comparing to regressor names in external_regressor_names.
            if tmp_regressor_name.startswith("^"):
                expanded_names = [
                    reg_name
                    for reg_name in external_regressor_names
                    if re.match(tmp_regressor_name, reg_name, re.IGNORECASE)
                ]
                if not expanded_names:
                    err_msg += (
                        "No external regressor labels matching "
                        f"regular expression '{tmp_regressor_name}' found.\n"
                    )
                else:
                    expanded_regressor_names.update(set(expanded_names))
            else:
                # If a regressor name is a string, check if it is in external_regressor_names
                if tmp_regressor_name in external_regressor_names:
                    expanded_regressor_names.add(tmp_regressor_name)
                else:
                    err_msg += (
                        f"No external regressor matching '{tmp_regressor_name}' was found.\n"
                    )
        return expanded_regressor_names, err_msg

    # Expanding the regressors used for each model
    all_regressor_names = set()
    for config_idx in range(len(external_regressor_config)):
        expanded_regressor_names, err_msg = expand_regress_regex(
            external_regressor_config[config_idx]["regressors"], external_regressor_names, err_msg
        )
        reused_regressors = all_regressor_names.intersection(expanded_regressor_names)
        if reused_regressors:
            LGR.warning(
                f"{list(reused_regressors).sort()} used in "
                "more than one external regressor model"
            )
        all_regressor_names.update(expanded_regressor_names)
        external_regressor_config[config_idx]["regressors"] = sorted(expanded_regressor_names)

    extra_names = set(external_regressor_names) - all_regressor_names
    if extra_names:
        LGR.warning(
            "User-provided external_regressors include columns not used in any "
            f"external regressor model: {sorted(extra_names)}"
        )

    nan_columns = []
    for column in external_regressor_names:
        if external_regressors[column].isna().values.any():
            nan_columns.append(column)

    if nan_columns:
        LGR.warning(
            f"External regressors include columns with NaN values: {sorted(nan_columns)}. "
            "These will be backfilled with the nearest non-NaN value."
        )
        external_regressors = external_regressors.bfill(axis=0)
        # Also ffill just in case there are NaNs at the end of the time series
        external_regressors = external_regressors.ffill(axis=0)

    # If a model includes specifications for partial regressors, expand them
    for config_idx in range(len(external_regressor_config)):
        if "partial_models" in external_regressor_config[config_idx].keys():
            if not isinstance(external_regressor_config[config_idx]["partial_models"], type(None)):
                part_model_regress_names = set()
                for part_model in external_regressor_config[config_idx]["partial_models"].keys():
                    expanded_regressor_names, err_msg = expand_regress_regex(
                        external_regressor_config[config_idx]["partial_models"][part_model],
                        external_regressor_names,
                        err_msg,
                    )
                    reused_regressors = part_model_regress_names.intersection(
                        expanded_regressor_names
                    )
                    if reused_regressors:
                        LGR.warning(
                            f"{sorted(reused_regressors)} used in "
                            "more than one partial regressor model for "
                            f"{external_regressor_config[config_idx]['regress_ID']}"
                        )
                    part_model_regress_names.update(expanded_regressor_names)
                    external_regressor_config[config_idx]["partial_models"][part_model] = sorted(
                        expanded_regressor_names
                    )
                extra_names = part_model_regress_names - set(
                    external_regressor_config[config_idx]["regressors"]
                )
                if extra_names:
                    err_msg += (
                        f"Partial models in {external_regressor_config[config_idx]['regress_ID']} "
                        "include regressors that are excluded from its full model: "
                        f"{sorted(extra_names)}\n"
                    )

    if len(external_regressors.index) != n_vols:
        if len(external_regressors.index) == (n_vols + dummy_scans):
            LGR.warning(
                "External regressors have the same number of timepoints as the fMRI data, "
                "but dummy scans are included in the fMRI data. "
                "tedana will remove the dummy scans from the external regressors."
            )
            external_regressors = external_regressors.iloc[dummy_scans:]
        else:
            err_msg += (
                f"External regressors have {len(external_regressors.index)} timepoints "
                f"while fMRI data have {n_vols} timepoints.\n"
            )

    if err_msg:
        raise RegressError(err_msg)

    return external_regressors, external_regressor_config


def fit_regressors(
    component_table: pd.DataFrame,
    external_regressors: pd.DataFrame,
    external_regressor_config: List[Dict],
    mixing: npt.NDArray,
    seed: int = 0,
    tr: Optional[float] = None,
) -> pd.DataFrame:
    """Fit regressors to the mixing matrix.

    Uses correlation or F statistics in a linear model depending on the calc_stats
    value in external_regressor_config

    Parameters
    ----------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table. One row for each component,
        with a column for each metric. The index is the component number.
    external_regressors : (T x R) :obj:`pandas.DataFrame`
        Each column is a labelled regressor and the number of rows should
        match the number of timepoints in the fMRI time series
    external_regressor_config : :obj:`list[dict]`
        Information describing the external regressors and
        method to use for fitting and statistical tests
    mixing : (T x C) array_like
        Mixing matrix for converting input data to component space,
        where `C` is components and `T` is the same as in `data_cat`
    seed : :obj:`int`, optional
        Random seed for external metrics that use random sampling. Default is 0.
    tr : :obj:`float` or None, optional
        Repetition time, in seconds. Required when ``"detrend"`` is True for any model in
        ``external_regressor_config``, because the number of detrending regressors is then
        based on the scan duration. Default is None.

    Returns
    -------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table.
        Same as inputted, with added columns for metrics related to the external regressor fits
    """
    n_vols = mixing.shape[0]

    # For every model (i.e. nuisance and task) in external_regressor_config
    # setup and run fit_mixing_to_regressors to add columns to component_table
    for config_idx in range(len(external_regressor_config)):
        regress_id = external_regressor_config[config_idx]["regress_ID"]
        # If the number of detrending regressors is specified, then use it.
        # If detrend is True, then choose the number from the scan duration.
        if external_regressor_config[config_idx]["detrend"] is True:
            legendre_arr = utils.create_legendre_polynomial_basis_set(
                n_vols,
                dtrank=utils.get_legendre_dtrank(n_vols, tr),
            )
            LGR.info(
                f"External regressors fit for {regress_id} includes detrending with "
                f"{legendre_arr.shape[1]} Legendre Polynomial regressors."
            )

        elif (
            isinstance(external_regressor_config[config_idx]["detrend"], int)
            and external_regressor_config[config_idx]["detrend"] > 0
        ):
            legendre_arr = utils.create_legendre_polynomial_basis_set(
                n_vols, dtrank=external_regressor_config[config_idx]["detrend"]
            )
            LGR.info(
                f"External regressors fit for {regress_id} includes detrending with "
                f"{legendre_arr.shape[1]} Legendre Polynomial regressors."
            )
        else:
            LGR.warning(
                f"External regressor for {regress_id} fitted without detrending fMRI time series. "
                "Only removing mean"
            )
            legendre_arr = utils.create_legendre_polynomial_basis_set(n_vols, dtrank=1)

        detrend_labels = []
        for label_idx in range(legendre_arr.shape[1]):
            detrend_labels.append(f"baseline {label_idx}")
        detrend_regressors = pd.DataFrame(data=legendre_arr, columns=detrend_labels)

        statistic = external_regressor_config[config_idx]["statistic"].lower()
        handler = STATISTIC_HANDLERS.get(statistic)
        if handler is None:
            # This should already be validated by this point, but keeping the catch clause here
            # since this would otherwise just return component_table with no changes, which would
            # make a hard-to-track error
            raise ValueError(
                f"statistic for {regress_id} external regressors in decision tree is "
                f"{statistic}, "
                "which is not valid."
            )
        handler_kwargs = {}
        if "seed" in inspect.signature(handler).parameters:
            handler_kwargs["seed"] = seed
        component_table = handler(
            component_table,
            external_regressors,
            external_regressor_config[config_idx],
            mixing,
            detrend_regressors,
            **handler_kwargs,
        )

    return component_table


def fit_mixing_to_regressors(
    component_table: pd.DataFrame,
    external_regressors: pd.DataFrame,
    external_regressor_config: Dict,
    mixing: npt.NDArray,
    detrend_regressors: pd.DataFrame,
) -> pd.DataFrame:
    """Compute Linear Model and calculate F statistics and P values for combinations of regressors.

    Equation: Y = XB + E
    - Y = each ICA component (mixing)
    - X = Design (Regressor) matrix (subsets of noise_regress_table)
    - B = Weighting Factors (solving for B)
    - E = errors (Y - Y_pred OR Y - XB)

    Parameters
    ----------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table.
        One row for each component, with a column for each metric.
        The index is the component number.
    external_regressors : :obj:`pandas.DataFrame`
        Each column is a labelled regressor and the number of rows should
        match the number of timepoints in the fMRI time series
    external_regressor_config : :obj:`dict`
        Information describing the external regressors and
        method to use for fitting and statistical tests.
        In other functions this is a list[dict] but here it is a
        single dict which is one element in the list[dict]
    mixing : (T x C) array_like
        Mixing matrix for converting input data to component space,
        where `C` is components and `T` is the same as in `data_cat`
    detrend_regressors: (n_vols x polort) :obj:`pandas.DataFrame`
        Dataframe containing the detrending regressor time series

    Returns
    -------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table.
        Same as inputted, with added columns for metrics related to external regressor fits.
        New columns for F, R2, and p values for the full model and all partial models.
        Names are "Fstat Full Model", "pval Full Model", "R2stat Full Model",
        and "Full" is replaced by the partial model name for each partial model
    """
    regress_id = external_regressor_config["regress_ID"]
    LGR.info(f"Running fit_mixing_to_regressors for {regress_id}")
    LGR.info(f"ICA matrix has {mixing.shape[0]} time points and {mixing.shape[1]} components")

    # regressor_models is a dictionary of all the models that will be fit to the mixing matrix
    #  It will always include 'base' which is just the polort detrending regressors and
    #  'full' which is all relevant regressors including the detrending regressors
    #  For F statistics, the other models need for tests are those that include everything
    #  EXCEPT the category of interest. For example, there will also be a field for "no Motion"
    #  which contains all regressors in the full model except those that model motion
    regressor_models = build_fstat_regressor_models(
        external_regressors, external_regressor_config, detrend_regressors
    )

    # This is the test for the fit of the full model vs the polort detrending baseline
    # The outputs will be what we use to decide which components to reject
    betas_full, f_vals_tmp, p_vals_tmp, r2_vals_tmp = fit_model_with_stats(
        y=mixing, regressor_models=regressor_models, base_label="base"
    )

    # TODO beta_full_model are the fits to all external regressors and might be useful to save
    # TODO Also consider saving regressor_models or the detrending regressors
    # betas_full_model = pd.DataFrame(
    #     data=betas_full.T,
    #     columns=np.concatenate(
    #         (np.array(detrend_regressors.columns), np.array(exte rnal_regressors.columns))
    #     ),
    # )
    f_vals = pd.DataFrame(data=f_vals_tmp, columns=[f"Fstat {regress_id} model"])
    p_vals = pd.DataFrame(data=p_vals_tmp, columns=[f"pval {regress_id} model"])
    r2_vals = pd.DataFrame(data=r2_vals_tmp, columns=[f"R2stat {regress_id} model"])

    # Test the fits between the full model and the full model excluding one category of regressor
    if "partial_models" in external_regressor_config.keys():
        for pmodel in external_regressor_config["partial_models"].keys():
            _, f_vals_tmp, p_vals_tmp, r2_vals_tmp = fit_model_with_stats(
                mixing, regressor_models, f"no {pmodel}"
            )
            f_vals[f"Fstat {regress_id} {pmodel} partial model"] = f_vals_tmp
            p_vals[f"pval {regress_id} {pmodel} partial model"] = p_vals_tmp
            r2_vals[f"R2stat {regress_id} {pmodel} partial model"] = r2_vals_tmp

    # Add all F p and R2 statistics to component_table
    component_table = pd.concat((component_table, f_vals, p_vals, r2_vals), axis=1)

    return component_table


def build_fstat_regressor_models(
    external_regressors: pd.DataFrame,
    external_regressor_config: Dict,
    detrend_regressors: pd.DataFrame,
) -> Dict:
    """Combine detrending all or subsets of external regressors to make models to fit and test.

    Parameters
    ----------
    external_regressors : :obj:`pandas.DataFrame`
        Each column is a labelled regressor and the number of rows should
        match the number of timepoints in the fMRI time series
    external_regressor_config : :obj:`dict`
        Information describing the external regressors and
        method to use for fitting and statistical tests.
        In other functions this is a list[dict] but here it is a
        single dict which is one element in the list[dict]
    detrend_regressors: (n_vols x polort) :obj:`pandas.DataFrame`
        Dataframe containing the detrending regressor time series

    Returns
    -------
    regressor_models: :obj:`dict`
        Each element in the dictionary is a numpy array defining the regressors in a
        regressor model.
        The models that are always included are 'base' which is just the detrending regressors,
        and 'full' which is all user-provided external regressors and the detrending regressors.
        If partial models are named in external_regressor_config["f_stats_partial_models"],
        then each of those will have a dictionary element named "no" then model name and the
        regressors included will be everything except the specified regressors.
        That is "no motion" will include all regressors except the motion regressors.
        This is for the F test which compares the variance explained with the full model to the
        variance explained if the regressors-of-interest for the partial model are removed.
    """
    regress_id = external_regressor_config["regress_ID"]
    # The category titles to group each regressor
    if "partial_models" in external_regressor_config:
        partial_models = external_regressor_config["partial_models"].keys()
    else:
        partial_models = []

    # All regressor labels for the full model
    regressor_labels = set(external_regressor_config["regressors"])

    detrend_regressors_arr = detrend_regressors.to_numpy()
    regressor_models = {"base": detrend_regressors_arr}
    LGR.info(f"Size for base regressor model for {regress_id}: {regressor_models['base'].shape}")

    regressor_models["full"] = detrend_regressors_arr
    for keep_label in regressor_labels:
        regressor_models["full"] = np.concatenate(
            (
                regressor_models["full"],
                np.atleast_2d(stats.zscore(external_regressors[keep_label].to_numpy(), axis=0)).T,
            ),
            axis=1,
        )
    regressor_labels.update(set(detrend_regressors.columns))
    # regressor_models["full"] = np.concatenate(
    #     (detrend_regressors_arr, stats.zscore(external_regressors.to_numpy(), axis=0)), axis=1
    # )
    LGR.info(f"Size for full regressor model for {regress_id}: {regressor_models['full'].shape}")
    LGR.info(f"Regressors in full model for {regress_id}: {sorted(set(regressor_labels))}")

    for pmodel in partial_models:
        # For F statistics, the other models to test are those that include everything EXCEPT
        # the category of interest
        # That is "no motion" should contain the full model excluding motion regressors
        keep_labels = set(external_regressor_config["regressors"]) - set(
            external_regressor_config["partial_models"][pmodel]
        )
        no_pmodel = f"no {pmodel}"
        regressor_models[no_pmodel] = detrend_regressors_arr
        for keep_label in keep_labels:
            regressor_models[no_pmodel] = np.concatenate(
                (
                    regressor_models[no_pmodel],
                    np.atleast_2d(
                        stats.zscore(external_regressors[keep_label].to_numpy(), axis=0)
                    ).T,
                ),
                axis=1,
            )
        keep_labels.update(set(detrend_regressors.columns))
        LGR.info(
            f"Size of external regressor partial model '{no_pmodel}': "
            f"{regressor_models[no_pmodel].shape}"
        )
        LGR.info(
            "Regressors in partial model (everything but regressors of interest) "
            f"'{no_pmodel}': {sorted(keep_labels)}"
        )

    return regressor_models


def fit_model_with_stats(
    y: npt.NDArray, regressor_models: Dict, base_label: str, full_label: str = "full"
) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Fit full and partial models and calculate F stats, R2, and p values.

    Math from page 11-14 of https://afni.nimh.nih.gov/pub/dist/doc/manual/3dDeconvolve.pdf
    Calculates Y=betas*X + error for the base and the full model
    F = ((SSE_base-SSE_full)/(DF_base-DF_full)) / (SSE_full/DF_full)
    DF = degrees of freedom
    SSE = sum of squares error

    Parameters
    ----------
    y : (T X C) :obj:`numpy.ndarray`
        Time by mixing matrix components for the time series for fitting
    regressor_models: :obj:`dict`
        Each element in the dictionary is a numpy array defining the regressors in a
        regressor model.
        Inclues 'full', 'base' and partial models.
    base_label : :obj:`str`
        The base model to compare the full model against.
        For F stat for the full model, this should be 'base'.
        For partial models, this should be the name of the partial model (i.e. "no motion").
    full_label : :obj:`str`
        The full model to use.
        Default="full".
        "full" is expected if the goal is to compare all nuissance regressors to a base model.
        "task_keep" for the special case of fitting pre-defined task-locked regressors.

    Returns
    -------
    betas_full : (C x R) :obj:`numpy.ndarray`
        The beta fits for the full model (components x regressors)
    f_vals : (C x M) :obj:`numpy.ndarray`
        The F statistics for the fits to the full and partial models
    p_vals : (C x M) :obj:`numpy.ndarray`
        The p values for the fits to the full and partial models
    r2_vals : (C x M) :obj:`numpy.ndarray`
        The R2 statistics for the fits to the full and partial models
    """
    betas_base, sse_base, df_base = fit_model(regressor_models[base_label], y)
    betas_full, sse_full, df_full = fit_model(regressor_models[full_label], y)

    # larger sample variance / smaller sample variance (F = (SSE1 – SSE2 / m) / SSE2 / n-k,
    # where SSE = residual sum of squares, m = number of restrictions and k = number of
    # independent variables) -> the 'm' restrictions in this case is the DOF range between
    # the base - full model, the 'n-k' is the number of DOF (independent variables/timepoints)
    # from the fully-fitted model
    f_vals = np.divide((sse_base - sse_full) / (df_base - df_full), (sse_full / df_full))
    # cumulative distribution (FX(x) = P(X<=x), X = real-valued variable, x=probable variable
    # within distribution) of the F-values + extra parameters to shape the range of the
    # distribution values (range: start = DOF_base (unfitted) -
    #       DOF_Full (fitted with full model), end = DOF_Full)
    p_vals = 1 - stats.f.cdf(f_vals, df_base - df_full, df_full)
    # estimate proportion of variance (R2-squared fit) by SSE full [fully fitted]
    # (sum of 1st errors) / SSE base [non-fitted] (sum of 2nd errors) ... and subtracting
    # the error ratio from 1: R² = SSR (fitted model)/SST(total or model base) =
    # Σ (Y_pred-Y_actual)**2 / Σ (Y_pred-Y_actual)**2
    r2_vals = 1 - np.divide(sse_full, sse_base)

    return betas_full, f_vals, p_vals, r2_vals


def compute_external_regressor_correlations(
    external_regressors: pd.DataFrame,
    mixing: pd.DataFrame,
) -> pd.DataFrame:
    """Compute correlations between external regressors and ICA component time series.

    Parameters
    ----------
    external_regressors : (T x E) :obj:`pandas.DataFrame`
        External regressors, where T is the number of time points
        and E is the number of external regressors.
    mixing : (T x C) :obj:`pandas.DataFrame`
        ICA mixing matrix, where T is the number of time points
        and C is the number of components.

    Returns
    -------
    correlation_df : (E x C) :obj:`pandas.DataFrame`
        A DataFrame where rows are external regressor names, columns are component names,
        and values are the Pearson correlation coefficients.
    """
    if not isinstance(external_regressors, pd.DataFrame) or not isinstance(mixing, pd.DataFrame):
        raise ValueError("Both inputs must be pandas DataFrames.")

    if external_regressors.shape[0] != mixing.shape[0]:
        raise ValueError("DataFrames must have the same number of rows (time points).")

    # Identify regressors/components that will yield non-finite correlations
    # (e.g., constant or non-finite time series).
    problematic_external: list[str] = []
    for col in external_regressors.columns:
        series = external_regressors[col].to_numpy(dtype=float)
        if not np.isfinite(series).all():
            problematic_external.append(f"{col} (non-finite values)")
        elif np.nanstd(series) == 0:
            problematic_external.append(f"{col} (zero variance)")

    problematic_mixing: list[str] = []
    for col in mixing.columns:
        series = mixing[col].to_numpy(dtype=float)
        if not np.isfinite(series).all():
            problematic_mixing.append(f"{col} (non-finite values)")
        elif np.nanstd(series) == 0:
            problematic_mixing.append(f"{col} (zero variance)")

    if problematic_external or problematic_mixing:
        msg_parts = [
            "Non-finite correlations may occur due to constant or non-finite time series.",
        ]
        if problematic_external:
            msg_parts.append(
                "External regressors: " + ", ".join(sorted(problematic_external)) + "."
            )
        if problematic_mixing:
            msg_parts.append("ICA components: " + ", ".join(sorted(problematic_mixing)) + ".")
        LGR.warning(" ".join(msg_parts))

    # Convert DataFrames to numpy arrays
    arr_regressors = external_regressors.values
    arr_mixing = mixing.values

    # Concatenate arrays column-wise
    # This creates an array where the first external_regressors.shape[1] columns
    # are from external_regressors and the subsequent columns are from mixing.
    combined_arr = np.hstack((arr_regressors, arr_mixing))

    # Calculate the full correlation matrix.
    # np.corrcoef expects variables as rows, so we transpose combined_arr.
    full_corr_matrix = np.corrcoef(combined_arr.T)

    # Extract the part of the matrix that corresponds to correlations
    # between columns of external_regressors and columns of mixing.
    num_regressors = external_regressors.shape[1]
    cross_corr_matrix = full_corr_matrix[:num_regressors, num_regressors:]

    # Convert the result back to a DataFrame with appropriate labels
    correlation_df = pd.DataFrame(
        cross_corr_matrix,
        index=external_regressors.columns,
        columns=mixing.columns,
    )

    return correlation_df


def calculate_max_rp_corr(
    *,
    mixing: np.ndarray,
    regressors: np.ndarray,
    seed: Optional[int] = 0,
    n_splits: int = 1000,
) -> np.ndarray:
    """Calculate the maximum regressor-correlation (max_rp_corr) for each component.

    Computes the mean, over 1000 random 90%-subsamples of timepoints, of the
    maximum absolute Pearson correlation between each component time series and
    a 6*N-regressor model built from N input regressors (raw N parameters, their
    derivatives, and both sets time-shifted ±1 TR).  Correlations are computed for
    the raw time series and their element-wise squares, giving 12*N total
    comparisons per split.

    Parameters
    ----------
    mixing : (T x C) array_like
        ICA mixing matrix where T is time points and C is components.
    regressors : (T x N) array_like
        Regressor time series with T timepoints and N columns.
    seed : int or None, optional
        Seed for the random subsampling. The default is 0 for reproducible
        results. Set to None or -1 for stochastic sampling.
    n_splits : int, optional
        Number of random 90% subsamples. Default is 1000.

    Returns
    -------
    max_rp_corr : (C,) numpy.ndarray
        Maximum regressor-correlation score for each component.
        Values are in [0, 1].

    Notes
    -----
    This metric is taken from ICA-AROMA :footcite:p:`pruim2015ica`,
    but the corresponding classification step cannot be reproduced within tedana,
    as ICA-AROMA combines this metric with its "edge fraction" metric,
    which has not been implemented in tedana.
    As such, any decision-tree thresholds based on this metric must be considered experimental.

    The expanded regressor model has ``6 * N`` columns before squared comparisons.

    Raises
    ------
    ValueError
        If ``regressors`` is not 2-D or its row count does not match ``mixing``.

    References
    ----------
    .. footbibliography::
    """
    mixing = np.asarray(mixing, dtype=float)
    rp = np.asarray(regressors, dtype=float)

    if rp.ndim != 2:
        raise ValueError(f"regressors must be a 2-D array, got shape {rp.shape}")

    if rp.shape[0] != mixing.shape[0]:
        raise ValueError(
            f"Number of rows in mixing ({mixing.shape[0]}) does not match "
            f"number of rows in regressors ({rp.shape[0]})."
        )

    _, n_params = rp.shape

    # Derivatives (zero-padded at t=0)
    rp_der = np.vstack((np.zeros(n_params), np.diff(rp, axis=0)))
    rp2 = np.hstack((rp, rp_der))

    # Time-shifted versions (±1 TR, zero-padded at boundaries)
    rp2_1fw = np.vstack((np.zeros(2 * n_params), rp2[:-1]))
    rp2_1bw = np.vstack((rp2[1:], np.zeros(2 * n_params)))
    rp_model = np.hstack((rp2, rp2_1fw, rp2_1bw))  # (T, 6 * n_params)

    n_volumes, n_components = mixing.shape
    n_rows_to_choose = int(round(0.9 * n_volumes))
    seed = None if seed == -1 else seed
    rng = np.random.default_rng(seed)

    max_correlations = np.empty((n_splits, n_components))
    for i_split in range(n_splits):
        chosen_rows = rng.choice(n_volumes, size=n_rows_to_choose, replace=False)

        correl_nonsquared = utils.cross_correlation(mixing[chosen_rows], rp_model[chosen_rows])
        correl_squared = utils.cross_correlation(
            mixing[chosen_rows] ** 2, rp_model[chosen_rows] ** 2
        )
        correl_both = np.hstack((correl_squared, correl_nonsquared))
        max_correlations[i_split] = np.nanmax(np.abs(correl_both), axis=1)

    max_rp_corr = np.nanmean(max_correlations, axis=0)
    return max_rp_corr


def calculate_max_rp_corr_chance(
    *,
    mixing: np.ndarray,
    regressors: np.ndarray,
    detrend_basis: Optional[np.ndarray] = None,
    n_null: int = 200,
    n_splits: int = 20,
    percentile: float = 99,
    seed: Optional[int] = 0,
) -> np.ndarray:
    """Estimate the chance level of max_rp_corr for each component.

    Two nulls are built, and the chance level is the larger of their percentiles:

    1. Circular shifts of the regressors. The raw regressors are shifted by a random offset
       (at least 10% of the scan from zero) and then detrended again, so the shifted series
       look like the observed ones: the jump at the wrap point is detrended along with the rest.
    2. Phase-randomized copies of each component time series, with the regressors fixed.
       Each copy keeps the component's power spectrum but not its timing.

    :func:`calculate_max_rp_corr` is computed for every null, with fewer random subsamples.

    Parameters
    ----------
    mixing : (T x C) array_like
        Component time series, already detrended if the observed metric was.
    regressors : (T x N) array_like
        Raw (not detrended) regressor time series.
    detrend_basis : (T x P) array_like or None, optional
        Basis used to detrend the regressors and the phase-randomized components, the same one
        applied before the observed metric was computed. None means only the mean is removed.
        Default is None.
    n_null : int, optional
        Number of nulls of each kind. Default is 200.
    n_splits : int, optional
        Number of random 90% subsamples per null. Default is 20.
    percentile : float, optional
        Percentile of each null distribution. Default is 99.
    seed : int or None, optional
        Random seed. Default is 0. Set to None or -1 for stochastic sampling.

    Returns
    -------
    chance : (C,) numpy.ndarray
        Chance level of max_rp_corr for each component.

    Notes
    -----
    Slowly varying component time series and slowly drifting motion traces are correlated
    by chance far more often than white series are, so a fixed cutoff such as 0.5 does not
    have a fixed false-positive rate.
    Neither null alone is exact when both series wander like random walks.
    In simulations with 200-300 volumes, the 99th percentile of shifts of the already
    detrended regressors was exceeded by 8-15% of unrelated components;
    each null used here was exceeded by 3-5%, and the larger of the two by 1-3%.
    With very short scans (75 volumes), slow drift and slowly drifting motion could not be
    told apart by either null.
    """
    mixing = np.asarray(mixing, dtype=float)
    rp = np.asarray(regressors, dtype=float)
    if rp.ndim != 2:
        raise ValueError(f"regressors must be a 2-D array, got shape {rp.shape}")

    n_volumes = rp.shape[0]
    if mixing.shape[0] != n_volumes:
        raise ValueError(
            f"Number of rows in mixing ({mixing.shape[0]}) does not match "
            f"number of rows in regressors ({n_volumes})."
        )

    if detrend_basis is not None:
        detrend_basis = np.asarray(detrend_basis, dtype=float)

    seed = None if seed == -1 else seed
    rng = np.random.default_rng(seed)
    min_shift = max(1, int(np.ceil(0.1 * n_volumes)))
    if n_volumes - 2 * min_shift < 1:
        raise ValueError(f"Too few volumes ({n_volumes}) for circular-shift nulls.")

    def _detrend(arr):
        if detrend_basis is None:
            return arr - arr.mean(axis=0)

        coef = np.linalg.lstsq(detrend_basis, arr, rcond=None)[0]
        return arr - detrend_basis @ coef

    rp_detrended = _detrend(rp)
    shift_null = np.empty((n_null, mixing.shape[1]))
    phase_null = np.empty((n_null, mixing.shape[1]))
    for i_null in range(n_null):
        shift = rng.integers(min_shift, n_volumes - min_shift + 1)
        shift_null[i_null] = calculate_max_rp_corr(
            mixing=mixing,
            regressors=_detrend(np.roll(rp, shift, axis=0)),
            seed=int(rng.integers(0, 2**31 - 1)),
            n_splits=n_splits,
        )
        phase_null[i_null] = calculate_max_rp_corr(
            mixing=_detrend(phase_randomize(arr=mixing, rng=rng)),
            regressors=rp_detrended,
            seed=int(rng.integers(0, 2**31 - 1)),
            n_splits=n_splits,
        )

    return np.maximum(
        np.percentile(shift_null, percentile, axis=0),
        np.percentile(phase_null, percentile, axis=0),
    )


def fit_max_rp_corr_to_regressors(
    component_table: pd.DataFrame,
    external_regressors: pd.DataFrame,
    external_regressor_config: Dict,
    mixing: npt.NDArray,
    detrend_regressors: pd.DataFrame,
    seed: int = 0,
) -> pd.DataFrame:
    """Calculate max_rp_corr from specified external regressor columns.

    Parameters
    ----------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Component metric table. One row for each component,
        with a column for each metric.
    external_regressors : (T x R) :obj:`pandas.DataFrame`
        External regressor time series.
    external_regressor_config : :obj:`dict`
        Single external regressor config entry. Required keys:
        ``regress_ID``, ``regressors``, ``detrend``, ``statistic``.
    mixing : (T x C) array_like
        ICA mixing matrix.
    detrend_regressors : (T x P) :obj:`pandas.DataFrame`
        Legendre polynomial basis for optional detrending.
    seed : :obj:`int`, optional
        Random seed for the max_rp_corr subsampling. Default is 0.

    Returns
    -------
    component_table : (C x X) :obj:`pandas.DataFrame`
        Input table with a ``"max_rp_corr {regress_ID} model"`` column added.
        If the configuration sets ``"chance": true``, a
        ``"max_rp_corr {regress_ID} model chance"`` column is added as well.
    """
    regress_id = external_regressor_config["regress_ID"]
    rp_arr = external_regressors[external_regressor_config["regressors"]].values

    apply_detrend = external_regressor_config["detrend"] is True or (
        isinstance(external_regressor_config["detrend"], int)
        and external_regressor_config["detrend"] > 0
    )

    if apply_detrend:
        detrended_regressors = detrend_regressors.values
        if detrended_regressors.shape[1] == 0:
            raise ValueError(
                "detrend_regressors has no columns; cannot detrend mixing and regressors."
            )
        mixing_use = (
            mixing
            - detrended_regressors @ np.linalg.lstsq(detrended_regressors, mixing, rcond=None)[0]
        )
        rp_use = (
            rp_arr
            - detrended_regressors @ np.linalg.lstsq(detrended_regressors, rp_arr, rcond=None)[0]
        )
        LGR.info(
            f"max_rp_corr for {regress_id} detrended with "
            f"{detrended_regressors.shape[1]} Legendre Polynomial regressors."
        )
    else:
        mixing_use = mixing
        rp_use = rp_arr

    max_rp_corr = calculate_max_rp_corr(mixing=mixing_use, regressors=rp_use, seed=seed)
    component_table[f"max_rp_corr {regress_id} model"] = max_rp_corr
    if external_regressor_config.get("chance", False):
        LGR.info(f"Estimating the chance level of max_rp_corr for {regress_id}.")
        component_table[f"max_rp_corr {regress_id} model chance"] = calculate_max_rp_corr_chance(
            mixing=mixing_use,
            regressors=rp_arr,
            detrend_basis=detrended_regressors if apply_detrend else None,
            seed=seed,
        )

    return component_table


def _add_f_dependencies(dependency_config: Dict, external_regressor_config: Dict) -> Dict:
    """Add dependency entries for external-regressor F statistics."""
    regress_id = external_regressor_config["regress_ID"]
    model_names = [regress_id]
    if "partial_models" in set(external_regressor_config.keys()):
        partial_keys = external_regressor_config["partial_models"].keys()
        for key_name in partial_keys:
            model_names.append(f"{regress_id} {key_name} partial")
    for model_name in model_names:
        for stat_type in ["Fstat", "R2stat", "pval"]:
            dependency_config["dependencies"][f"{stat_type} {model_name} model"] = [
                "external regressors"
            ]
    return dependency_config


def _add_max_rp_corr_dependencies(
    dependency_config: Dict, external_regressor_config: Dict
) -> Dict:
    """Add dependency entries for max_rp_corr."""
    regress_id = external_regressor_config["regress_ID"]
    dependency_config["dependencies"][f"max_rp_corr {regress_id} model"] = ["external regressors"]
    if external_regressor_config.get("chance", False):
        dependency_config["dependencies"][f"max_rp_corr {regress_id} model chance"] = [
            "external regressors"
        ]

    return dependency_config


STATISTIC_HANDLERS = {
    "f": fit_mixing_to_regressors,
    "max_rp_corr": fit_max_rp_corr_to_regressors,
}

STATISTIC_DEPENDENCY_BUILDERS = {
    "f": _add_f_dependencies,
    "max_rp_corr": _add_max_rp_corr_dependencies,
}


def add_external_dependencies(
    dependency_config: Dict, external_regressor_config: List[Dict]
) -> Dict:
    """Add dependency information when external regressors are inputted.

    Parameters
    ----------
    dependency_config : :obj:`dict`
        A dictionary stored in ``./config/metrics.json`` with information on
        all internally defined metrics.
    external_regressor_config : :obj:`list[dict]`
        A list of dictionaries with info for fitting external regressors to
        component time series.

    Returns
    -------
    dependency_config : :obj:`dict`
        Updated dictionary with external-regressor metric dependencies added.
    """
    dependency_config["inputs"].append("external regressors")

    for config_idx in range(len(external_regressor_config)):
        statistic = external_regressor_config[config_idx]["statistic"].lower()
        dependency_builder = STATISTIC_DEPENDENCY_BUILDERS.get(statistic)
        if dependency_builder is None:
            raise ValueError(
                f"statistic for external regressors is {statistic}, which is not valid."
            )
        dependency_config = dependency_builder(
            dependency_config, external_regressor_config[config_idx]
        )

    return dependency_config
