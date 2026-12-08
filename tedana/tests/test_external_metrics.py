"""Tests for tedana.metrics.external."""

import logging
import os.path as op
import re

import numpy as np
import pandas as pd
import pytest

from tedana import utils
from tedana.io import load_json
from tedana.metrics import external
from tedana.tests.utils import (
    data_for_testing_info,
    download_test_data,
    make_test_output_dir,
)

THIS_DIR = op.dirname(op.abspath(__file__))
LGR = logging.getLogger("GENERAL")

# ----------------------------------------------------------------------
# Functions Used For Tests
# ----------------------------------------------------------------------


def sample_external_regressors(regress_choice="valid"):
    """
    Retrieves a sample external regressor dataframe.

    Parameters
    ----------
    regress_choice : :obj:`str` How to keep or alter the external regressor data
        Options are:
        "valid": Column labels expected in demo_external_regressors_motion_task_models
        The labels in the config file are lowercase and this file is capitalized, but it should
        still be valid.
        "no_mot_y_column": The column labeled "Mot_Pitch" is removed.

    Returns
    -------
    external_regressors : :obj:`pandas.DataFrame` External regressor table
    n_vols : :obj:`int` Number of time points (rows) in external_regressors

    Notes
    -----
    The loaded external regressors are in ./tests/data/external_regress_Ftest_3echo.tsv
    These are based on tedana being run with default parameters on the 3 echo data using
    the mixing matrix downloaded with the three echo data
    .testing_data_cache/three-echo/TED.three-echo/desc_ICA_mixing_static.tsv
    For the external regressors:
    Column 0 (Mot_X) is the time series for ICA component 8 + Gaussian noise
    Column 1 (Mot_Y) is 0.6 * comp 18 + 0.4 * comp 29 + Gaussian Noise
    Column 2 (Mot_Z) is 0.8 * comp 18 + 1.2 * Gaussian Noise
    Column 3 (Mot_Pitch) is 0.9 * comp 30 + 0.1 * comp 61 + Gaussian Noise
    Columns 4-5 are Gaussian noise
    Columns 6-11 are the first derivatives of columns 0-5
    Column 12 (CSF) is comp 11 + Gaussian Noise
    Column 13 (Signal) is comp 30 + Gaussian Noise

    The base gaussian noise is mean=0, stdev=1.
    The scaling weights for components and noise are set so that, with an R^2>0.5 threshold:
    ICA Comp 8 rejected solely based on the fit to Mot_X
    ICA Comp 31 looks strongly inversely correlated to Comp 8 and is also rejected
    ICA Comp 18 rejected based on the combined fit to Mot_X and Mot_Y (signif Motion partial model)
    ICA Comp 29 NOT rejected based only on the fit to Mot_Y
    ICA Comp 11 rejected based on a fit to CSF (signif CSF partial model)
    ICA Comp 30 accepted based on fit to task model even through also fits to Mot_Pitch
    """
    sample_fname = op.join(THIS_DIR, "data", "external_regress_Ftest_3echo.tsv")

    external_regressors = pd.read_csv(sample_fname, delimiter="\t")

    if regress_choice == "no_mot_y_column":
        external_regressors = external_regressors.drop(columns="Mot_Y")
    elif regress_choice != "valid":
        raise ValueError(f"regress_choice is {regress_choice}, which is not a listed option")

    n_vols = len(external_regressors)

    return external_regressors, n_vols


def sample_external_regressor_config(config_choice="valid"):
    """
    Retrieves a sample external regressor configuration dictionary.

    Parameters
    ----------
    config_choice : :obj:`str` How to keep or alter the config file
        Options are:
        "valid": Config dictionary stored in demo_external_regressors_motion_task_models
        "no_task_partial": Removes "task_keep" and everything with partial F stats
        "csf_in_mot": Adds "CSF" to the list of motion regressor partial models
        "signal_in_mot": Adds "Signal" to the list of motion regressor partial models

    Returns
    -------
    external_regressor_config : :obj:`dict` External Regressor Dictionary
    """

    sample_fname = op.join(
        THIS_DIR,
        "../resources/decision_trees",
        "demo_external_regressors_motion_task_models.json",
    )
    tree = load_json(sample_fname)
    external_regressor_config = tree["external_regressor_config"]

    if config_choice == "no_task_partial":
        external_regressor_config = [external_regressor_config[0]]
        external_regressor_config[0].pop("partial_models")
    elif config_choice == "csf_in_mot":
        external_regressor_config[0]["partial_models"]["Motion"].append("^csf.*$")
    elif config_choice == "signal_in_mot":
        external_regressor_config[0]["partial_models"]["Motion"].append("Signal")
    elif config_choice == "unmatched_regex":
        external_regressor_config[0]["partial_models"]["Motion"] = ["^translation_.*$"]
    elif config_choice != "valid":
        raise ValueError(f"config_choice is {config_choice}, which is not a listed option")

    return external_regressor_config


def sample_mixing_matrix():
    """Load and return the three-echo mixing matrix."""

    test_data_path, osf_id = data_for_testing_info("three-echo")
    download_test_data(osf_id, test_data_path)

    return pd.read_csv(
        op.join(
            data_for_testing_info("path"),
            "three-echo/TED.three-echo/desc_ICA_mixing_static.tsv",
        ),
        delimiter="\t",
    ).to_numpy()


def sample_comptable(n_components):
    """Create an empty component table.

    Parameters
    ----------
    n_components : :obj:`int`
        The number of components (rows) in the compponent table DataFrame

    Returns
    -------
    component_table : :obj:`pd.DataFrame`
        A component table with a single "Component" column with
        "ICA_" number for each row
    """

    row_vals = []
    for ridx in range(n_components):
        row_vals.append(f"ICA_{str(ridx).zfill(2)}")

    return pd.DataFrame(data={"Component": row_vals})


def sample_detrend_regressors(n_vols, dtrank):
    """
    Creates Legendre polynomial detrending regressors.

    Parameters
    ----------
    n_vols: :obj:`int`
        The number of volumes or time points for the regressors
    dtrank : :obj:`int`
        The rank (number) of detrending regressors to create

    Returns
    -------
    detrend_regressors : :obj:`pd.DataFrame` The specified detrending regressors
    """

    legendre_arr = utils.create_legendre_polynomial_basis_set(n_vols, dtrank)
    detrend_labels = []
    for label_idx in range(legendre_arr.shape[1]):
        detrend_labels.append(f"baseline {label_idx}")
    return pd.DataFrame(data=legendre_arr, columns=detrend_labels)


# validate_extern_regress
# -----------------------
def test_validate_extern_regress_succeeds(caplog):
    """Test validate_extern_regress works as expected."""

    external_regressors, n_vols = sample_external_regressors()
    external_regressor_config = sample_external_regressor_config()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )

    # The regex patterns should have been replaced with the full names of the regressors
    assert external_regressors.notna().all(axis=None)
    assert set(external_regressor_config_expanded[0]["partial_models"]["Motion"]) == set(
        [
            "Mot_X",
            "Mot_d1_Yaw",
            "Mot_d1_Y",
            "Mot_d1_Pitch",
            "Mot_Z",
            "Mot_d1_Z",
            "Mot_d1_Roll",
            "Mot_d1_X",
            "Mot_Pitch",
            "Mot_Y",
            "Mot_Yaw",
            "Mot_Roll",
        ]
    )
    assert external_regressor_config_expanded[0]["partial_models"]["CSF"] == ["CSF"]
    assert external_regressor_config_expanded[1]["regressors"] == ["Signal"]
    assert "WARNING" not in caplog.text

    # Rerunning with explicit names for the above three categories instead of regex patterns
    # Shouldn't change anything, but making sure it runs
    caplog.clear()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config_expanded,
        n_vols=n_vols,
        dummy_scans=0,
    )
    assert "WARNING" not in caplog.text

    # Removing all partial model and task_keep stuff to confirm it still runs, but with a warning
    caplog.clear()
    external_regressor_config = sample_external_regressor_config("no_task_partial")
    external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    assert (
        "User-provided external_regressors include columns not used "
        "in any external regressor model: ['Signal']"
    ) in caplog.text

    # Add "CSF" to "Motion" partial model (also in "CSF" partial model) to test if warning appears
    caplog.clear()
    external_regressor_config = sample_external_regressor_config("csf_in_mot")
    external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    assert "['CSF'] used in more than one partial regressor model for nuisance" in caplog.text

    # Check that dummy scans are removed from the external regressors
    caplog.clear()
    external_regressor_config = sample_external_regressor_config("valid")
    external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols - 5,
        dummy_scans=5,
    )
    assert "External regressors have the same number of timepoints" in caplog.text

    # Check that dummy scans are removed from the external regressors
    caplog.clear()
    external_regressor_config = sample_external_regressor_config("valid")
    external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=5,
    )
    assert "External regressors have the same number of timepoints" not in caplog.text


# validate_extern_regress_warn_na
# -----------------------
def test_validate_extern_regress_warn_na(caplog):
    """Test validate_extern_regress works as expected."""

    external_regressors, n_vols = sample_external_regressors()
    # add NA values to regressor before validating
    for col in external_regressors.columns:
        if "d1" in col:
            external_regressors.loc[0, col] = pd.NA
    external_regressor_config = sample_external_regressor_config()

    caplog.clear()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    assert (
        "WARNING" in caplog.text
        and "External regressors include columns with NaN values" in caplog.text
    )
    assert not external_regressors.isna().any(axis=None)


def test_validate_extern_regress_fails():
    """Test validate_extern_regress fails when expected."""

    external_regressors, n_vols = sample_external_regressors()
    external_regressor_config = sample_external_regressor_config()

    # If there are a different number of time points in the fMRI data and external regressors
    with pytest.raises(
        external.RegressError, match=f"while fMRI data have {n_vols - 1} timepoints"
    ):
        external.validate_extern_regress(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config,
            n_vols=n_vols - 1,
            dummy_scans=0,
        )

    # If no external regressor labels match the regex label in config
    external_regressor_config = sample_external_regressor_config("unmatched_regex")
    with pytest.raises(
        external.RegressError,
        match=(
            re.escape(
                "No external regressor labels matching regular expression '^translation_.*$' found"
            )
        ),
    ):
        external.validate_extern_regress(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config,
            n_vols=n_vols,
            dummy_scans=0,
        )

    # If Signal is in a partial model, but not "regressors" for the full model
    external_regressor_config = sample_external_regressor_config("signal_in_mot")
    with pytest.raises(
        external.RegressError,
        match=(
            re.escape(
                "Partial models in nuisance include regressors that "
                "are excluded from its full model: ['Signal']"
            )
        ),
    ):
        external.validate_extern_regress(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config,
            n_vols=n_vols,
            dummy_scans=0,
        )

    # If a regressor expected in the config is not in external_regressors
    # Run successfully to expand Motion labels in config and then create error
    # when "Mot_Y" is in the config, but removed from external_regressors
    external_regressor_config = sample_external_regressor_config()
    external_regressors, n_vols = sample_external_regressors()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    external_regressors, n_vols = sample_external_regressors("no_mot_y_column")
    # The same error message will appear twice.
    # One for "regressor" and once for motion partial model
    with pytest.raises(
        external.RegressError,
        match=re.escape(
            "No external regressor matching 'Mot_Y' was found.\n"
            "No external regressor matching 'Mot_Y' was found."
        ),
    ):
        external.validate_extern_regress(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config_expanded,
            n_vols=n_vols,
            dummy_scans=0,
        )

    # If there is a mismatch in the expected number of volumes, number of dummy scans, and actual
    # number of volumes
    with pytest.raises(
        external.RegressError,
        match=re.escape("External regressors have 75 timepoints while fMRI data have"),
    ):
        external.validate_extern_regress(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config_expanded,
            n_vols=n_vols - 6,
            dummy_scans=5,
        )


# load_validate_external_regressors
# ---------------------------------


def test_load_validate_external_regressors_fails():
    """Test load_validate_external_regressors fails when not given a  tsv file."""

    external_regressors = "NotATSVFile.tsv"
    external_regressor_config = sample_external_regressor_config("valid")
    with pytest.raises(
        ValueError, match=f"Cannot load tsv file with external regressors: {external_regressors}"
    ):
        external.load_validate_external_regressors(
            external_regressors=external_regressors,
            external_regressor_config=external_regressor_config,
            n_vols=200,
            dummy_scans=0,
        )


def test_load_validate_external_regressors_smoke():
    """Test load_validate_external_regressors succeeds."""

    external_regressors = op.join(THIS_DIR, "data", "external_regress_Ftest_3echo.tsv")
    n_vols = 75
    external_regressor_config = sample_external_regressor_config()

    # Not testing outputs because this is just calling validate_extern_regress and
    # outputs are checked in those tests
    external.load_validate_external_regressors(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )

    # Not testing outputs because this is just calling validate_extern_regress and
    # outputs are checked in those tests
    external.load_validate_external_regressors(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=5,
    )


def _single_f_model_config(statistic="F"):
    """Make a config with one model that uses every regressor."""
    return [
        {
            "regress_ID": "nuisance",
            "detrend": True,
            "statistic": statistic,
            "regressors": ["^.*$"],
        }
    ]


def test_load_validate_external_regressors_constant_after_censoring():
    """F-test regressors that only vary at censored volumes raise an informative error."""
    test_dir = make_test_output_dir("external-regressors-constant-after-censoring")
    n_vols, dummy_scans = 40, 2
    sample_mask = np.ones(n_vols, dtype=bool)
    sample_mask[[10, 11]] = False
    rng = np.random.default_rng(0)
    regressors = pd.DataFrame(
        {
            "motion": rng.standard_normal(n_vols + dummy_scans),
            "task": np.zeros(n_vols + dummy_scans),
        }
    )
    # The only event is during the censored volumes
    regressors.loc[[10 + dummy_scans, 11 + dummy_scans], "task"] = 1
    fname = str(test_dir / "regressors.tsv")
    regressors.to_csv(fname, sep="\t", index=False)

    def _load(statistic="F", sample_mask=None):
        return external.load_validate_external_regressors(
            external_regressors=fname,
            external_regressor_config=_single_f_model_config(statistic),
            n_vols=n_vols,
            dummy_scans=dummy_scans,
            sample_mask=sample_mask,
        )

    with pytest.raises(
        external.RegressError,
        match=r"'nuisance' model are constant across the volumes retained.*\['task'\]",
    ):
        _load(sample_mask=sample_mask)

    # The same regressors are valid without censoring, or if part of the event is retained
    _load()
    sample_mask[11] = True
    _load(sample_mask=sample_mask)

    # Correlation-based models do not need every regressor to vary
    sample_mask[11] = False
    _load(statistic="max_RP_corr", sample_mask=sample_mask)


def test_check_regressors_vary_without_censoring():
    """Constant regressors are also identified when nothing is censored."""
    regressors = pd.DataFrame({"motion": np.arange(10.0), "flat": np.full(10, 0.1)})
    config = _single_f_model_config()
    config[0]["regressors"] = ["flat", "motion"]
    with pytest.raises(external.RegressError, match=r"constant across all volumes.*\['flat'\]"):
        external.check_regressors_vary(regressors, config)


# fit_regressors
# --------------


def test_fit_regressors(caplog):
    """Test conditions fit_regressors succeeds and fails."""

    caplog.set_level(logging.INFO)
    external_regressors, n_vols = sample_external_regressors()
    external_regressor_config = sample_external_regressor_config()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    mixing = sample_mixing_matrix()

    # Running with external_regressor_config["detrend"] is True,
    #  which results in 3 detrending regressors for a 150 s run (75 volumes with a 2 s TR)
    component_table = sample_comptable(mixing.shape[1])
    component_table = external.fit_regressors(
        component_table,
        external_regressors,
        external_regressor_config_expanded,
        mixing,
        tr=2.0,
    )

    # Contents will be valided in fit_mixing_to_regressors so just checking column labels here
    assert set(component_table.keys()) == {
        "Component",
        "Fstat nuisance model",
        "Fstat task model",
        "Fstat nuisance Motion partial model",
        "Fstat nuisance CSF partial model",
        "pval nuisance model",
        "pval task model",
        "pval nuisance Motion partial model",
        "pval nuisance CSF partial model",
        "R2stat nuisance model",
        "R2stat task model",
        "R2stat nuisance Motion partial model",
        "R2stat nuisance CSF partial model",
    }

    assert (
        "External regressors fit for nuisance includes detrending "
        "with 3 Legendre Polynomial regressors" in caplog.text
    )

    caplog.clear()
    # Running with external_regressor_config["detrend"]=4, which results in 4 detrending regressors
    external_regressor_config[1]["detrend"] = 4
    component_table = sample_comptable(mixing.shape[1])
    component_table = external.fit_regressors(
        component_table,
        external_regressors,
        external_regressor_config_expanded,
        mixing,
        tr=2.0,
    )
    assert (
        "External regressors fit for task includes detrending "
        "with 4 Legendre Polynomial regressors" in caplog.text
    )

    caplog.clear()
    # Running with external_regressor_config["detrend"]=0,
    #  which results in 1 detrend regressors (demeaning)
    external_regressor_config[0]["detrend"] = 0
    component_table = sample_comptable(mixing.shape[1])
    component_table = external.fit_regressors(
        component_table,
        external_regressors,
        external_regressor_config_expanded,
        mixing,
        tr=2.0,
    )
    assert (
        "External regressor for nuisance fitted without detrending fMRI time series. "
        "Only removing mean" in caplog.text
    )

    caplog.clear()
    external_regressor_config[1]["statistic"] = "Corr"
    component_table = sample_comptable(mixing.shape[1])
    with pytest.raises(
        ValueError,
        match=(
            "statistic for task external regressors in decision tree is corr, "
            "which is not valid."
        ),
    ):
        component_table = external.fit_regressors(
            component_table, external_regressors, external_regressor_config_expanded, mixing
        )

    # max_rp_corr dispatch: six motion columns from external_regressors
    caplog.clear()
    mot_col_names = ["Mot_X", "Mot_Y", "Mot_Z", "Mot_Pitch", "Mot_Roll", "Mot_Yaw"]
    maxrp_config = [
        {
            "regress_ID": "motion",
            "info": "max_rp_corr test",
            "report": "max_rp_corr report",
            "detrend": False,
            "statistic": "max_rp_corr",
            "regressors": mot_col_names,
        }
    ]
    external_regressors_loaded, _ = sample_external_regressors()
    component_table_rp = sample_comptable(mixing.shape[1])
    component_table_rp = external.fit_regressors(
        component_table_rp, external_regressors_loaded, maxrp_config, mixing
    )
    assert "max_rp_corr motion model" in component_table_rp.columns
    assert np.all(component_table_rp["max_rp_corr motion model"] >= 0)
    assert np.all(component_table_rp["max_rp_corr motion model"] <= 1)


@pytest.mark.parametrize(
    ("n_vols", "tr", "expected"),
    [
        (750, 0.8, 6),
        (400, 1.5, 6),
        (300, 2.0, 6),
        (200, 3.0, 6),
        (200, 2.0, 4),
    ],
)
def test_fit_regressors_detrend_from_duration(caplog, n_vols, tr, expected):
    """Ensure that "detrend": true depends on the run's duration and not its TR."""
    caplog.set_level(logging.INFO)
    rng = np.random.default_rng(0)
    external.fit_regressors(
        sample_comptable(3),
        pd.DataFrame({"reg": rng.standard_normal(n_vols)}),
        _detrend_config(True),
        rng.standard_normal((n_vols, 3)),
        tr=tr,
    )
    assert f"with {expected} Legendre Polynomial regressors" in caplog.text


def test_fit_regressors_detrend_requires_tr():
    """Ensure that the TR is only required when "detrend" is true."""
    rng = np.random.default_rng(0)
    regressors = pd.DataFrame({"reg": rng.standard_normal(100)})
    mixing = rng.standard_normal((100, 3))

    with pytest.raises(ValueError, match="The TR must be provided"):
        external.fit_regressors(sample_comptable(3), regressors, _detrend_config(True), mixing)

    for detrend in (False, 3):
        component_table = external.fit_regressors(
            sample_comptable(3),
            regressors,
            _detrend_config(detrend),
            mixing,
        )
        assert "Fstat drift model" in component_table.columns


def _detrend_config(detrend):
    """Return a single-regressor F-test configuration with the requested detrending."""
    return [
        {
            "regress_ID": "drift",
            "info": "detrending test",
            "report": "detrending test",
            "detrend": detrend,
            "statistic": "F",
            "regressors": ["reg"],
        }
    ]


# fit_mixing_to_regressors
# --------------


def test_fit_mixing_to_regressors(caplog):
    """Test conditions fit_mixing_to_regressors succeeds and fails."""

    # Note: Outputs from fit_model_with_stats are also tested within this function

    caplog.set_level(logging.INFO)
    external_regressors, n_vols = sample_external_regressors()
    external_regressor_config = sample_external_regressor_config()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )
    mixing = sample_mixing_matrix()

    # Running with 1 detrending regressor (i.e., only removing the mean)
    detrend_regressors = sample_detrend_regressors(n_vols, dtrank=1)

    component_table = sample_comptable(mixing.shape[1])

    for config_idx in range(2):
        component_table = external.fit_mixing_to_regressors(
            component_table,
            external_regressors,
            external_regressor_config_expanded[config_idx],
            mixing,
            detrend_regressors,
        )

    # Since a fixed mixing matrix is used, the values should always be consistent
    # Comparing just 3 rows and rounding to 6 decimal places to avoid testing failures
    # due to differences in floating point precision between systems
    output_rows_to_validate = component_table.iloc[[0, 11, 30]].round(decimals=6)
    expected_results = pd.DataFrame(
        columns=[
            "Component",
            "Fstat nuisance model",
            "Fstat task model",
            "Fstat nuisance Motion partial model",
            "Fstat nuisance CSF partial model",
            "pval nuisance model",
            "pval task model",
            "pval nuisance Motion partial model",
            "pval nuisance CSF partial model",
            "R2stat nuisance model",
            "R2stat task model",
            "R2stat nuisance Motion partial model",
            "R2stat nuisance CSF partial model",
        ]
    )
    expected_results.loc[0] = [
        "ICA_00",
        0.5898043794795538,
        0.040242260292383224,
        0.6359651437299336,
        0.5882298391006501,
        0.8529159565446598,
        0.8415655022508225,
        0.8033066601119929,
        0.4460627598486151,
        0.1116607090996441,
        0.0005509601152330346,
        0.11119635498661495,
        0.009551010649882286,
    ]
    expected_results.loc[11] = [
        "ICA_11",
        5.050391950932562,
        0.3101483992796387,
        0.6191428219572478,
        37.021610927761515,
        5.897391126885587e-06,
        0.5792925973677331,
        0.8177727274388485,
        8.422777264538439e-08,
        0.518377055217612,
        0.004230633903377634,
        0.10857438156630017,
        0.377688252390028,
    ]
    expected_results.loc[30] = [
        "ICA_30",
        5.869398664558788,
        109.32951177196031,
        6.215675922255525,
        1.524970189426933,
        7.193855290354989e-07,
        3.3306690738754696e-16,
        5.303071232143353e-07,
        0.22160450819684074,
        0.5557244697248107,
        0.5996259777665551,
        0.5501080476751579,
        0.024389778752502478,
    ]

    assert (
        (output_rows_to_validate.sort_index(axis=1))
        .compare(expected_results.sort_index(axis=1).round(decimals=6))
        .empty
    )


# build_fstat_regressor_models
# --------------


def test_build_fstat_regressor_models(caplog):
    """Test conditions build_fstat_regressor_models succeeds and fails."""

    caplog.set_level(logging.INFO)
    external_regressors, n_vols = sample_external_regressors()
    external_regressor_config = sample_external_regressor_config()
    external_regressors, external_regressor_config_expanded = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=external_regressor_config,
        n_vols=n_vols,
        dummy_scans=0,
    )

    detrend_regressors = sample_detrend_regressors(n_vols, dtrank=3)

    # Running nuisance with partial_models
    regressor_models = external.build_fstat_regressor_models(
        external_regressors, external_regressor_config_expanded[0], detrend_regressors
    )

    assert regressor_models["full"].shape == (n_vols, 16)
    assert (
        "Regressors in full model for nuisance: "
        "['CSF', 'Mot_Pitch', 'Mot_Roll', 'Mot_X', 'Mot_Y', 'Mot_Yaw', "
        "'Mot_Z', 'Mot_d1_Pitch', 'Mot_d1_Roll', 'Mot_d1_X', 'Mot_d1_Y', 'Mot_d1_Yaw', "
        "'Mot_d1_Z', 'baseline 0', 'baseline 1', 'baseline 2']"
    ) in caplog.text
    assert regressor_models["no CSF"].shape == (n_vols, 15)
    assert (
        "Regressors in partial model (everything but regressors of interest) 'no CSF': "
        "['Mot_Pitch', 'Mot_Roll', 'Mot_X', 'Mot_Y', 'Mot_Yaw', 'Mot_Z', 'Mot_d1_Pitch', "
        "'Mot_d1_Roll', 'Mot_d1_X', 'Mot_d1_Y', 'Mot_d1_Yaw', 'Mot_d1_Z', "
        "'baseline 0', 'baseline 1', 'baseline 2']"
    ) in caplog.text
    assert regressor_models["no Motion"].shape == (n_vols, 4)
    assert (
        "Regressors in partial model (everything but regressors of interest) 'no Motion': "
        "['CSF', 'baseline 0', 'baseline 1', 'baseline 2']" in caplog.text
    )

    # Running task regressor
    caplog.clear()
    regressor_models = external.build_fstat_regressor_models(
        external_regressors, external_regressor_config_expanded[1], detrend_regressors
    )

    assert regressor_models["full"].shape == (n_vols, 4)
    assert (
        "Regressors in full model for task: ['Signal', 'baseline 0', 'baseline 1', 'baseline 2']"
        in caplog.text
    )


# compute_external_regressor_correlations
# ---------------------------------------


def test_compute_external_regressor_correlations():
    """Test compute_external_regressor_correlations works as expected."""
    external_regressors, n_vols = sample_external_regressors()
    mixing = sample_mixing_matrix()
    mixing_df = pd.DataFrame(
        mixing, columns=[f"ICA_{str(i).zfill(2)}" for i in range(mixing.shape[1])]
    )

    # Compute correlations
    corr_df = external.compute_external_regressor_correlations(
        external_regressors=external_regressors,
        mixing=mixing_df,
    )

    # Check output shape: rows = external regressors, columns = ICA components
    assert corr_df.shape == (external_regressors.shape[1], mixing.shape[1])

    # Check output column names match mixing column names
    assert list(corr_df.columns) == list(mixing_df.columns)

    # Check output row names match external regressor column names
    assert list(corr_df.index) == list(external_regressors.columns)

    # Check correlation values are in valid range [-1, 1]
    assert (corr_df.values >= -1).all() and (corr_df.values <= 1).all()

    # Check that self-correlation is 1 when a component perfectly matches a regressor
    # Based on test data, Mot_X is component 8 + noise, so correlation should be high
    assert corr_df.loc["Mot_X", "ICA_08"] > 0.5


def test_compute_external_regressor_correlations_validation():
    """Test compute_external_regressor_correlations input validation."""
    import numpy as np

    # Test with non-DataFrame inputs (using numpy array)
    with pytest.raises(ValueError, match="Both inputs must be pandas DataFrames"):
        external.compute_external_regressor_correlations(
            external_regressors=np.array([[1, 2], [3, 4]]),
            mixing=pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
        )

    # Test with mismatched number of rows
    with pytest.raises(ValueError, match="must have the same number of rows"):
        external.compute_external_regressor_correlations(
            external_regressors=pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}),
            mixing=pd.DataFrame({"c": [1, 2], "d": [3, 4]}),
        )


def test_compute_external_regressor_correlations_warns_on_problematic_columns(caplog):
    """Warn when external regressors or mixing columns are constant/non-finite."""
    external_regressors = pd.DataFrame(
        {
            "const_reg": [1.0, 1.0, 1.0, 1.0],
            "nan_reg": [0.0, np.nan, 0.0, 0.0],
            "ok_reg": [0.0, 1.0, 0.5, -0.5],
        }
    )
    mixing = pd.DataFrame(
        {
            "ICA_00": [1.0, 1.0, 1.0, 1.0],
            "ICA_01": [0.1, 0.2, 0.3, 0.4],
        }
    )

    caplog.set_level(logging.WARNING, logger="GENERAL")

    external.compute_external_regressor_correlations(
        external_regressors=external_regressors,
        mixing=mixing,
    )

    assert "Non-finite correlations may occur" in caplog.text
    assert "External regressors: const_reg (zero variance)" in caplog.text
    assert "nan_reg (non-finite values)" in caplog.text
    assert "ICA components: ICA_00 (zero variance)" in caplog.text


# fit_max_rp_corr_to_regressors
# -----------------------------


class TestFitMaxRpCorrToRegressors:
    """Tests for external.fit_max_rp_corr_to_regressors."""

    def _make_inputs(self, n_vols=100, n_components=5, n_regressors=6, seed=0):
        """Return (component_table, external_regressors, config, mixing, detrend_regressors)."""
        rng = np.random.default_rng(seed)
        mixing = rng.standard_normal((n_vols, n_components))
        regressor_names = [f"mot_{i}" for i in range(n_regressors)]
        ext_reg = pd.DataFrame(
            rng.standard_normal((n_vols, n_regressors)), columns=regressor_names
        )
        config = {
            "regress_ID": "motion",
            "regressors": regressor_names,
            "detrend": False,
            "statistic": "max_rp_corr",
        }
        legendre_arr = utils.create_legendre_polynomial_basis_set(n_vols, dtrank=1)
        detrend_regressors = pd.DataFrame(
            legendre_arr, columns=[f"baseline {i}" for i in range(legendre_arr.shape[1])]
        )
        component_table = pd.DataFrame(
            {"Component": [f"ICA_{i:02d}" for i in range(n_components)]}
        )
        return component_table, ext_reg, config, mixing, detrend_regressors

    def test_output_column_exists(self):
        """Adds 'max_rp_corr motion model' column with correct length."""
        component_table, ext_reg, config, mixing, detrend_regressors = self._make_inputs()
        result = external.fit_max_rp_corr_to_regressors(
            component_table, ext_reg, config, mixing, detrend_regressors
        )
        assert "max_rp_corr motion model" in result.columns
        assert len(result["max_rp_corr motion model"]) == mixing.shape[1]
        assert np.all(result["max_rp_corr motion model"] >= 0)
        assert np.all(result["max_rp_corr motion model"] <= 1)

    def test_column_name_uses_regress_id(self):
        """Output column name is 'max_rp_corr {regress_ID} model'."""
        component_table, ext_reg, config, mixing, detrend_regressors = self._make_inputs()
        config["regress_ID"] = "physio"
        result = external.fit_max_rp_corr_to_regressors(
            component_table, ext_reg, config, mixing, detrend_regressors
        )
        assert "max_rp_corr physio model" in result.columns

    def test_detrend_true_changes_result(self):
        """detrend=True produces a different result than detrend=False."""
        component_table, ext_reg, config, mixing, detrend_regressors = self._make_inputs(seed=1)
        config["detrend"] = False
        result_no_detrend = external.fit_max_rp_corr_to_regressors(
            component_table.copy(), ext_reg, config, mixing, detrend_regressors
        )
        config["detrend"] = True
        result_detrend = external.fit_max_rp_corr_to_regressors(
            component_table.copy(), ext_reg, config, mixing, detrend_regressors
        )
        assert not np.allclose(
            result_no_detrend["max_rp_corr motion model"].values,
            result_detrend["max_rp_corr motion model"].values,
        ), "detrend=True and detrend=False should produce different results"


# calculate_max_rp_corr
# ---------------------


class TestCalculateMaxRpCorr:
    """Tests for external.calculate_max_rp_corr."""

    def test_output_shape(self):
        """Returns a 1-D array of length n_components."""
        rng = np.random.default_rng(0)
        n_vols, n_components = 100, 5
        mixing = rng.standard_normal((n_vols, n_components))
        regressors = rng.standard_normal((n_vols, 6))
        result = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
        assert result.shape == (n_components,)

    def test_output_range(self):
        """All values are in [0, 1] (absolute Pearson correlation)."""
        rng = np.random.default_rng(1)
        mixing = rng.standard_normal((100, 4))
        regressors = rng.standard_normal((100, 6))
        result = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    def test_correlated_component_has_higher_score(self):
        """A component built from a regressor has a higher score than white noise."""
        rng = np.random.default_rng(2)
        n_vols = 150
        regressors = rng.standard_normal((n_vols, 6))
        correlated = regressors[:, 0:1] + 0.1 * rng.standard_normal((n_vols, 1))
        noise = rng.standard_normal((n_vols, 1))
        mixing = np.hstack([correlated, noise])
        result = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
        assert result[0] > result[1], (
            f"Correlated component score ({result[0]:.3f}) should exceed "
            f"noise component score ({result[1]:.3f})"
        )

    def test_seed_reproducibility(self):
        """The same seed gives identical max_rp_corr values."""
        rng = np.random.default_rng(3)
        mixing = rng.standard_normal((120, 4))
        regressors = rng.standard_normal((120, 6))

        result1 = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors, seed=42)
        result2 = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors, seed=42)

        np.testing.assert_allclose(result1, result2)

    def test_default_seed_reproducibility(self):
        """Default max_rp_corr calls are reproducible without global RNG state."""
        rng = np.random.default_rng(4)
        mixing = rng.standard_normal((120, 4))
        regressors = rng.standard_normal((120, 6))

        result1 = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
        np.random.seed(999)
        result2 = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)

        np.testing.assert_allclose(result1, result2)

    def test_generalized_n_columns(self):
        """Accepts any number of columns, not just 6."""
        rng = np.random.default_rng(6)
        n_vols, n_components = 100, 3
        mixing = rng.standard_normal((n_vols, n_components))
        for n_cols in [1, 3, 12]:
            regressors = rng.standard_normal((n_vols, n_cols))
            result = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
            assert result.shape == (n_components,)
            assert np.all(result >= 0) and np.all(result <= 1)

    def test_wrong_regressors_shape_n_rows(self):
        """Raises ValueError when regressors row count does not match mixing."""
        rng = np.random.default_rng(4)
        mixing = rng.standard_normal((100, 3))
        regressors_bad = rng.standard_normal((80, 6))
        with pytest.raises(ValueError, match="Number of rows"):
            external.calculate_max_rp_corr(mixing=mixing, regressors=regressors_bad)

    def test_keyword_only_args(self):
        """calculate_max_rp_corr requires keyword arguments."""
        rng = np.random.default_rng(5)
        mixing = rng.standard_normal((100, 2))
        regressors = rng.standard_normal((100, 6))
        with pytest.raises(TypeError):
            external.calculate_max_rp_corr(mixing, regressors)  # positional not allowed


# Temporal censoring
# ------------------


def _censored_mask(n_vols):
    """Censor a block and some scattered volumes."""
    sample_mask = np.ones(n_vols, dtype=bool)
    sample_mask[[3, 4, 5, 20, n_vols - 1]] = False
    return sample_mask


def _f_inputs():
    """External regressors, expanded config, and a random mixing matrix for F-test fits."""
    external_regressors, n_vols = sample_external_regressors()
    external_regressors, config = external.validate_extern_regress(
        external_regressors=external_regressors,
        external_regressor_config=sample_external_regressor_config(),
        n_vols=n_vols,
        dummy_scans=0,
    )
    mixing = np.random.default_rng(0).standard_normal((n_vols, 4))
    return external_regressors, config, mixing


def test_fit_regressors_all_retained_matches_uncensored():
    """An all-True sample mask gives exactly the uncensored results."""
    external_regressors, config, mixing = _f_inputs()
    expected = external.fit_regressors(
        sample_comptable(mixing.shape[1]),
        external_regressors,
        config,
        mixing,
        tr=2.0,
    )
    result = external.fit_regressors(
        sample_comptable(mixing.shape[1]),
        external_regressors,
        config,
        mixing,
        sample_mask=np.ones(len(external_regressors), dtype=bool),
        tr=2.0,
    )
    pd.testing.assert_frame_equal(result, expected)


def test_fit_regressors_censored_f_stats():
    """F-test fits use retained volumes and a Legendre basis built on the full time grid."""
    external_regressors, config, mixing = _f_inputs()
    n_vols = len(external_regressors)
    sample_mask = _censored_mask(n_vols)
    retained = np.flatnonzero(sample_mask)

    result = external.fit_regressors(
        sample_comptable(mixing.shape[1]),
        external_regressors,
        config,
        mixing[sample_mask],
        sample_mask=sample_mask,
        tr=2.0,
    )

    # Reference: fit each model to the retained rows, with the full-grid basis subset.
    # The number of polynomials comes from the full scan's duration.
    expected = sample_comptable(mixing.shape[1])
    for model_config in config:
        detrend = sample_detrend_regressors(n_vols, dtrank=utils.get_legendre_dtrank(n_vols, 2.0))
        expected = external.fit_mixing_to_regressors(
            expected,
            external_regressors.iloc[retained].reset_index(drop=True),
            model_config,
            mixing[sample_mask],
            detrend.iloc[retained].reset_index(drop=True),
        )

    pd.testing.assert_frame_equal(result, expected)

    # Censored regressor values cannot affect the F-test fits
    spiked = external_regressors.copy()
    spiked.iloc[np.flatnonzero(~sample_mask)] = 1e6
    result_spiked = external.fit_regressors(
        sample_comptable(mixing.shape[1]),
        spiked,
        config,
        mixing[sample_mask],
        sample_mask=sample_mask,
        tr=2.0,
    )
    pd.testing.assert_frame_equal(result_spiked, result)


def test_fit_regressors_censored_validates_lengths():
    """Mismatched sample mask, regressors, and mixing lengths raise errors."""
    external_regressors, config, mixing = _f_inputs()
    sample_mask = _censored_mask(len(external_regressors))
    with pytest.raises(ValueError, match="sample mask retains"):
        external.fit_regressors(
            sample_comptable(mixing.shape[1]),
            external_regressors,
            config,
            mixing,
            sample_mask=sample_mask,
        )

    with pytest.raises(ValueError, match="External regressors have"):
        external.fit_regressors(
            sample_comptable(mixing.shape[1]),
            external_regressors,
            config,
            mixing[sample_mask],
            sample_mask=sample_mask[:-1],
        )


class TestMaxRpCorrCensoring:
    """Tests for max_rp_corr with a temporal sample mask."""

    def _inputs(self, n_vols=100, seed=0):
        rng = np.random.default_rng(seed)
        regressors = rng.standard_normal((n_vols, 6))
        mixing = np.hstack(
            (
                regressors[:, :1] + 0.3 * rng.standard_normal((n_vols, 1)),
                rng.standard_normal((n_vols, 2)),
            )
        )
        return mixing, regressors, _censored_mask(n_vols)

    def test_all_retained_matches_uncensored(self):
        """An all-True sample mask gives exactly the uncensored result."""
        mixing, regressors, _ = self._inputs()
        expected = external.calculate_max_rp_corr(mixing=mixing, regressors=regressors)
        result = external.calculate_max_rp_corr(
            mixing=mixing,
            regressors=regressors,
            sample_mask=np.ones(mixing.shape[0], dtype=bool),
        )
        np.testing.assert_array_equal(result, expected)

    def test_derivatives_use_full_grid(self):
        """Derivatives and shifts come from the full grid, not from the retained rows."""
        mixing, regressors, sample_mask = self._inputs()
        result = external.calculate_max_rp_corr(
            mixing=mixing[sample_mask],
            regressors=regressors,
            sample_mask=sample_mask,
        )
        # Dropping the censored rows first would difference across the gaps instead
        naive = external.calculate_max_rp_corr(
            mixing=mixing[sample_mask],
            regressors=regressors[sample_mask],
        )
        assert result.shape == (mixing.shape[1],)
        assert np.all((result >= 0) & (result <= 1))
        assert not np.allclose(result, naive)

    def test_validates_lengths(self):
        """Regressors must cover all volumes and mixing only the retained ones."""
        mixing, regressors, sample_mask = self._inputs()
        with pytest.raises(ValueError, match="retained volumes"):
            external.calculate_max_rp_corr(
                mixing=mixing,
                regressors=regressors,
                sample_mask=sample_mask,
            )

        with pytest.raises(ValueError, match="volumes in the sample mask"):
            external.calculate_max_rp_corr(
                mixing=mixing[sample_mask],
                regressors=regressors[sample_mask],
                sample_mask=sample_mask,
            )

    def test_fit_regressors_with_detrending(self):
        """max_rp_corr runs through fit_regressors with censoring and detrending."""
        mixing, regressors, sample_mask = self._inputs()
        names = [f"mot_{i}" for i in range(regressors.shape[1])]
        config = [
            {
                "regress_ID": "motion",
                "regressors": names,
                "detrend": True,
                "statistic": "max_rp_corr",
            }
        ]
        result = external.fit_regressors(
            sample_comptable(mixing.shape[1]),
            pd.DataFrame(regressors, columns=names),
            config,
            mixing[sample_mask],
            sample_mask=sample_mask,
            tr=2.0,
        )
        scores = result["max_rp_corr motion model"].to_numpy()
        assert np.all(np.isfinite(scores))
        # The component built from the first regressor stands out
        assert scores[0] > scores[1:].max()
