"""Run the "canonical" TE-Dependent ANAlysis workflow."""

import argparse
import datetime
import json
import logging
import os
import os.path as op
import shutil
import sys
from glob import glob

import numpy as np
import pandas as pd
from nilearn.masking import unmask
from threadpoolctl import threadpool_limits

import tedana.gscontrol as gsc
from tedana import (
    __version__,
    combine,
    decay,
    decomposition,
    io,
    metrics,
    reporting,
    rica,
    selection,
    utils,
)
from tedana.bibtex import get_description_references
from tedana.config import (
    DEFAULT_ICA_METHOD,
    DEFAULT_N_MAX_ITER,
    DEFAULT_N_MAX_RESTART,
    DEFAULT_N_ROBUST_RUNS,
    DEFAULT_SEED,
)
from tedana.selection.component_selector import ComponentSelector
from tedana.workflows.parser_utils import (
    check_n_robust_runs_value,
    check_tedpca_value,
    is_valid_file,
)

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


def _get_parser():
    """Parse command line inputs for tedana.

    Returns
    -------
    parser.parse_args() : argparse dict
    """
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    required_args = parser.add_argument_group("Required Arguments")
    required_args.add_argument(
        "-d",
        dest="data",
        nargs="+",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help=(
            "Multi-echo dataset for analysis. "
            "A set of echo-specific files in ascending order. "
            "The TEs of the data should match the TEs listed in the -e argument."
        ),
        required=True,
    )
    required_args.add_argument(
        "-e",
        dest="tes",
        nargs="+",
        metavar="TE",
        type=float,
        help=(
            "Ascending echo times in seconds (per BIDS convention). E.g., 0.015 0.039 0.063. "
            "Millisecond values (e.g., 15.0 39.0 63.0) are still accepted but deprecated."
        ),
        required=True,
    )

    output_args = parser.add_argument_group("Output Control")
    output_args.add_argument(
        "--out-dir",
        dest="out_dir",
        type=str,
        metavar="PATH",
        help="Output directory.",
        default=".",
    )
    output_args.add_argument(
        "--prefix",
        dest="prefix",
        type=str,
        help="Prefix for filenames generated.",
        default="",
    )
    output_args.add_argument(
        "--convention",
        dest="convention",
        choices=["orig", "bids"],
        help='Filenaming convention. "bids" will use the latest BIDS derivatives version.',
        default="bids",
    )
    output_args.add_argument(
        "--no-reports",
        dest="no_reports",
        action="store_true",
        help=(
            "Disables creation of a figures folder with static component maps, timecourse plots, "
            "and other diagnostic images. "
            "Also disables the generation of a dynamic report."
        ),
        default=False,
    )
    output_args.add_argument(
        "--png-cmap",
        dest="png_cmap",
        type=str,
        help="Colormap for figures.",
        default="coolwarm",
    )
    output_args.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Generate intermediate and additional files.",
        default=False,
    )
    output_args.add_argument(
        "--overwrite",
        "-f",
        dest="overwrite",
        action="store_true",
        help="Force overwriting of files.",
        default=False,
    )

    masking_args = parser.add_argument_group("Temporal and Spatial Masking")
    masking_args.add_argument(
        "--mask",
        dest="mask",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help=(
            "Binary mask of voxels to include in TE Dependent ANAlysis. "
            "Must be in the same space as `data`. "
            "If the mask contains integer values greater than 1, "
            "it is treated as an adaptive mask (e.g., from a previous run of tedana), "
            "where each voxel's value is the number of echoes with good signal, "
            "and '--masktype' is ignored. "
            "If an explicit mask is not provided, then Nilearn's compute_epi_mask "
            "function will be used to derive a mask from the first echo's data. "
            "Providing a mask is recommended."
        ),
        default=None,
    )
    masking_args.add_argument(
        "--masktype",
        dest="masktype",
        nargs="+",
        help=(
            "Method(s) by which to define the adaptive mask. "
            "The adaptive mask starts with the mask from '--mask', when provided. "
            "It identifies voxels that have good data in all vs a subset of echoes. "
            '"dropout" removes voxels with much lower voxels than other voxels within each echo. '
            '"decay" removes voxels where the raw signal does not decay across echoes. '
            "Users can specify one, both, or neither of the models."
        ),
        choices=["dropout", "decay", "none"],
        default=["dropout"],
    )
    masking_args.add_argument(
        "--dummy-scans",
        dest="dummy_scans",
        metavar="INT",
        type=int,
        help="Number of dummy scans to remove from the beginning of the data.",
        default=0,
    )
    masking_args.add_argument(
        "--exclude",
        dest="exclude",
        type=str,
        help=(
            "Volume indices to censor (e.g., high-motion volumes). "
            "Censored volumes are excluded from every estimate: masks, T2*/S0, PCA, ICA, "
            "component metrics and classification, denoising coefficients, and global "
            "signal control. "
            "They remain in the output time series, so the time axis is preserved, "
            "but their values are not valid observations and must still be excluded from "
            "downstream analyses. "
            "Can be individual indices (e.g., '0,5,10'), ranges (e.g., '5:10'), "
            "or a mix of the two (e.g., '0,5:10,15'). "
            "Indices are 0-based and refer to the input volumes, before dummy scans are "
            "removed; indices within the dummy scans are ignored. "
            "As in Python lists, ranges are start-inclusive and end-exclusive. "
            "Default is to not censor any volumes."
        ),
        default=None,
    )

    decay_args = parser.add_argument_group("Decay Model Fitting and Optimal Combination")
    decay_args.add_argument(
        "--fittype",
        dest="fittype",
        choices=["loglin", "curvefit"],
        help=(
            "Desired T2*/S0 fitting method. "
            '"loglin" means that a linear model is fit to the log of the data. '
            '"curvefit" means that a more computationally demanding monoexponential model is fit '
            "to the raw data. "
        ),
        default="loglin",
    )
    decay_args.add_argument(
        "--combmode",
        dest="combmode",
        choices=["t2s"],
        help='Combination scheme for TEs: "t2s" (Posse 1999)',
        default="t2s",
    )
    decay_args.add_argument(
        "--t2smap",
        dest="t2smap",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help=(
            "Precalculated T2* map in the same space as the input data. "
            "Values should be in seconds (per BIDS convention). "
            "Maps in milliseconds are auto-detected and handled with a warning."
        ),
        default=None,
    )
    decay_args.add_argument(
        "--optcom",
        dest="optcom",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help=(
            "Precomputed optimally combined data, in the same space as the input data and "
            "with the same number of volumes. "
            "When provided, tedana does not combine the echoes itself. "
            "The supplied data are decomposed with PCA and ICA and are the data that are "
            "denoised, while the echo-wise data are still used for masking, T2*/S0 "
            "estimation, and the TE-dependence metrics. "
            "This supports denoising the optimally combined data with another tool "
            "(e.g., rapidtide) before tedana. "
            "Cannot be combined with '--gscontrol gsr'."
        ),
        default=None,
    )
    decay_args.add_argument(
        "--interpolate-failing-voxels",
        dest="interpolate_failing_voxels",
        action="store_true",
        help=(
            "If fittype='curvefit', replace T2*/S0 values for voxels where the "
            "monoexponential fit failed with nearest-neighbor interpolated values "
            "from non-failing neighbors. Ignored if fittype='loglin'."
        ),
        default=False,
    )

    decomposition_args = parser.add_argument_group("Component Selection")
    decomposition_args.add_argument(
        "--tedpca",
        dest="tedpca",
        type=check_tedpca_value,
        help=(
            "Method by which to select number of components in TEDPCA. "
            "This can be one of the following: "
            'String ("mdl", "kic", "aic", "kundu", or "kundu-stabilize"); '
            "floating-point value in the range (0.0, 1.0); "
            "positive integer value. "
            "PCA decomposition with the mdl, kic and aic options are based on a Moving Average "
            "(stationary Gaussian) process, and are ordered from most to least aggressive. "
            '"kundu" or "kundu-stabilize" are legacy selection methods that were distributed with '
            "MEICA. "
            "Floating-point inputs select components based on the cumulative variance explained. "
            "Integer inputs select the specified number of components. "
            'Default: "aic".'
        ),
        default="aic",
    )
    decomposition_args.add_argument(
        "--tree",
        dest="tree",
        help=(
            "Decision tree to use. You may use a packaged tree (tedana_orig, meica, minimal) or "
            "supply a JSON file which matches the decision tree file specification. "
            "Minimal still being tested with more details in docs"
        ),
        default="tedana_orig",
    )
    decomposition_args.add_argument(
        "--external",
        dest="external_regressors",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help=(
            "File containing external regressors to compare to ICA component be used in the "
            "decision tree. "
            "For example, to identify components fit head motion time series. "
            "The file must be a TSV file with the same number of rows as the number of volumes in "
            "the input data. "
            "Column labels and statistical tests are defined with external_labels."
        ),
        default=None,
    )
    decomposition_args.add_argument(
        "--ica-method",
        "--ica_method",
        dest="ica_method",
        help=(
            "The applied ICA method. "
            '"fastica" runs FastICA from sklearn once with the seed value. '
            '"robustica" will run FastICA n_robust_runs times and uses clustering methods to '
            "overcome the randomness of the FastICA algorithm. "
            '"robustica" will be slower.'
        ),
        choices=["robustica", "fastica"],
        type=str.lower,
        default=DEFAULT_ICA_METHOD,
    )
    decomposition_args.add_argument(
        "--seed",
        dest="fixed_seed",
        metavar="INT",
        type=int,
        help=(
            "Value used for random initialization of ICA algorithm. "
            "Set to an integer value for reproducible ICA results. "
            "Set to -1 for varying results across ICA calls. "
            "This applies to both fastica and robustica methods."
        ),
        default=DEFAULT_SEED,
    )
    decomposition_args.add_argument(
        "--n-robust-runs",
        "--n_robust_runs",
        dest="n_robust_runs",
        metavar="[5-500]",
        type=check_n_robust_runs_value,
        help=(
            "The number of times robustica will run. "
            "This is only effective when ica_method is set to robustica."
        ),
        default=DEFAULT_N_ROBUST_RUNS,
    )
    decomposition_args.add_argument(
        "--maxit",
        dest="maxit",
        metavar="INT",
        type=int,
        help="Maximum number of iterations for ICA.",
        default=DEFAULT_N_MAX_ITER,
    )
    decomposition_args.add_argument(
        "--maxrestart",
        dest="maxrestart",
        metavar="INT",
        type=int,
        help=(
            "Maximum number of times to restart ICA after the first attempt. "
            "ICA is restarted with a new random seed if it fails to converge or "
            "if no BOLD components are found. "
            "Set to 0 to run ICA only once. "
            "This is only effective when ica_method is set to fastica. "
            "Must be an integer greater than or equal to 0."
        ),
        default=DEFAULT_N_MAX_RESTART,
    )
    decomposition_args.add_argument(
        "--mix",
        dest="mixing_file",
        metavar="FILE",
        type=lambda x: is_valid_file(parser, x),
        help="File containing mixing matrix. If not provided, ME-PCA & ME-ICA is done.",
        default=None,
    )
    decomposition_args.add_argument(
        "--n-independent-echos",
        dest="n_independent_echos",
        metavar="INT",
        type=int,
        help=(
            "Number of independent echoes to use in goodness of fit metrics (fstat). "
            "Primarily used for EPTI acquisitions, which have dependency across echoes. "
            "If not provided, number of echoes will be used."
        ),
        default=None,
    )

    denoising_args = parser.add_argument_group("Additional Denoising Options")
    denoising_args.add_argument(
        "--tedort",
        dest="tedort",
        action="store_true",
        help=(
            "Orthogonalize rejected components w.r.t. accepted components prior to denoising. "
            "This is a conservative option where shared variance between accepted and rejected "
            "components will be retained in the denoised data."
        ),
        default=False,
    )
    denoising_args.add_argument(
        "--gscontrol",
        dest="gscontrol",
        nargs="+",
        help=(
            "Perform additional denoising to remove spatially diffuse noise. "
            '"gsr" regresses out the global signal of all voxels in the mask. '
            '"mir" is Minimum Image Regression with the goal of reducing T1-like effects. '
            "The positive and negative effects of using these options are unclear. "
            "This argument can be a single value or a space-delimited list."
        ),
        choices=["mir", "gsr"],
        default="",
    )

    performance_args = parser.add_argument_group("Performance Control")
    performance_args.add_argument(
        "--lowmem",
        dest="low_mem",
        action="store_true",
        help=(
            "Enables low-memory processing, including the use of IncrementalPCA. "
            "May increase workflow duration."
        ),
        default=False,
    )
    performance_args.add_argument(
        "--n-threads",
        dest="n_threads",
        metavar="INT",
        type=int,
        help=(
            "Number of threads to use. "
            "Used by threadpoolctl to set the parameter outside of the workflow function. "
            "Higher numbers of threads tend to slow down performance on typical datasets."
        ),
        default=1,
    )
    performance_args.add_argument(
        "--backend",
        choices=["cpu", "cuda", "auto"],
        help=(
            "Compute backend. CUDA currently accelerates curve-fit T2*/S0 estimation only. "
            "'auto' uses CUDA when available and otherwise uses CPU."
        ),
        default="cpu",
    )
    performance_args.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help=(
            "Logs in the terminal will have increased verbosity, "
            "and will also be written into a TSV file in the output directory."
        ),
        default=False,
    )

    # Hidden arguments
    parser.add_argument(
        "--quiet",
        dest="quiet",
        help=argparse.SUPPRESS,
        action="store_true",
        default=False,
    )

    # Version argument
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"tedana v{__version__}",
    )

    return parser


def tedana_workflow(
    data,
    tes,
    out_dir=".",
    mask=None,
    convention="bids",
    prefix="",
    dummy_scans=0,
    masktype=["dropout"],
    fittype="loglin",
    interpolate_failing_voxels=False,
    combmode="t2s",
    n_independent_echos=None,
    tree="tedana_orig",
    external_regressors=None,
    ica_method=DEFAULT_ICA_METHOD,
    n_robust_runs=DEFAULT_N_ROBUST_RUNS,
    tedpca="aic",
    fixed_seed=DEFAULT_SEED,
    maxit=DEFAULT_N_MAX_ITER,
    maxrestart=DEFAULT_N_MAX_RESTART,
    tedort=False,
    gscontrol=None,
    no_reports=False,
    png_cmap="coolwarm",
    verbose=False,
    low_mem=False,
    debug=False,
    quiet=False,
    overwrite=False,
    t2smap=None,
    optcom=None,
    mixing_file=None,
    n_threads=1,
    backend="cpu",
    exclude=None,
    tedana_command=None,
):
    """Run the "canonical" TE-Dependent ANAlysis workflow.

    Please remember to cite :footcite:t:`dupre2021te`.

    Parameters
    ----------
    data : :obj:`str` or :obj:`list` of :obj:`str`
        Either a single z-concatenated file (single-entry list or str) or a
        list of echo-specific files, in ascending order.
    tes : :obj:`list`
        List of echo times associated with data. Values should be in seconds
        per BIDS convention. Millisecond values are still accepted but deprecated.

    Other Parameters
    ----------------
    out_dir : :obj:`str`, optional
        Output directory.
    mask : :obj:`str` or None, optional
        Binary mask of voxels to include in TE Dependent ANAlysis. Must be
        spatially aligned with `data`.
        If the mask contains integer values greater than 1, it is treated as an
        adaptive mask (e.g., from a previous run of tedana), where each voxel's value
        is the number of echoes with good signal, and ``masktype`` is ignored.
        If an explicit mask is not provided,
        then Nilearn's compute_epi_mask function will be used to derive a mask
        from the first echo's data.
        Since most pipelines use better masking tools,
        providing a mask, rather than using compute_epi_mask, is recommended.
    convention : {'bids', 'orig'}, optional
        Filenaming convention. bids uses the latest BIDS derivatives version (1.5.0).
        Default is 'bids'.
    prefix : :obj:`str` or None, optional
        Prefix for filenames generated.
        Default is ""
    dummy_scans : :obj:`int`, optional
        Number of dummy scans to remove from the beginning of the data
        (both in the BOLD data and in any confounds).
        Default is 0.
    masktype : :obj:`list` with 'dropout' and/or 'decay' or None, optional
        Method(s) by which to define the adaptive mask. Default is ["dropout"].
    fittype : {'loglin', 'curvefit'}, optional
        Monoexponential fitting method. 'loglin' uses the the default linear
        fit to the log of the data. 'curvefit' uses a monoexponential fit to
        the raw data, which is slightly slower but may be more accurate.
        Default is 'loglin'.
    interpolate_failing_voxels : :obj:`bool`, optional
        If ``True`` and ``fittype='curvefit'``, replace T2*/S0 values for
        voxels where the monoexponential fit failed with nearest-neighbor
        interpolated values from non-failing neighbors.
        Ignored if ``fittype='loglin'`` or if an external ``t2smap`` is
        provided. Default is ``False``.
    combmode : {'t2s'}, optional
        Combination scheme for TEs: 't2s' (Posse 1999, default).
    n_independent_echos : :obj:`int`, optional
        Number of independent echoes to use in goodness of fit metrics (fstat).
        Primarily used for EPTI acquisitions.
        If None, number of echoes will be used. Default is None.
    tree : {'tedana_orig', 'meica', 'minimal', 'json file'}, optional
        Decision tree to use for component selection. Can be a
        packaged tree (tedana_orig, meica, minimal) or a user-supplied JSON file that
        matches the decision tree file specification. tedana_orig is the tree that has
        been distributed with tedana from the beginning and was designed to match the
        process in MEICA. A difference between that tree and the older MEICA was
        identified so the original meica tree is also included. meica will always
        accept the same or more components, but those accepted components are sometimes
        high variance so the differences can be non-trivial. Minimal is intended
        to be a simpler process, but it accepts and rejects some distinct components
        compared to the others. Testing to better understand the effects of the
        differences is ongoing. Default is 'tedana_orig'.
    external_regressors : :obj:`str` or None, optional
        File containing external regressors to be used in the decision tree.
        The file must be a TSV file with the same number of rows as the number of volumes in
        the input data. Each column in the file will be treated as a separate regressor.
        Default is None.
    ica_method : {'fastica', 'robustica'}, optional
        The applied ICA method. fastica runs FastICA from sklearn
        once with the seed value. 'robustica' will run
        'FastICA' n_robust_runs times and uses clustering methods to overcome
        the randomness of the FastICA algorithm.
        robustica will be slower.
        Default is 'fastica'
    n_robust_runs : :obj:`int`, optional
        The number of times robustica will run. This is only effective when 'ica_method' is
        set to 'robustica'.
    tedpca : {'mdl', 'aic', 'kic', 'kundu', 'kundu-stabilize', float, int}, optional
        Method with which to select components in TEDPCA.
        If a float is provided, then it is assumed to represent percentage of variance
        explained (0.0-1.0) to retain from PCA. If an int is provided, it will output
        a fixed number of components defined by the integer; must be between 2 and the
        number of time points. If 1 is provided as an integer, it will considered as 100%
        of the variance explained.
        Default is 'aic'.
    fixed_seed : :obj:`int`, optional
        Value passed to ``mdp.numx_rand.seed()``.
        Set to a positive integer value for reproducible ICA results (fastica/robustica);
        otherwise, set to -1 for varying results across ICA (fastica/robustica) calls.
    maxit : :obj:`int`, optional
        Maximum number of iterations for ICA. Default is 500.
    maxrestart : :obj:`int`, optional
        Maximum number of times to restart ICA after the first attempt.
        ICA is restarted with a new random seed if it fails to converge or if no BOLD components
        are found.
        Set to 0 to run ICA only once.
        This is only effective when 'ica_method' is set to 'fastica'.
        Default is 10.
    tedort : :obj:`bool`, optional
        Orthogonalize rejected components w.r.t. accepted ones prior to
        denoising. Default is False.
    gscontrol : {None, 'mir', 'gsr'} or :obj:`list`, optional
        Perform additional denoising to remove spatially diffuse noise. Default
        is None.
    no_reports : obj:'bool', optional
        Do not generate .html reports and .png plots. Default is false such
        that reports are generated.
    png_cmap : obj:'str', optional
        Name of a matplotlib colormap to be used when generating figures.
        Cannot be used with --no-png. Default is 'coolwarm'.
    verbose : :obj:`bool`, optional
        Generate intermediate and additional files. Default is False.
    low_mem : :obj:`bool`, optional
        Enables low-memory processing, including the use of IncrementalPCA.
        May increase workflow duration. Default is False.
    debug : :obj:`bool`, optional
        Whether to run in debugging mode or not. Default is False.
    t2smap : :obj:`str`, optional
        Precalculated T2* map in the same space as the input data. Values should
        be in seconds per BIDS convention. Maps in milliseconds are auto-detected
        and handled with a warning.
    optcom : :obj:`str` or None, optional
        Precomputed optimally combined data, in the same space as the input data and
        with the same number of volumes (including any dummy scans).
        When provided, the echoes are not combined by tedana. The supplied data are
        decomposed with PCA and ICA and are the data that are denoised, while the
        echo-wise data are still used for masking, T2*/S0 estimation, and the
        TE-dependence metrics. This supports denoising the optimally combined data
        with another tool before tedana. Cannot be combined with ``gscontrol='gsr'``.
        Default is None.
    mixing_file : :obj:`str` or None, optional
        File containing mixing matrix, to be used when re-running the workflow.
        If not provided, ME-PCA and ME-ICA are done. Default is None.
    quiet : :obj:`bool`, optional
        If True, suppresses logging/printing of messages. Default is False.
    overwrite : :obj:`bool`, optional
        If True, force overwriting of files. Default is False.
    n_threads : :obj:`int` or None, optional
        Number of threads to use. Used by threadpoolctl to set the parameter
        outside of the workflow function, as well as the number of threads to use
        for the decay model fitting. Default is 1.
    backend : {'cpu', 'cuda', 'auto'}, optional
        Compute backend. CUDA currently accelerates curve-fit T2*/S0 estimation
        only. Default is 'cpu'.
    exclude : :obj:`str` or None, optional
        Volume indices to censor, e.g., high-motion volumes.
        Can be individual indices (e.g., '0,5,10'), ranges (e.g., '5:10'),
        or a mix of the two (e.g., '0,5:10,15').
        Indices are 0-based and refer to the input volumes, before dummy scans are removed;
        indices within the dummy scans are ignored.
        Censored volumes are excluded from every estimate (masks, T2*/S0, PCA, ICA,
        component metrics and classification, and denoising coefficients), but remain in
        the output time series. Their values there are not valid observations: the denoised
        data are the optimally combined data minus the estimated rejected-component signal,
        and the accepted and rejected time series are model estimates. They must still be
        excluded from downstream analyses (see ``desc-censoring_timeseries.tsv``).
        External regressor metrics are fit on retained volumes only. ``gscontrol`` methods
        are fit on retained volumes, and applied to every volume.
        Default is None (no censoring).
    tedana_command : :obj:`str`, optional
        If the command-line interface was used, this is the command that was
        run. Default is None.

    Notes
    -----
    This workflow writes out several files. For a complete list of the files
    generated by this workflow, please visit
    https://tedana.readthedocs.io/en/latest/outputs.html

    References
    ----------
    .. footbibliography::
    """
    out_dir = op.abspath(out_dir)
    if not op.isdir(out_dir):
        os.mkdir(out_dir)

    # boilerplate
    prefix = io._infer_prefix(prefix)
    basename = f"{prefix}report"
    extension = "txt"
    repname = op.join(out_dir, (basename + "." + extension))
    bibtex_file = op.join(out_dir, f"{prefix}references.bib")
    repex = op.join(out_dir, (basename + "*"))
    previousreps = glob(repex)
    previousreps.sort(reverse=True)
    for f in previousreps:
        previousparts = op.splitext(f)
        newname = previousparts[0] + "_old" + previousparts[1]
        os.rename(f, newname)

    # create logfile name
    basename = "tedana_"
    extension = "tsv"
    start_time = datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")
    logname = op.join(out_dir, (basename + start_time + "." + extension))
    utils.setup_loggers(logname, repname, quiet=quiet, debug=debug)

    # Save command into sh file, if the command-line interface was used
    # TODO: use io_generator to save command
    if tedana_command is not None:
        command_file = open(os.path.join(out_dir, "tedana_call.sh"), "w")
        command_file.write(tedana_command)
        command_file.close()
    else:
        # Get variables passed to function if the tedana command is None
        variables = ", ".join(f"{name}={value}" for name, value in locals().items())
        # From variables, remove everything after ", tedana_command"
        variables = variables.split(", tedana_command")[0]
        tedana_command = f"tedana_workflow({variables})"

    LGR.info(f"Using output directory: {out_dir}")

    # ensure tes are in appropriate format
    tes = [float(te) for te in tes]
    tes = utils.check_te_values(tes)
    n_echos = len(tes)

    # Coerce gscontrol to list
    if not isinstance(gscontrol, list):
        gscontrol = [gscontrol]

    # Check value of tedpca *if* it is a predefined string,
    # a float in (0.0, 1.0) or an int >= 1
    tedpca = check_tedpca_value(tedpca, is_parser=False)

    # Parse exclude early, so malformed strings fail before any work is done
    utils.parse_volume_indices(exclude)

    # For z-catted files, make sure it's a list of size 1
    if isinstance(data, str):
        data = [data]

    if optcom is not None:
        if not op.isfile(optcom):
            raise OSError("Argument 'optcom' must be an existing file.")

        if "gsr" in gscontrol:
            raise ValueError(
                "Precomputed optimally combined data cannot be combined with "
                "gscontrol='gsr', which is applied to the echo-wise data."
            )

        optcom = op.abspath(optcom)

    LGR.info("Initializing and validating component selection tree")
    selector = ComponentSelector(tree, out_dir)

    # Initialize OutputGenerator with reference image
    ref_img = io.load_ref_img(data=data, n_echos=n_echos)
    io_generator = io.OutputGenerator(
        ref_img,
        convention=convention,
        out_dir=out_dir,
        prefix=prefix,
        config="auto",
        overwrite=overwrite,
        verbose=verbose,
    )

    if t2smap is not None and op.isfile(t2smap):
        t2smap_file = io_generator.get_name("t2star img")
        t2smap = op.abspath(t2smap)
        # Allow users to re-run on same folder
        if t2smap != t2smap_file:
            shutil.copyfile(t2smap, t2smap_file)
    elif t2smap is not None:
        raise OSError("Argument 't2smap' must be an existing file.")

    # Temporal censoring: build the post-dummy sample mask (True = retained) and reject
    # options that cannot yet honor it, before any data are loaded
    sample_mask, retained_input_vols, fit_sample_mask = utils.setup_censoring(
        ref_img,
        dummy_scans=dummy_scans,
        exclude=exclude,
    )
    censoring = fit_sample_mask is not None

    RepLGR.info(
        "TE-dependence analysis was performed on input data using the tedana workflow "
        "\\citep{dupre2021te}."
    )

    mask_img, t2s_limited, user_adaptive_mask = utils.load_mask(
        ref_img,
        mask=mask,
        t2smap=t2smap,
        n_echos=n_echos,
        volumes=retained_input_vols,
    )
    if t2s_limited is not None:
        t2s_full = t2s_limited.copy()

    io_generator.register_mask(mask_img)

    LGR.info(f"Loading input data: {[f for f in data]}")
    data_cat = io.load_data_nilearn(data, mask_img=mask_img, n_echos=n_echos)
    if dummy_scans > 0:
        LGR.warning(f"Removing the first {dummy_scans} volumes as dummy scans.")
        data_cat = data_cat[..., dummy_scans:]

    # Load external regressors if provided
    # Decided to do the validation here so that, if there are issues, an error
    #  will be raised before PCA/ICA
    if (
        "external_regressor_config" in set(selector.tree.keys())
        and selector.tree["external_regressor_config"] is not None
    ):
        external_regressors, selector.tree["external_regressor_config"] = (
            metrics.external.load_validate_external_regressors(
                external_regressors=external_regressors,
                external_regressor_config=selector.tree["external_regressor_config"],
                n_vols=data_cat.shape[2],
                dummy_scans=dummy_scans,
                sample_mask=fit_sample_mask,
            )
        )

    # Record inputs to OutputGenerator
    # TODO: turn this into an IOManager since this isn't really output
    io_generator.register_input(data)

    # Save system info to json
    info_dict = utils.get_system_version_info()
    info_dict["Command"] = tedana_command

    n_samp, n_echos, n_vols = data_cat.shape
    LGR.debug(f"Resulting data shape: {data_cat.shape}")

    # check if TR is 0 (get_tr_seconds also converts msec/usec headers to seconds)
    img_t_r = utils.get_tr_seconds(io_generator.reference_img)
    if img_t_r is None:
        raise OSError(
            "Dataset has a TR of 0. This indicates incorrect"
            " header information. To correct this, we recommend"
            " using this snippet:"
            "\n"
            "https://gist.github.com/jbteves/032c87aeb080dd8de8861cb151bff5d6"
            "\n"
            "to correct your TR to the value it should be."
        )

    if censoring:
        n_retained = int(sample_mask.sum())
        LGR.info(
            f"Censoring {n_vols - n_retained} of {n_vols} volumes "
            f"(input volume indices: {(np.flatnonzero(~sample_mask) + dummy_scans).tolist()}). "
            "Censored volumes are excluded from all estimation, but kept in the outputs."
        )
        RepLGR.info(
            f"{n_vols - n_retained} of {n_vols} volumes were censored. Censored volumes were "
            "excluded from mask generation, T2*/S0 estimation, PCA, ICA, component metrics, "
            "and the estimation of denoising coefficients."
        )
        io_generator.save_file(
            utils.make_censoring_table(sample_mask, dummy_scans=dummy_scans, tr=img_t_r),
            "censoring tsv",
        )
        censoring_metadata = utils.get_censoring_metadata(
            sample_mask,
            dummy_scans=dummy_scans,
            exclude=exclude,
        )
        censoring_metadata["SpectralEstimator"] = (
            "Floating-mean Lomb-Scargle periodogram of retained volumes at their acquisition "
            "times (unnormalized power), used for HFC and component spectra."
        )
        censoring_metadata["CensoredOutputValues"] = (
            "At censored volumes, the denoised time series is the optimally combined data "
            "minus the rejected-component signal estimated from the retained-volume model, "
            "so it still contains any artifact in those volumes. The accepted and rejected "
            "time series are model estimates. Global signal control, if used, was fit to "
            "the retained volumes and applied to every volume. "
            "None of these are valid observations, and "
            "censored volumes must be excluded from downstream analyses."
        )
        if (n_vols - n_retained) / n_vols >= 0.1:
            LGR.warning(
                f"{100 * (n_vols - n_retained) / n_vols:.1f}% of volumes are censored. "
                "Heavy censoring reduces the data available for estimation and can bias "
                "spectral metrics such as HFC."
            )
    else:
        n_retained = n_vols
        censoring_metadata = None
        # An earlier run in this directory may have been censored
        io_generator.remove_stale_file("censoring tsv")
        io_generator.remove_stale_file("censoring json")

    if mixing_file is not None and op.isfile(mixing_file):
        mixing_file = op.abspath(mixing_file)
        # Allow users to re-run on same folder
        mixing_name_output = io_generator.get_name("ICA mixing tsv")
        mixing_file_new_path = op.join(io_generator.out_dir, op.basename(mixing_file))
        if op.basename(mixing_file) != op.basename(mixing_name_output) and not op.isfile(
            mixing_file_new_path
        ):
            shutil.copyfile(mixing_file, mixing_file_new_path)
        else:
            # Add "user_provided" to the mixing file's name if it's identical to the new file name
            # or if there's already a file in the output directory with the same name
            shutil.copyfile(
                mixing_file,
                op.join(io_generator.out_dir, f"user_provided_{op.basename(mixing_file)}"),
            )
    elif mixing_file is not None:
        raise OSError("Argument '--mix' must be an existing file.")

    # Create an adaptive mask with at least 1 good echo, for denoising
    # (from retained volumes only when censoring)
    mask_denoise, masksum_denoise = utils.make_adaptive_mask(
        data_cat[:, :, sample_mask] if censoring else data_cat,
        n_independent_echos=n_independent_echos,
        threshold=1,
        methods=masktype,
        adaptive_mask=user_adaptive_mask,
    )
    if optcom is not None:
        LGR.info(f"Using precomputed optimally combined data: {optcom}")
        RepLGR.info(
            "Precomputed optimally combined data were supplied by the user, "
            "and were used in place of tedana's own combination of the echoes."
        )
        data_optcom = io.load_optcom(
            optcom,
            mask_img=mask_img,
            n_vols=n_vols + dummy_scans,
        )
        data_optcom = data_optcom[:, dummy_scans:]
        # A tool that produced the data may have left voxels empty (e.g., below its own
        # intensity threshold). Voxels that do not vary over the retained volumes cannot
        # be standardized, so they are removed from the masks.
        optcom_sd = (data_optcom[:, sample_mask] if censoring else data_optcom).std(axis=1)
        constant_voxels = (masksum_denoise > 0) & (optcom_sd == 0)
        if constant_voxels.any():
            LGR.warning(
                f"{int(constant_voxels.sum())} voxels in the mask are constant over time in "
                "the precomputed optimally combined data. They are removed from the adaptive "
                "mask, and so from every later step."
            )
            masksum_denoise[constant_voxels] = 0
            mask_denoise[constant_voxels] = 0

        del optcom_sd
        # Voxels outside the denoising mask are zero in tedana's own combination
        data_optcom[masksum_denoise == 0, :] = 0

    LGR.debug(f"Retaining {mask_denoise.sum()}/{n_samp} samples for denoising")
    io_generator.save_file(masksum_denoise, "adaptive mask img")

    # Create an adaptive mask with at least 3 good echoes, for classification
    masksum_clf = masksum_denoise.copy()
    masksum_clf[masksum_clf < 3] = 0
    mask_denoise = mask_denoise.astype(bool)
    mask_clf = masksum_clf.astype(bool)
    RepLGR.info(
        "A two-stage masking procedure was applied, in which a liberal mask "
        "(including voxels with good data in at least the first echo) was used for "
        "optimal combination, T2*/S0 estimation, and denoising, while a more conservative mask "
        "(restricted to voxels with good data in at least the first three echoes) was used for "
        "the component classification procedure."
    )
    LGR.debug(f"Retaining {mask_clf.sum()}/{n_samp} samples for classification")

    if interpolate_failing_voxels and fittype != "curvefit":
        LGR.warning(
            "interpolate_failing_voxels is set but fittype is not 'curvefit'; "
            "interpolation will be skipped."
        )
    if interpolate_failing_voxels and t2smap is not None:
        LGR.warning(
            "interpolate_failing_voxels is set but an external t2smap was provided; "
            "interpolation is only applied when tedana computes the T2*/S0 maps, so "
            "interpolation will be skipped."
        )

    if t2smap is None:
        LGR.info("Computing T2* map")
        t2s_full = decay.t2smap_subworkflow(
            data_cat=data_cat,
            tes=tes,
            fittype=fittype,
            fitmode="all",
            mask_denoise=mask_denoise,
            masksum_denoise=masksum_denoise,
            interpolate_failing_voxels=interpolate_failing_voxels,
            io_generator=io_generator,
            n_threads=n_threads,
            backend=backend,
            sample_mask=fit_sample_mask,
        )

    if censoring:
        # The confounds file does not exist yet if a T2* map was provided
        io_generator.add_df_to_file(
            utils.make_censoring_regressors(sample_mask),
            "confounds tsv",
        )

    # optimally combine data (every volume; PAID weights from retained volumes only)
    if optcom is None:
        data_optcom = combine.make_optcom(
            data_cat,
            tes,
            masksum_denoise,
            t2s=t2s_full,
            combmode=combmode,
            sample_mask=fit_sample_mask,
        )

    del t2s_full

    if "gsr" in gscontrol:
        # regress out global signal
        data_cat, data_optcom = gsc.gscontrol_raw(
            data_cat=data_cat,
            data_optcom=data_optcom,
            n_echos=n_echos,
            io_generator=io_generator,
            tr=img_t_r,
            sample_mask=fit_sample_mask,
        )

    fout = io_generator.save_file(data_optcom, "combined img")
    LGR.info(f"Writing optimally combined data set: {fout}")

    # From here on, the multi-echo data are only used for fitting, except that the
    # per-echo outputs (verbose only) need every volume. Otherwise, keep only the
    # retained volumes, so that the censored ones don't take up memory.
    data_cat_full = data_cat if verbose else None
    if censoring:
        data_cat = data_cat[:, :, sample_mask]

    # Default r_ica results to None as they are expected for the reports
    cluster_labels = None
    similarity_t_sne = None
    fastica_convergence_warning_count = None

    if mixing_file is None:
        # Identify and remove thermal noise from data
        # (fit to retained volumes only when censoring)
        data_reduced, n_components = decomposition.tedpca(
            data_cat,
            data_optcom[:, sample_mask] if censoring else data_optcom,
            mask_clf,
            masksum_clf,
            io_generator,
            tes=tes,
            n_independent_echos=n_independent_echos,
            algorithm=tedpca,
            kdaw=10.0,
            rdaw=1.0,
            low_mem=low_mem,
            sample_mask=fit_sample_mask,
        )
        if verbose:
            if censoring:
                # Keep the time axis; the reduced data are undefined at censored volumes
                data_reduced_full = np.zeros((data_reduced.shape[0], n_vols), dtype=float)
                data_reduced_full[:, sample_mask] = data_reduced
                io_generator.save_file(data_reduced_full, "whitened img", mask=mask_clf)
                del data_reduced_full
            else:
                io_generator.save_file(data_reduced, "whitened img", mask=mask_clf)

        # Perform ICA, calculate metrics, and apply decision tree
        # Restart when ICA fails to converge or too few BOLD components found
        keep_restarting = True
        n_restarts = 0
        seed = fixed_seed

        while keep_restarting:
            (
                mixing,
                seed,
                cluster_labels,
                similarity_t_sne,
                fastica_convergence_warning_count,
                index_quality,
            ) = decomposition.tedica(
                data_reduced,
                n_components,
                seed,
                ica_method,
                n_robust_runs,
                maxit,
                maxrestart=(maxrestart - n_restarts),
                n_threads=n_threads,
            )
            # The seed increases by one with every restart
            n_restarts = seed - fixed_seed

            # Estimate betas and compute selection metrics for mixing matrix
            # generated from dimensionally reduced data using full data (i.e., data
            # with thermal noise)
            necessary_metrics = selector.necessary_metrics
            # The figures require some metrics that might not be used by the decision tree.
            extra_metrics = ["variance explained", "normalized variance explained", "kappa", "rho"]
            necessary_metrics = sorted(list(set(necessary_metrics + extra_metrics)))

            component_table, mixing = metrics.collect.generate_metrics(
                data_cat=data_cat[mask_clf, ...],
                data_optcom=utils.select_data(
                    data_optcom,
                    mask_clf,
                    fit_sample_mask,
                ),
                mixing=mixing,
                adaptive_mask=masksum_clf[mask_clf],
                mask_img=unmask(mask_clf, io_generator.mask),
                tes=tes,
                n_independent_echos=n_independent_echos,
                io_generator=io_generator,
                label="ICA",
                tr=img_t_r,
                metrics=necessary_metrics,
                external_regressors=external_regressors,
                external_regressor_config=selector.tree["external_regressor_config"],
                seed=seed,
                sample_mask=fit_sample_mask,
            )
            LGR.info("Selecting components from ICA results")
            selector = selection.automatic_selection(
                component_table,
                selector,
                n_echos=n_echos,
                n_vols=n_retained,
                n_independent_echos=n_independent_echos,
            )
            n_likely_bold_comps = selector.n_likely_bold_comps_

            if n_likely_bold_comps == 0:
                if ica_method.lower() == "robustica":
                    LGR.warning("No BOLD components found with robustICA mixing matrix.")
                    keep_restarting = False
                elif n_restarts >= maxrestart:
                    LGR.warning(
                        "No BOLD components found, but maximum number of restarts reached."
                    )
                    keep_restarting = False
                else:
                    LGR.warning("No BOLD components found. Re-attempting ICA.")
                    seed += 1
                    n_restarts += 1
                    # If we're going to restart, temporarily allow force overwrite
                    io_generator.overwrite = True
                    # Create a re-initialized selector object if rerunning
                    # Since external_regressor_config might have been expanded to remove
                    # regular expressions immediately after initialization,
                    # store and copy this key
                    tmp_external_regressor_config = selector.tree["external_regressor_config"]
                    selector = ComponentSelector(tree)
                    selector.tree["external_regressor_config"] = tmp_external_regressor_config
                    RepLGR.disabled = True  # Disable the report to avoid duplicate text
            else:
                keep_restarting = False

        RepLGR.disabled = False  # Re-enable the report after the while loop is escaped
        io_generator.overwrite = overwrite  # Re-enable original overwrite behavior
    else:
        LGR.info("Using supplied mixing matrix from ICA")
        mixing = pd.read_table(mixing_file).values
        if censoring:
            if mixing.shape[0] != n_vols:
                raise ValueError(
                    f"With censoring, the supplied mixing matrix must have one row per "
                    f"volume after dummy scan removal ({n_vols}), not {mixing.shape[0]}. "
                    "Retained-only mixing matrices are not supported."
                )

            # Metrics use the retained rows only
            supplied_mixing = mixing
            mixing = supplied_mixing[sample_mask, :]

        # selector = ComponentSelector(tree)
        necessary_metrics = selector.necessary_metrics
        # The figures require some metrics that might not be used by the decision tree.
        extra_metrics = ["variance explained", "normalized variance explained", "kappa", "rho"]
        necessary_metrics = sorted(list(set(necessary_metrics + extra_metrics)))

        component_table, mixing = metrics.collect.generate_metrics(
            data_cat=data_cat[mask_clf, ...],
            data_optcom=utils.select_data(data_optcom, mask_clf, fit_sample_mask),
            mixing=mixing,
            adaptive_mask=masksum_clf[mask_clf],
            mask_img=unmask(mask_clf, io_generator.mask),
            tes=tes,
            n_independent_echos=n_independent_echos,
            io_generator=io_generator,
            label="ICA",
            tr=img_t_r,
            metrics=necessary_metrics,
            external_regressors=external_regressors,
            external_regressor_config=selector.tree["external_regressor_config"],
            seed=fixed_seed,
            sample_mask=fit_sample_mask,
        )
        selector = selection.automatic_selection(
            component_table,
            selector,
            n_echos=n_echos,
            n_vols=n_retained,
            n_independent_echos=n_independent_echos,
        )

        if selector.n_likely_bold_comps_ == 0:
            LGR.warning("No BOLD components found with user-provided ICA mixing matrix.")

    if ica_method.lower() == "robustica":
        # If robustica was used, store number of iterations where ICA failed
        selector.cross_component_metrics_["fastica_convergence_warning_count"] = (
            fastica_convergence_warning_count
        )
        selector.cross_component_metrics_["robustica_mean_index_quality"] = index_quality

    # With censoring, `mixing` so far holds only the retained rows: the fitted ICA values,
    # after generate_metrics' sign flips. Expand it to the full time series.
    mixing_fit = mixing
    if censoring:
        if mixing_file is None:
            mixing, projection_diagnostics = decomposition.project_censored_mixing(
                data_optcom[mask_clf, :],
                mixing_fit,
                sample_mask,
            )
            censoring_metadata.update(projection_diagnostics)
            RepLGR.info(
                "Component time series at censored volumes were estimated by regressing "
                "those volumes onto the component maps estimated from the retained volumes."
            )
        else:
            # Keep the user's censored rows, with the same sign flips as the retained rows
            optimal_sign = component_table["optimal sign"].to_numpy()
            mixing = supplied_mixing * optimal_sign[None, :]
            mixing[sample_mask, :] = mixing_fit
            censoring_metadata["ProjectionMethod"] = (
                "Censored rows of the mixing matrix were taken from the user-supplied "
                "mixing matrix (with the same sign flips as the retained rows)."
            )
            RepLGR.info(
                "Component time series at censored volumes were taken from the "
                "user-supplied mixing matrix."
            )

        io_generator.save_file(censoring_metadata, "censoring json")

    # TODO The ICA mixing matrix should be written out after it is created
    #     It is currently being written after component selection is done
    #     and rewritten if an existing mixing matrix is given as an input
    comp_names = component_table["Component"].values
    mixing_df = pd.DataFrame(data=mixing, columns=comp_names)
    io_generator.save_file(mixing_df, "ICA mixing tsv")

    # calculate the fit of rejected to accepted components to use as a quality measure
    # Note: This adds a column to component_table & needs to run before the table is saved
    # (Both use the retained volumes only.)
    reporting.quality_metrics.calculate_rejected_components_impact(selector, mixing_fit)
    reporting.quality_metrics.calculate_variance_summary(
        selector,
        utils.select_data(data_optcom, mask_clf, fit_sample_mask),
        mixing_fit,
    )

    # Save component selector and tree
    selector.to_files(io_generator)
    # Save metrics and metadata
    metric_metadata = metrics.collect.get_metadata(component_table)
    io_generator.save_file(metric_metadata, "ICA metrics json")

    decomp_metadata = {
        "Method": (
            "Independent components analysis with FastICA algorithm implemented by sklearn. "
        ),
    }
    for comp_name in comp_names:
        decomp_metadata[comp_name] = {
            "Description": "ICA fit to dimensionally-reduced optimally combined data.",
            "Method": "tedana",
        }
    io_generator.save_file(decomp_metadata, "ICA decomposition json")

    if selector.n_likely_bold_comps_ == 0:
        LGR.warning("No BOLD components detected! Please check data and results!")

    # TODO: un-hack separate component_table
    component_table = selector.component_table_

    mixing_orig = mixing.copy()
    mixing_orig_df = mixing_df.copy()
    if tedort:
        comps_accepted = selector.accepted_comps_
        comps_rejected = selector.rejected_comps_
        acc_ts = mixing[:, comps_accepted]
        rej_ts = mixing[:, comps_rejected]
        # Fit the orthogonalization on retained volumes, then apply it to every volume
        betas = np.linalg.lstsq(
            mixing_fit[:, comps_accepted],
            mixing_fit[:, comps_rejected],
            rcond=None,
        )[0]
        pred_rej_ts = np.dot(acc_ts, betas)
        resid = rej_ts - pred_rej_ts
        mixing[:, comps_rejected] = resid
        comp_names = [
            io.add_decomp_prefix(comp, prefix="ICA", max_value=component_table.index.max())
            for comp in range(selector.n_comps_)
        ]

        mixing_df = pd.DataFrame(data=mixing, columns=comp_names)
        io_generator.save_file(mixing_df, "ICA orthogonalized mixing tsv")
        RepLGR.info(
            "Rejected components' time series were then "
            "orthogonalized with respect to accepted components' time "
            "series."
        )

    io.writeresults(
        data_optcom,
        mask=mask_denoise,
        component_table=component_table,
        mixing=mixing,
        io_generator=io_generator,
        mixing_orig=mixing_orig if tedort else None,
        sample_mask=fit_sample_mask,
    )

    # Write out voxel-wise maps of the variance explained by the PCA and ICA decompositions
    reporting.quality_metrics.write_variance_explained_maps(
        data_optcom=data_optcom,
        mixing=mixing,
        component_table=component_table,
        mask=mask_denoise,
        io_generator=io_generator,
        include_pca=mixing_file is None,
        sample_mask=fit_sample_mask,
    )

    if "mir" in gscontrol:
        gsc.minimum_image_regression(
            data_optcom=data_optcom,
            mixing=mixing,
            mask=mask_denoise,
            component_table=component_table,
            classification_tags=selector.classification_tags,
            io_generator=io_generator,
            sample_mask=fit_sample_mask,
        )

    if verbose:
        io.writeresults_echoes(
            data_cat_full,
            mixing,
            mask_denoise,
            component_table,
            io_generator,
            sample_mask=fit_sample_mask,
        )

    # Write out registry of outputs
    io_generator.save_self()

    # Write out BIDS-compatible description file
    derivative_metadata = {
        "Name": "tedana Outputs",
        "BIDSVersion": "1.5.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "tedana",
                "Version": __version__,
                "Description": (
                    "A denoising pipeline for the identification and removal "
                    "of non-BOLD noise from multi-echo fMRI data."
                ),
                "CodeURL": "https://github.com/ME-ICA/tedana",
                "Node": {
                    "Name": info_dict["Node"],
                    "System": info_dict["System"],
                    "Machine": info_dict["Machine"],
                    "Processor": info_dict["Processor"],
                    "Release": info_dict["Release"],
                    "Version": info_dict["Version"],
                },
                "Python": info_dict["Python"],
                "Python_Libraries": info_dict["Python_Libraries"],
                "Command": info_dict["Command"],
            }
        ],
    }
    with open(io_generator.get_name("data description json"), "w") as fo:
        json.dump(derivative_metadata, fo, sort_keys=True, indent=4)

    RepLGR.info(
        "\n\nThis workflow used numpy \\citep{van2011numpy}, scipy \\citep{virtanen2020scipy}, "
        "pandas \\citep{mckinney2010data,reback2020pandas}, "
        "scikit-learn \\citep{pedregosa2011scikit}, "
        "nilearn, bokeh \\citep{bokehmanual}, matplotlib \\citep{Hunter2007}, "
        "and nibabel \\citep{brett_matthew_2019_3233118}."
    )

    RepLGR.info(
        "This workflow also used the Dice similarity index "
        "\\citep{dice1945measures,sorensen1948method}."
    )

    with open(repname) as fo:
        report = [line.rstrip() for line in fo.readlines()]
        report = " ".join(report)
        # Double-spaces reflect new paragraphs
        report = report.replace("  ", "\n\n")

    with open(repname, "w") as fo:
        fo.write(report)

    # Collect BibTeX entries for cited papers
    references = get_description_references(report)

    with open(bibtex_file, "w") as fo:
        fo.write(references)

    if not no_reports:
        LGR.info("Making figures folder with static component maps and timecourse plots.")

        mask_denoise_img = unmask(mask_denoise, io_generator.mask)
        data_denoised, data_accepted, data_rejected = io.denoise_ts(
            data_optcom,
            mixing,
            mask_denoise,
            component_table,
            sample_mask=fit_sample_mask,
        )

        reporting.static_figures.plot_adaptive_mask(
            optcom=data_optcom,
            io_generator=io_generator,
        )
        reporting.static_figures.carpet_plot(
            optcom_ts=data_optcom,
            denoised_ts=data_denoised,
            hikts=data_accepted,
            lowkts=data_rejected,
            mask=mask_denoise_img,
            io_generator=io_generator,
            gscontrol=gscontrol,
            sample_mask=fit_sample_mask,
        )
        reporting.static_figures.comp_figures(
            component_table=component_table,
            mixing=mixing_orig,
            io_generator=io_generator,
            png_cmap=png_cmap,
            sample_mask=fit_sample_mask,
        )
        reporting.static_figures.plot_t2star_and_s0(
            io_generator=io_generator,
            mask=mask_denoise_img,
        )
        if t2smap is None:
            reporting.static_figures.plot_rmse(
                io_generator=io_generator,
            )
            if fittype == "curvefit" and verbose:
                reporting.static_figures.plot_decay_variance(
                    io_generator=io_generator,
                )

        reporting.static_figures.plot_variance_explained_maps(io_generator=io_generator)

        if gscontrol:
            reporting.static_figures.plot_gscontrol(
                io_generator=io_generator,
                gscontrol=gscontrol,
                png_cmap=png_cmap,
                sample_mask=fit_sample_mask,
            )

        if external_regressors is not None:
            reporting.static_figures.plot_external_regressors(
                external_regressors=external_regressors,
                out_file=os.path.join(
                    io_generator.out_dir,
                    "figures",
                    f"{io_generator.prefix}external_regressors_timeseries.svg",
                ),
                tr=img_t_r,
                sample_mask=fit_sample_mask,
            )

            # Compute correlations between external regressors and ICA components,
            # over retained volumes only (censored mixing rows are projected estimates)
            corr_regressors = external_regressors
            corr_mixing = mixing_orig_df
            if fit_sample_mask is not None and isinstance(external_regressors, pd.DataFrame):
                retained_vols = np.flatnonzero(fit_sample_mask)
                corr_regressors = external_regressors.iloc[retained_vols]
                corr_mixing = mixing_orig_df.iloc[retained_vols]

            corr_df = metrics.external.compute_external_regressor_correlations(
                external_regressors=corr_regressors,
                mixing=corr_mixing,
            )

            # Plot the heatmap
            reporting.static_figures.plot_heatmap(
                correlation_df=corr_df,
                component_table=component_table,
                out_file=os.path.join(
                    io_generator.out_dir,
                    "figures",
                    f"{io_generator.prefix}confound_correlations.svg",
                ),
            )

            # Add external regressor correlations to the metrics file
            # Transpose so components are rows (to match component_table structure)
            corr_df_transposed = corr_df.T
            # Add prefix to column names
            corr_df_transposed.columns = [
                f"external regressor correlation {col}" for col in corr_df_transposed.columns
            ]
            # Reset index to match the component_table's row order when read from TSV
            corr_df_transposed = corr_df_transposed.reset_index(drop=True)
            # Add correlation columns to the metrics TSV file
            io_generator.add_df_to_file(corr_df_transposed, "ICA metrics tsv")
            # Add metadata for the new columns to the metrics JSON file
            corr_metadata = metrics.collect.get_metadata(corr_df_transposed)
            io_generator.add_dict_to_file(corr_metadata, "ICA metrics json")

        LGR.info("Generating dynamic report")
        reporting.generate_report(
            io_generator,
            cluster_labels,
            similarity_t_sne,
            censoring_metadata=censoring_metadata,
        )

    # Generate Rica launcher script
    rica.setup_rica_report(out_dir)

    LGR.info("Workflow completed")

    # Add newsletter info to the log
    utils.log_newsletter_info()

    utils.teardown_loggers()


def _main(argv=None):
    """Run the tedana workflow."""
    if argv:
        # relevant for tests when CLI called with tedana_cli._main(args)
        tedana_command = "tedana " + " ".join(argv)
    else:
        tedana_command = "tedana " + " ".join(sys.argv[1:])
    options = _get_parser().parse_args(argv)
    kwargs = vars(options)
    n_threads = kwargs.get("n_threads", 1)
    n_threads = None if n_threads == -1 else n_threads
    with threadpool_limits(limits=n_threads, user_api=None):
        tedana_workflow(**kwargs, tedana_command=tedana_command)


if __name__ == "__main__":
    _main()
