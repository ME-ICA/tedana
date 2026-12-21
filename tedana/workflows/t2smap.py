"""Estimate T2 and S0, and optimally combine data across TEs."""

import argparse
import datetime
import logging
import os
import os.path as op
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from tedana import __version__, combine, decay, io, utils
from tedana.profiling import get_profiler
from tedana.utils import parse_volume_indices
from tedana.workflows.parser_utils import is_valid_file

LGR = logging.getLogger("GENERAL")
RepLGR = logging.getLogger("REPORT")


def _get_parser():
    """Parse command line inputs for t2smap.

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
            "A set of echo-specific 3D or 4D files in ascending order, "
            "or one 3D or 4D z-concatenated file. "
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
            "Volume indices to exclude from mask generation and T2* and S0 estimation, "
            "but which will be retained in the optimally combined data. "
            "Can be individual indices (e.g., '0,5,10'), ranges (e.g., '5:10'), "
            "or a mix of the two (e.g., '0,5:10,15'). "
            "Indices are 0-based and refer to the input volumes, before dummy scans are "
            "removed; indices within the dummy scans are ignored. "
            "As in Python lists, ranges are start-inclusive and end-exclusive "
            "(for example, '0:5' includes the first [0] through fifth [4] timepoints). "
            "Default is to not exclude any volumes."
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
        "--fitmode",
        dest="fitmode",
        choices=["all", "ts"],
        help=(
            "Monoexponential model fitting scheme. "
            '"all" means that the model is fit, per voxel, across all timepoints. '
            '"ts" means that the model is fit, per voxel and per timepoint.'
        ),
        default="all",
    )
    decay_args.add_argument(
        "--combmode",
        dest="combmode",
        choices=["t2s", "paid"],
        help='Combination scheme for TEs: "t2s" (Posse 1999), "paid" (Poser)',
        default="t2s",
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

    performance_args = parser.add_argument_group("Performance Control")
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
        "--profiling",
        dest="profiling",
        action="store_true",
        help="Log memory, CPU, and (if available) GPU usage "
        "periodically and at major workflow stages. Default is False.",
        default=False,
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
        version=f"t2smap v{__version__}",
    )
    return parser


def t2smap_workflow(
    data,
    tes,
    n_independent_echos=None,
    out_dir=".",
    mask=None,
    prefix="",
    convention="bids",
    dummy_scans=0,
    exclude=None,
    masktype=["dropout"],
    fittype="loglin",
    interpolate_failing_voxels=False,
    fitmode="all",
    combmode="t2s",
    debug=False,
    verbose=False,
    quiet=False,
    overwrite=False,
    n_threads=1,
    backend="cpu",
    profiling=False,
    t2smap_command=None,
):
    """
    Estimate T2 and S0, and optimally combine data across TEs.

    Please remember to cite :footcite:t:`dupre2021te`.

    Parameters
    ----------
    data : :obj:`str` or :obj:`list` of :obj:`str`
        Either a single z-concatenated file (single-entry list or str) or a
        list of echo-specific files, in ascending order. Files may be 3D
        single-volume images or 4D time series.
    tes : :obj:`list`
        List of echo times associated with data. Values should be in seconds
        per BIDS convention. Millisecond values are still accepted but deprecated.
    n_independent_echos : :obj:`int`, optional
        Number of independent echoes to use in goodness of fit metrics (fstat).
        Primarily used for EPTI acquisitions.
        If None, number of echoes will be used. Default is None.
    out_dir : :obj:`str`, optional
        Output directory.
    mask : :obj:`str`, optional
        Binary mask of voxels to include in TE Dependent ANAlysis. Must be spatially
        aligned with `data`.
        If the mask contains integer values greater than 1, it is treated as an
        adaptive mask (e.g., from a previous run of tedana), where each voxel's value
        is the number of echoes with good signal, and ``masktype`` is ignored.
    dummy_scans : :obj:`int`, optional
        Number of dummy scans to remove from the beginning of the data. Default is 0.
        dummy_scans are excluded from the optimally combined data.
    exclude : :obj:`str`, optional
        Volume indices to exclude from mask generation and T2* and S0 estimation,
        but which will be retained in the optimally combined data.
        Can be individual indices (e.g., '0,5,10'), ranges (e.g., '5:10'),
        or a mix of the two (e.g., '0,5:10,15').
        Indices are 0-based and refer to the input volumes, before dummy scans are removed;
        indices within the dummy scans are ignored.
        As in Python lists, ranges are start-inclusive and end-exclusive.
        Default is to not exclude any volumes.
    masktype : :obj:`list` with 'dropout' and/or 'decay' or None, optional
        Method(s) by which to define the adaptive mask. Default is ["dropout"].
    fittype : {'loglin', 'curvefit'}, optional
        Monoexponential fitting method.
        'loglin' means to use the the default linear fit to the log of
        the data.
        'curvefit' means to use a monoexponential fit to the raw data,
        which is slightly slower but may be more accurate.
    interpolate_failing_voxels : :obj:`bool`, optional
        If ``True`` and ``fittype='curvefit'``, replace T2*/S0 values for
        voxels where the monoexponential fit failed with nearest-neighbor
        interpolated values from non-failing neighbors.
        Ignored if ``fittype='loglin'``. Default is ``False``.
    fitmode : {'all', 'ts'}, optional
        Monoexponential model fitting scheme.
        'all' means that the model is fit, per voxel, across all timepoints.
        'ts' means that the model is fit, per voxel and per timepoint.
        Default is 'all'.
    combmode : {'t2s', 'paid'}, optional
        Combination scheme for TEs: 't2s' (Posse 1999, default), 'paid' (Poser).
    verbose : :obj:`bool`, optional
        Generate intermediate and additional files. Default is False.
    overwrite : :obj:`bool`, optional
        If True, force overwriting of files. Default is False.
    n_threads : :obj:`int`, optional
        Number of threads to use. Used by threadpoolctl to set the parameter
        outside of the workflow function, as well as the number of threads to use
        for the decay model fitting. Default is 1.
    backend : {'cpu', 'cuda', 'auto'}, optional
        Compute backend. CUDA currently accelerates curve-fit T2*/S0 estimation
        only. Default is 'cpu'.
    profiling : :obj:`bool`, optional
        Log memory, CPU, and (if available) GPU usage
        periodically and at major workflow stages. Default is False
    t2smap_command : :obj:`str`, optional
        The command used to run t2smap. Default is None.

    Other Parameters
    ----------------
    debug : :obj:`bool`, optional
        Whether to run in debugging mode or not. Default is False.
    quiet : :obj:`bool`, optional
        If True, suppress logging/printing of messages. Default is False.

    Notes
    -----
    This workflow writes out several files, which are described below:

    ================================= =================================================
    Filename                          Content
    ================================= =================================================
    T2starmap.nii.gz                  Estimated T2* 3D map or 4D timeseries.
                                      Will be a 3D map if ``fitmode`` is 'all' and a
                                      4D timeseries if it is 'ts'.
    S0map.nii.gz                      S0 3D map or 4D timeseries.
    desc-limited_T2starmap.nii.gz     Limited T2* map/timeseries. The difference between
                                      the limited and full maps is that, for voxels
                                      affected by dropout where only one echo contains
                                      good data, the full map uses the T2* estimate
                                      from the first two echos, while the limited map
                                      will have a NaN.
    desc-limited_S0map.nii.gz         Limited S0 map/timeseries. The difference between
                                      the limited and full maps is that, for voxels
                                      affected by dropout where only one echo contains
                                      good data, the full map uses the S0 estimate
                                      from the first two echos, while the limited map
                                      will have a NaN.
    desc-optcom_bold.nii.gz           Optimally combined timeseries.
    desc-optcomWeights_statmap.nii.gz Weights used to combine the echoes, with one
                                      volume per echo. Summing each echo's data times
                                      its weights reproduces the optimally combined
                                      timeseries. Not written if ``fitmode`` is 'ts'
                                      and ``combmode`` is 't2s'.
    desc-censoring_timeseries.tsv     Per-volume censoring table, with a JSON sidecar.
                                      Only written if ``exclude`` censors at least
                                      one volume after dummy scan removal.
    ================================= =================================================

    References
    ----------
    .. footbibliography::
    """
    out_dir = op.abspath(out_dir)
    if not op.isdir(out_dir):
        os.mkdir(out_dir)

    # Parse exclude parameter early, so malformed strings fail before any work is done
    parse_volume_indices(exclude)

    # create logfile name
    basename = "t2smap_"
    extension = "tsv"
    start_time = datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")
    logname = op.join(out_dir, (basename + start_time + "." + extension))
    utils.setup_loggers(logname, repname=None, quiet=quiet, debug=debug)
    if profiling:
        profiler = get_profiler(profiling)
        profiler.start()

    LGR.info(f"Using output directory: {out_dir}")

    # Save command into sh file, if the command-line interface was used
    if t2smap_command is not None:
        command_file = open(os.path.join(out_dir, "t2smap_call.sh"), "w")
        command_file.write(t2smap_command)
        command_file.close()
    else:
        # Get variables passed to function if the tedana command is None
        variables = ", ".join(f"{name}={value}" for name, value in locals().items())
        # From variables, remove everything after ", tedana_command"
        variables = variables.split(", t2smap_command")[0]
        t2smap_command = f"t2smap_workflow({variables})"

    # Save system info to json
    info_dict = utils.get_system_version_info()
    info_dict["Command"] = t2smap_command

    # ensure tes are in appropriate format
    tes = [float(te) for te in tes]
    tes = utils.check_te_values(tes)
    n_echos = len(tes)

    # coerce data to samples x echos x time array
    if isinstance(data, str):
        data = [data]

    # Initialize OutputGenerator with reference image
    # XXX: This doesn't support AFNI data yet.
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

    # Build the temporal sample mask (post-dummy; True = retained) before any masking,
    # so that censored volumes can be kept out of the initial EPI mask as well.
    sample_mask, retained_input_vols, fit_sample_mask = utils.setup_censoring(
        ref_img,
        dummy_scans=dummy_scans,
        exclude=exclude,
    )
    censoring = fit_sample_mask is not None
    if censoring and fitmode == "ts":
        raise ValueError(
            "Excluding volumes is not supported for fitmode='ts'. "
            "Please set fitmode='all' or remove the exclude argument."
        )

    if censoring and combmode == "paid" and sample_mask.sum() < 2:
        raise ValueError(
            "PAID combination requires more than one retained volume, "
            f"but only {sample_mask.sum()} volume(s) remain after exclusion."
        )

    mask_img, _, user_adaptive_mask = utils.load_mask(
        ref_img,
        mask=mask,
        t2smap=None,
        n_echos=n_echos,
        volumes=retained_input_vols,
    )
    io_generator.register_mask(mask_img)

    LGR.info(f"Loading input data: {[f for f in data]}")
    data_cat = io.load_data_nilearn(data, mask_img=mask_img, n_echos=n_echos)
    if profiling:
        profiler.mark("data loaded")

    if dummy_scans > 0:
        LGR.warning(f"Removing the first {dummy_scans} volumes as dummy scans.")
        data_cat = data_cat[..., dummy_scans:]

    n_samp, n_echos, n_vols = data_cat.shape
    LGR.debug(f"Resulting data shape: {data_cat.shape}")
    if combmode == "paid" and n_vols == 1:
        raise ValueError("PAID combination requires more than one volume.")

    if censoring:
        n_censored = int((~sample_mask).sum())
        LGR.info(
            f"Excluding {n_censored} volumes from mask generation and T2*/S0 estimation "
            f"(input volume indices: {(np.flatnonzero(~sample_mask) + dummy_scans).tolist()})"
        )

        tr = utils.get_tr_seconds(ref_img)
        if tr is None:
            LGR.warning(
                "The data do not have a valid repetition time in the header, so the "
                "censoring table's 'time' column will be empty."
            )

        io_generator.save_file(
            utils.make_censoring_table(sample_mask, dummy_scans=dummy_scans, tr=tr),
            "censoring tsv",
        )
        io_generator.save_file(
            utils.get_censoring_metadata(sample_mask, dummy_scans=dummy_scans, exclude=exclude),
            "censoring json",
        )
    else:
        # An earlier run in this directory may have been censored
        io_generator.remove_stale_file("censoring tsv")
        io_generator.remove_stale_file("censoring json")

    # Create an adaptive mask with at least 1 good echo, for denoising
    # (from retained volumes only when censoring)
    mask_denoise, masksum_denoise = utils.make_adaptive_mask(
        data_cat[:, :, sample_mask] if censoring else data_cat,
        n_independent_echos=n_independent_echos,
        threshold=1,
        methods=masktype,
        adaptive_mask=user_adaptive_mask,
    )
    LGR.debug(f"Retaining {mask_denoise.sum()}/{n_samp} samples for denoising")
    io_generator.save_file(masksum_denoise, "adaptive mask img")

    if interpolate_failing_voxels and fittype != "curvefit":
        LGR.warning(
            "interpolate_failing_voxels is set but fittype is not 'curvefit'; "
            "interpolation will be skipped."
        )

    LGR.info("Computing T2* map")
    t2s_full = decay.t2smap_subworkflow(
        data_cat=data_cat,
        tes=tes,
        fittype=fittype,
        fitmode=fitmode,
        mask_denoise=mask_denoise,
        masksum_denoise=masksum_denoise,
        interpolate_failing_voxels=interpolate_failing_voxels,
        io_generator=io_generator,
        n_threads=n_threads,
        backend=backend,
        sample_mask=fit_sample_mask,
    )
    if profiling:
        profiler.mark("t2smap computed")
    if censoring:
        io_generator.add_df_to_file(
            utils.make_censoring_regressors(sample_mask),
            "confounds tsv",
        )

    LGR.info("Computing optimal combination")
    # optimally combine data, including the ignored volumes
    # (PAID weights are estimated from retained volumes only)
    data_optcom, optcom_weights = combine.make_optcom(
        data_cat,
        tes,
        masksum_denoise,
        t2s=t2s_full,
        combmode=combmode,
        sample_mask=fit_sample_mask,
        return_weights=True,
    )
    io_generator.save_file(data_optcom, "combined img")
    if optcom_weights.ndim == 2:
        io_generator.save_file(optcom_weights, "combination weights img")
    else:
        # Volume-wise T2* weights (fitmode="ts") have no 4D representation, so are not saved
        LGR.info(
            "Optimal combination weights vary across volumes when fitmode is 'ts' and "
            "combmode is 't2s', so they are not written out."
        )

    # Write out BIDS-compatible description file
    derivative_metadata = {
        "Name": "t2smap Outputs",
        "BIDSVersion": "1.5.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "t2smap",
                "Version": __version__,
                "Description": (
                    "A pipeline estimating T2* from multi-echo fMRI data and "
                    "combining data across echoes."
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

    io_generator.save_file(derivative_metadata, "data description json")
    io_generator.save_self()

    LGR.info("Workflow completed")

    # Add newsletter info to the log
    utils.log_newsletter_info()

    utils.teardown_loggers()


def _main(argv=None):
    """Run the t2smap workflow."""
    if argv:
        # relevant for tests when CLI called with t2smap_cli._main(args)
        t2smap_command = "t2smap " + " ".join(argv)
    else:
        t2smap_command = "t2smap " + " ".join(sys.argv[1:])
    options = _get_parser().parse_args(argv)
    kwargs = vars(options)
    n_threads = kwargs.get("n_threads", 1)
    n_threads = None if n_threads == -1 else n_threads
    with threadpool_limits(limits=n_threads, user_api=None):
        t2smap_workflow(**kwargs, t2smap_command=t2smap_command)


if __name__ == "__main__":
    _main()
