"""Build HTML reports for tedana."""

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from bokeh import __version__ as bokehversion
from bokeh import embed, layouts, models
from jinja2 import Environment, FileSystemLoader
from pybtex.database.input import bibtex
from pybtex.plugin import find_plugin

from tedana import __version__
from tedana.io import OutputGenerator, load_json
from tedana.reporting import dynamic_figures as df

LGR = logging.getLogger("GENERAL")


APA = find_plugin("pybtex.style.formatting", "apa")()
HTML = find_plugin("pybtex.backends", "html")()


def _bib2html(bibliography):
    parser = bibtex.Parser()
    bibliography = parser.parse_file(bibliography)
    formatted_bib = APA.format_bibliography(bibliography)
    bibliography_str = "".join(f"<li>{entry.text.render(HTML)}</li>" for entry in formatted_bib)
    return bibliography_str, bibliography


def _cite2html(bibliography, citekey):
    # Make a list of citekeys and separete double citations
    citekey_list = citekey.split(",") if "," in citekey else [citekey]

    for idx, key in enumerate(citekey_list):
        # Get first author
        first_author = bibliography.entries[key].persons["author"][0]

        # Keep surname only (whatever is before the comma, if there is a comma)
        if "," in str(first_author):
            first_author = str(first_author).split(",")[0]

        # Get publication year
        pub_year = bibliography.entries[key].fields["year"]

        # Return complete citation
        if idx == 0:
            citation = f"{first_author} et al. {pub_year}"
        else:
            citation += f", {first_author} et al. {pub_year}"

    return citation


def _inline_citations(text, bibliography):
    # Find all \citep
    matches = re.finditer(r"\\citep{(.*?)}", text)
    citations = [(match.start(), match.group(1)) for match in matches]

    updated_text = text

    for citation in citations:
        citekey = citation[1]
        matched_string = "\\citep{" + citekey + "}"

        # Convert citation form latex to html
        html_citation = f"({_cite2html(bibliography, citekey)})"
        updated_text = updated_text.replace(matched_string, html_citation, 1)

    return updated_text


def _get_template_env():
    """Create and return Jinja2 environment with template directory."""
    resource_path = Path(__file__).resolve().parent.joinpath("data", "html")

    # Standard Jinja2 environment - no need for special configuration now
    template_env = Environment(loader=FileSystemLoader(str(resource_path)))
    return template_env


#: Carpet plots in the report: (name used by the report's buttons, figure key).
CARPET_FIGURES = (
    ("optcom", "combined carpet svg"),
    ("denoised", "denoised carpet svg"),
    ("accepted", "high kappa carpet svg"),
    ("rejected", "low kappa carpet svg"),
    ("denoised_mir", "mir denoised carpet svg"),
    ("accepted_mir", "ICA accepted mir denoised carpet svg"),
    ("optcom_nogsr", "has gs combined carpet svg"),
)

#: Variance explained maps in the report: (label, figure key).
VARIANCE_EXPLAINED_PLOTS = (
    ("PCA", "PCA varexp svg"),
    ("ICA", "ICA varexp svg"),
    ("ICAAccepted", "ICA accepted varexp svg"),
    ("ICARejected", "ICA rejected varexp svg"),
    ("ICAUnmodeled", "ICA unmodeled varexp svg"),
)


def _report_figure(io_generator, key):
    """Locate a figure relative to the HTML report.

    Parameters
    ----------
    io_generator : :obj:`tedana.io.OutputGenerator`
        The output generator for this workflow.
    key : str
        The figure's description in the output configuration.

    Returns
    -------
    relative_path : str
        The figure's path relative to the directory containing the report.
    exists : bool
        Whether the figure exists.
    """
    figure_path = io_generator.get_name(key)
    report_dir = os.path.dirname(io_generator.get_name("report html"))
    relative_path = Path(os.path.relpath(figure_path, report_dir)).as_posix()
    return f"./{relative_path}", os.path.isfile(figure_path)


def _generate_buttons(io_generator):
    optcom_nogsr_disp = "none"
    optcom_name = ""
    if _report_figure(io_generator, "has gs combined carpet svg")[1]:
        optcom_nogsr_disp = "block"
        optcom_name = "before MIR"

    denoised_mir_disp = "none"
    denoised_name = ""
    if _report_figure(io_generator, "mir denoised carpet svg")[1]:
        denoised_mir_disp = "block"
        denoised_name = "before MIR"

    accepted_mir_disp = "none"
    accepted_name = ""
    if _report_figure(io_generator, "ICA accepted mir denoised carpet svg")[1]:
        accepted_mir_disp = "block"
        accepted_name = "before MIR"

    template_env = _get_template_env()
    template = template_env.get_template("report_carpet_buttons_template.html")

    buttons_html = template.render(
        optcomdisp=optcom_nogsr_disp,
        denoiseddisp=denoised_mir_disp,
        accepteddisp=accepted_mir_disp,
        optcomname=optcom_name,
        denoisedname=denoised_name,
        acceptedname=accepted_name,
    )

    return buttons_html


def _update_template_bokeh(
    bokeh_id,
    info_table,
    about,
    io_generator,
    references,
    bokeh_js,
    buttons,
    tsne,
    tree_table,
    status_table,
    qc_card,
):
    """
    Populate a report with content.

    Parameters
    ----------
    bokeh_id : str
        HTML div created by bokeh.embed.components
    info_table : str
        HTML div created by _generate_info_table()
    about : str
        Reporting information for a given run
    io_generator : :obj:`tedana.io.OutputGenerator`
        The output generator for this workflow, which locates the figures.
    references : str
        BibTeX references associated with the reporting information
    bokeh_js : str
        Javascript created by bokeh.embed.components
    buttons : str
        HTML div created by _generate_buttons()
    tsne : str
        HTML div created by _create_clustering_tsne_plt()
    tree_table : str or None
        HTML table of decision tree nodes created by _generate_tree_tables()
    status_table : str or None
        HTML table of component statuses created by _generate_tree_tables()
    qc_card : list of dict
        Display sections created by _generate_qc_card()

    Returns
    -------
    HTMLReport : an instance of a populated HTML report
    """
    # Rica launcher script, relative to the output directory
    rica_launcher = Path(
        os.path.relpath(io_generator.get_name("Rica launcher py"), io_generator.out_dir),
    ).as_posix()

    # Carpet plots
    carpet_plots = {name: _report_figure(io_generator, key)[0] for name, key in CARPET_FIGURES}
    initial_carpet = carpet_plots["optcom"]

    # Adaptive mask image
    adaptive_mask, adaptive_mask_exists = _report_figure(io_generator, "adaptive mask svg")
    LGR.info(f"Checking for adaptive mask: {adaptive_mask}, exists: {adaptive_mask_exists}")

    # Check for T2* images
    t2star_brain, t2star_brain_exists = _report_figure(io_generator, "t2star svg")
    t2star_histogram, t2star_histogram_exists = _report_figure(
        io_generator,
        "t2star histogram svg",
    )
    t2star_variance, t2star_variance_exists = _report_figure(io_generator, "t2star variance svg")

    # Check for S0 images
    s0_brain, s0_brain_exists = _report_figure(io_generator, "s0 svg")
    s0_histogram, s0_histogram_exists = _report_figure(io_generator, "s0 histogram svg")
    s0_variance, s0_variance_exists = _report_figure(io_generator, "s0 variance svg")
    t2s_s0_covariance, t2s_s0_covariance_exists = _report_figure(
        io_generator,
        "t2star-s0 covariance svg",
    )

    # Check for RMSE images
    rmse_brain, rmse_brain_exists = _report_figure(io_generator, "rmse svg")
    rmse_timeseries, rmse_timeseries_exists = _report_figure(io_generator, "rmse timeseries svg")

    # Check for PCA dimensionality figures
    pca_criteria_plot, pca_criteria_exists = _report_figure(io_generator, "PCA criteria svg")
    pca_variance_plot, pca_variance_exists = _report_figure(
        io_generator,
        "PCA variance explained svg",
    )
    mapca_exists = pca_criteria_exists and pca_variance_exists

    # Check for voxel-wise variance explained maps
    varexp_plots = {}
    for label, key in VARIANCE_EXPLAINED_PLOTS:
        varexp_plot, varexp_exists = _report_figure(io_generator, key)
        if varexp_exists:
            varexp_plots[label] = varexp_plot

    LGR.info(f"Variance explained maps exist: {sorted(varexp_plots)}")
    pca_exists = mapca_exists or "PCA" in varexp_plots

    # Check for gscontrol images
    gsr_file, gsr = _report_figure(io_generator, "gs svg")
    mir_file, mir = _report_figure(io_generator, "t1 like svg")

    # Check if each set of images exists
    t2star_exists = t2star_brain_exists and t2star_histogram_exists
    s0_exists = s0_brain_exists and s0_histogram_exists
    rmse_exists = rmse_brain_exists and rmse_timeseries_exists
    LGR.info(f"T2* files exist: {t2star_exists}")
    LGR.info(f"S0 files exist: {s0_exists}")
    LGR.info(f"RMSE files exist: {rmse_exists}")

    variance_exists = t2star_variance_exists and s0_variance_exists and t2s_s0_covariance_exists
    LGR.info(f"Variance files exist: {variance_exists}")

    # Check for external regressors
    external_regressor_correlations, external_regressors_exist = _report_figure(
        io_generator,
        "external regressor correlations svg",
    )
    LGR.info(f"External regressors exist: {external_regressors_exist}")
    external_regressor_timeseries, external_regressor_timeseries_exist = _report_figure(
        io_generator,
        "external regressors svg",
    )

    # A tab is only rendered if it has content. Info, ICA and Carpet are always populated,
    # but the decay figures are not regenerated by every workflow and the decision tree
    # files are missing from older output directories.
    decay_exists = (
        adaptive_mask_exists or t2star_exists or s0_exists or variance_exists or rmse_exists
    )
    tree_exists = tree_table is not None or status_table is not None
    LGR.info(f"Decay tab exists: {decay_exists}")
    LGR.info(f"Tree tab exists: {tree_exists}")
    LGR.info(f"PCA tab exists: {pca_exists}")

    # Convert bibtex to html
    references, bibliography = _bib2html(references)

    # Update inline citations
    about = _inline_citations(about, bibliography)

    template_env = _get_template_env()
    body_template = template_env.get_template("report_body_template.html")

    body = body_template.render(
        content=bokeh_id,
        info=info_table,
        about=about,
        carpetPlots=carpet_plots,
        ricaLauncher=rica_launcher,
        initialCarpet=initial_carpet,
        adaptiveMask=adaptive_mask,
        adaptiveMaskExists=adaptive_mask_exists,
        t2starBrainPlot=t2star_brain,
        t2starHistogram=t2star_histogram,
        t2starExists=t2star_exists,
        t2starVariancePlot=t2star_variance,
        s0BrainPlot=s0_brain,
        s0Histogram=s0_histogram,
        s0Exists=s0_exists,
        s0VariancePlot=s0_variance,
        t2sS0CovariancePlot=t2s_s0_covariance,
        varianceExists=variance_exists,
        rmseBrainPlot=rmse_brain,
        rmseTimeseries=rmse_timeseries,
        rmseExists=rmse_exists,
        gsr=gsr,
        mir=mir,
        gsrPlot=gsr_file,
        mirPlot=mir_file,
        externalRegressorsExist=external_regressors_exist,
        externalRegressorCorrelations=external_regressor_correlations,
        externalRegressorTimeseriesExist=external_regressor_timeseries_exist,
        externalRegressorTimeseries=external_regressor_timeseries,
        references=references,
        javascript=bokeh_js,
        buttons=buttons,
        tsne=tsne,
        decayExists=decay_exists,
        treeExists=tree_exists,
        treeTable=tree_table,
        statusTable=status_table,
        qcCard=qc_card,
        pcaExists=pca_exists,
        mapcaExists=mapca_exists,
        varexpPlots=varexp_plots,
        pcaCriteriaPlot=pca_criteria_plot,
        pcaVariancePlot=pca_variance_plot,
    )
    return body


def _save_as_html(body):
    """
    Save an HTML report out to a file.

    Parameters
    ----------
    body : str
        Body for HTML report with embedded figures
    """
    template_env = _get_template_env()
    head_template = template_env.get_template("report_head_template.html")

    html = head_template.render(version=__version__, bokehversion=bokehversion, body=body)

    return html


def _generate_info_table(info_dict):
    """Generate a table with relevant information about the system and tedana."""
    info_dict = info_dict["GeneratedBy"][0]
    node_dict = info_dict["Node"]

    template_env = _get_template_env()
    info_template = template_env.get_template("report_info_table_template.html")

    info_html = info_template.render(
        command=info_dict["Command"],
        system=node_dict["System"],
        node=node_dict["Name"],
        release=node_dict["Release"],
        sysversion=node_dict["Version"],
        machine=node_dict["Machine"],
        processor=node_dict["Processor"],
        python=info_dict["Python"],
        python_libraries=info_dict["Python_Libraries"],
        tedana=info_dict["Version"],
    )
    return info_html


def _flatten_tree_value(value):
    """Join list-valued decision tree fields into a single string."""
    if isinstance(value, list):
        return ", ".join(str(sub_value) for sub_value in value)
    return str(value)


def _generate_tree_tables(io_generator):
    """Generate HTML tables describing the decision tree and the component statuses.

    Parameters
    ----------
    io_generator : :obj:`tedana.io.OutputGenerator`
        io_generator object for this workflow's output

    Returns
    -------
    tree_table : :obj:`str` or None
        HTML table of the decision tree nodes, or None if the decision tree json is absent.
    status_table : :obj:`str` or None
        HTML table of the component classification at each node, or None if the tsv is absent.
    """
    table_classes = "pure-table pure-table-striped"

    tree_table = None
    tree_path = io_generator.get_name("ICA decision tree json")
    if os.path.isfile(tree_path):
        # n_true/n_false are only reported by nodes that make a decision, and node_label
        # is a list for some nodes, so neither can be accessed directly.
        rows = [
            {
                "Node": node["outputs"].get("decision_node_idx", ""),
                "Function": node.get("functionname", ""),
                "Decision": _flatten_tree_value(node["outputs"].get("node_label", "")),
                "Components true": node["outputs"].get("n_true", ""),
                "Components false": node["outputs"].get("n_false", ""),
                "Metrics used": _flatten_tree_value(node["outputs"].get("used_metrics", [])),
            }
            for node in load_json(tree_path).get("nodes", [])
        ]
        if rows:
            tree_table = pd.DataFrame(rows).to_html(index=False, border=0, classes=table_classes)
    else:
        LGR.warning("No decision tree json found, so not displaying it in the report")

    status_table = None
    status_path = io_generator.get_name("ICA status table tsv")
    if os.path.isfile(status_path):
        status_table = pd.read_csv(status_path, sep="\t").to_html(
            index=False, border=0, classes=table_classes
        )
    else:
        LGR.warning("No status table found, so not displaying it in the report")

    return tree_table, status_table


def _fmt_num(value, suffix="", decimals=1):
    """Format a possibly-None number for display, returning 'n/a' for None."""
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}{suffix}"


def _generate_qc_card(
    *,
    component_table,
    cross_comp_metrics_dict,
    decay_metrics_dict,
    kappa_elbow,
    rho_elbow,
    n_vols,
    n_comps,
    tree_node_count,
    censoring_dict=None,
):
    """Assemble grouped display rows of precomputed run-level QC values for the summary card.

    ``censoring_dict`` is the censoring JSON sidecar, if the run was censored.

    Returns a list of ``{"title": str, "rows": list}`` sections, where each row is a
    ``{"label": str, "value": str}`` dict. Performs no scientific computation; every
    value is read from precomputed inputs.
    """
    counts = component_table["classification"].value_counts().to_dict()
    n_total = int(len(component_table))
    n_accepted = int(counts.get("accepted", 0))
    n_rejected = int(counts.get("rejected", 0))

    ccm = cross_comp_metrics_dict or {}

    sections = [
        {
            "title": "Components and variance",
            "rows": [
                {
                    "label": "Components",
                    "value": f"{n_total} total | {n_accepted} accepted | {n_rejected} rejected",
                },
                {
                    "label": "Accepted modeled variance",
                    "value": _fmt_num(ccm.get("accepted_variance"), "%"),
                },
                {
                    "label": "Rejected modeled variance",
                    "value": _fmt_num(ccm.get("rejected_variance"), "%"),
                },
                {
                    "label": "Unmodeled variance",
                    "value": _fmt_num(ccm.get("unmodeled_variance"), "%"),
                },
                {
                    "label": "Retained variance",
                    "value": _fmt_num(ccm.get("retained_variance"), "%"),
                },
            ],
        },
        {
            "title": "Decision criteria",
            "rows": [
                {"label": "Kappa elbow", "value": _fmt_num(kappa_elbow, decimals=2)},
                {"label": "Rho elbow", "value": _fmt_num(rho_elbow, decimals=2)},
                {
                    "label": "Decision-tree nodes",
                    "value": "n/a" if tree_node_count is None else str(tree_node_count),
                },
            ],
        },
        {
            "title": "Data dimensions",
            "rows": [
                {
                    "label": "Dimensions",
                    "value": (
                        f"{n_vols} volumes | {ccm.get('n_echos', 'n/a')} echoes | "
                        f"{n_comps} components"
                    ),
                },
            ],
        },
    ]

    if decay_metrics_dict:
        decay_rows = []
        # T2* is stored in seconds; display it in milliseconds.
        t2star_mean = decay_metrics_dict.get("t2star_mean")
        decay_rows.append(
            {
                "label": "Mean T2*",
                "value": _fmt_num(None if t2star_mean is None else 1000 * t2star_mean, " ms"),
            }
        )
        decay_rows.append(
            {"label": "Median RMSE", "value": _fmt_num(decay_metrics_dict.get("rmse_median"))}
        )
        fit_vox = decay_metrics_dict.get("n_voxels_fit_mask")
        base_vox = decay_metrics_dict.get("n_voxels_base_mask")
        fit_vox_txt = "n/a" if fit_vox is None else str(fit_vox)
        base_vox_txt = "n/a" if base_vox is None else str(base_vox)
        decay_rows.append(
            {
                "label": "Fit-mask voxels",
                "value": f"{fit_vox_txt} of {base_vox_txt} base-mask voxels",
            }
        )
        good_echo_counts = decay_metrics_dict.get("good_echo_voxel_counts")
        if good_echo_counts:
            # JSON round-tripping turns the integer keys into strings.
            good_echo_txt = " | ".join(
                f"{n_echoes} echoes: {good_echo_counts[key]}"
                for n_echoes, key in sorted((int(k), k) for k in good_echo_counts)
            )
            decay_rows.append({"label": "Voxels by good-echo count", "value": good_echo_txt})
        if decay_metrics_dict.get("n_fit_failures") is not None:
            after = decay_metrics_dict.get("n_fit_failures_after_interpolation")
            after_txt = "n/a" if after is None else str(after)
            decay_rows.append(
                {
                    "label": "Fit failures",
                    "value": (
                        f"{decay_metrics_dict['n_fit_failures']} first-pass | "
                        f"{after_txt} after interpolation"
                    ),
                }
            )
        sections.append({"title": "Decay model", "rows": decay_rows})

    if censoring_dict:
        n_retained = censoring_dict.get("NumberOfRetainedVolumes")
        n_censored = censoring_dict.get("NumberOfCensoredVolumes")
        fraction = censoring_dict.get("CensoredFraction")
        censoring_rows = [
            {
                "label": "Volumes",
                "value": (
                    f"{n_retained} retained | {n_censored} censored "
                    f"({_fmt_num(None if fraction is None else 100 * fraction, '%')})"
                ),
            },
            {
                "label": "Longest censored run",
                "value": str(censoring_dict.get("LongestCensoredRun", "n/a")),
            },
        ]
        condition_number = censoring_dict.get("ProjectionMapsConditionNumber")
        if condition_number is not None:
            censoring_rows.append(
                {
                    "label": "Projection condition number",
                    "value": _fmt_num(condition_number),
                }
            )

        correlations = censoring_dict.get("RetainedProjectionCorrelation")
        if correlations:
            censoring_rows.append(
                {
                    "label": "Projection vs. fitted correlation",
                    "value": (
                        f"min {np.min(correlations):.3f} | median {np.median(correlations):.3f}"
                    ),
                }
            )

        censoring_rows.append(
            {
                "label": "Censored output values",
                "value": "Not valid observations; exclude censored volumes downstream",
            }
        )
        sections.append({"title": "Temporal censoring", "rows": censoring_rows})

    return sections


def generate_report(
    io_generator: OutputGenerator,
    cluster_labels,
    similarity_t_sne,
    censoring_metadata=None,
) -> None:
    """Generate an HTML report.

    Parameters
    ----------
    io_generator : :obj:`tedana.io.OutputGenerator`
        io_generator object for this workflow's output
    censoring_metadata : :obj:`dict` or None, optional
        Contents of this run's censoring JSON sidecar, for the summary card.
        Default is None (nothing censored).

    Notes
    -----
    This writes out an HTML report to a file.
    """
    # Load the component time series
    comp_ts_path = io_generator.get_name("ICA mixing tsv")
    comp_ts_df = pd.read_csv(comp_ts_path, sep="\t", encoding="utf=8")
    n_vols, n_comps = comp_ts_df.shape

    # Load the component table
    comptable_path = io_generator.get_name("ICA metrics tsv")
    comptable_cds = df._create_data_struct(comptable_path)
    component_table = pd.read_csv(comptable_path, sep="\t")
    n_total = len(component_table)
    n_accepted = (component_table["classification"] == "accepted").sum()
    n_rejected = (component_table["classification"] == "rejected").sum()

    # Load the cross component metrics, including the kappa & rho elbows
    cross_component_metrics_path = io_generator.get_name("ICA cross component metrics json")
    cross_comp_metrics_dict = load_json(cross_component_metrics_path)

    def get_elbow_val(elbow_prefix):
        """
        Find cross component metrics that begin with elbow_prefix and output the value.

        Current prefixes are kappa_elbow_kundu and rho_elbow_kundu.

        This flexibility means anything that begins [kappa/rho]_elbow will be found and
        used regardless of the suffix. If more than one metric has the prefix then the
        alphabetically first one will be used and a warning will be logged.

        Parameters
        ----------
        elbow_prefix : str
            The prefix to look for in the cross component metrics
        """
        elbow_keys = [k for k in cross_comp_metrics_dict.keys() if elbow_prefix in k]
        elbow_keys.sort()
        if len(elbow_keys) == 0:
            LGR.warning(
                f"No {elbow_prefix} saved in cross_component_metrics so not displaying in report"
            )
            return None
        elif len(elbow_keys) == 1:
            return cross_comp_metrics_dict[elbow_keys[0]]
        else:
            printed_key = elbow_keys[0]
            unprinted_keys = elbow_keys[1:]

            LGR.warning(
                "More than one key saved in cross_component_metrics begins with "
                f"{elbow_prefix}. The lines on the plots will be for {printed_key} "
                f"NOT {unprinted_keys}"
            )
            return cross_comp_metrics_dict[printed_key]

    kappa_elbow = get_elbow_val("kappa_elbow")
    rho_elbow = get_elbow_val("rho_elbow")

    # Create kappa rho plot
    kappa_rho_plot = df._create_kr_plt(comptable_cds, kappa_elbow=kappa_elbow, rho_elbow=rho_elbow)

    # Create sorted plots
    kappa_sorted_plot = df._create_sorted_plt(
        comptable_cds,
        n_comps,
        "kappa_rank",
        "kappa",
        title="Kappa Rank",
        x_label="Components sorted by Kappa",
        y_label="Kappa",
        elbow=kappa_elbow,
    )
    rho_sorted_plot = df._create_sorted_plt(
        comptable_cds,
        n_comps,
        "rho_rank",
        "rho",
        title="Rho Rank",
        x_label="Components sorted by Rho",
        y_label="Rho",
        elbow=rho_elbow,
    )
    varexp_pie_plot = df._create_varexp_pie_plt(
        comptable_cds,
        n_total=n_total,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
    )

    # Create clustering plot
    if cluster_labels is not None:
        clustering_tsne_plot = df._create_clustering_tsne_plt(cluster_labels, similarity_t_sne)
        tsne_script, tsne_div = embed.components(clustering_tsne_plot)
        tsne_html = f"{tsne_script}"
        tsne_html += (
            f"<div class='tsne-plots'><h1>Robust ICA component clustering</h1>{tsne_div}</div>"
        )
    else:
        tsne_html = ""

    # link all dynamic figures
    figs = [kappa_rho_plot, kappa_sorted_plot, rho_sorted_plot, varexp_pie_plot]

    div_content = models.Div(width=500, height=750, height_policy="fixed")

    for fig in figs:
        df._link_figures(fig, comptable_cds, div_content, io_generator)

    # Create a layout
    app = layouts.gridplot(
        [
            [
                layouts.row(
                    layouts.column(
                        layouts.row(kappa_rho_plot, varexp_pie_plot),
                        layouts.row(rho_sorted_plot, kappa_sorted_plot),
                    ),
                    layouts.column(div_content),
                )
            ]
        ],
        toolbar_location="left",
    )

    # Embed for reporting and save out HTML
    kr_script, kr_div = embed.components(app)

    # Generate html of buttons (only for images that were generated)
    buttons_html = _generate_buttons(io_generator)

    # Read in relevant methods
    with open(io_generator.get_name("boilerplate txt"), "r+") as f:
        about = f.read()

    references = io_generator.get_name("references bib")

    # Read info table
    data_descr_path = io_generator.get_name("data description json")
    data_descr_dict = load_json(data_descr_path)

    # Create info table
    info_table = _generate_info_table(data_descr_dict)

    # Create the decision tree tables
    tree_table, status_table = _generate_tree_tables(io_generator)

    # Read the precomputed decay metrics, if present.
    decay_metrics_dict = None
    decay_metrics_path = io_generator.get_name("decay metrics json")
    if os.path.exists(decay_metrics_path):
        decay_metrics_dict = load_json(decay_metrics_path)

    # Number of decision-tree nodes, if the tree JSON exists.
    tree_node_count = None
    tree_path = io_generator.get_name("ICA decision tree json")
    if os.path.exists(tree_path):
        tree_data = load_json(tree_path)
        nodes = tree_data.get("nodes")
        if nodes is not None:
            tree_node_count = len(nodes)

    qc_card = _generate_qc_card(
        component_table=component_table,
        cross_comp_metrics_dict=cross_comp_metrics_dict,
        decay_metrics_dict=decay_metrics_dict,
        kappa_elbow=kappa_elbow,
        rho_elbow=rho_elbow,
        n_vols=n_vols,
        n_comps=n_comps,
        tree_node_count=tree_node_count,
        censoring_dict=censoring_metadata,
    )

    body = _update_template_bokeh(
        bokeh_id=kr_div,
        info_table=info_table,
        about=about,
        references=references,
        io_generator=io_generator,
        bokeh_js=kr_script,
        buttons=buttons_html,
        tsne=tsne_html,
        tree_table=tree_table,
        status_table=status_table,
        qc_card=qc_card,
    )
    html = _save_as_html(body)
    with open(io_generator.get_name("report html"), "wb") as f:
        f.write(html.encode("utf-8"))
