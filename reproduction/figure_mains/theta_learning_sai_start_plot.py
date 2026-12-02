"""Theta learning when SAI starts at TMIN vs. later: median, bias, and 5-95 range.

Same panels as theta_learning_plot.py, one row per (CO2 scenario, SAI ramp,
deg_p_dec). Each row overlays two runs: SAI starting at TMIN (solid) and SAI
starting at --sai_start_time (dash-dot), with the delayed start marked by a
vertical dash-dot line. Both runs are read from the theta_learning_extract.py
caches; the delayed one is made by passing it the same --sai_start_time.

To run (from reproduction/):
    python figure_mains/theta_learning_extract.py --nreg 2 \
        --scenarios ssp245 --sai_ramps fast linear slow
    python figure_mains/theta_learning_extract.py --nreg 2 \
        --scenarios ssp245 --sai_ramps fast linear slow --sai_start_time 2040
    python figure_mains/theta_learning_sai_start_plot.py --nreg 2 \
        --scenarios ssp245 --sai_ramps fast linear slow --sai_start_time 2040

Adam Michael Bauer
UChicago
"""

import argparse
import string
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from theta_learning_extract import add_config_args, cache_path
from theta_learning_plot import RAMP_NAMES, SCENARIO_NAMES, total_cooling
from var_assim.config import FIGS_DIR
from var_assim.plotting.bias_perc_error_over_time import (
    LEGEND_FONTSIZE,
    ROW_TITLE_FONTSIZE,
    TICK_LABEL_FONTSIZE,
    XAXIS_LABEL_FONTSIZE,
    YAXIS_LABEL_FONTSIZE,
    color_list,
)
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

# SAI at TMIN, then delayed; dashed is reserved for the true angles
START_LINESTYLES = {"tmin": "solid", "delayed": "dashdot"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--plo", type=int, default=5, help="lower percentile")
    ap.add_argument("--phi", type=int, default=95, help="upper percentile")
    ap.add_argument("--ylim_offset", type=float, default=5,
                    help="range panel upper limit = prior range + this (or the data max)")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="x-axis limits [year]; default TMIN to one year past the last window")
    ap.add_argument("--filled", action=argparse.BooleanOptionalAction, default=True,
                    help="start every curve at TMIN with the prior's median and range "
                         "(default; --no-filled to start at the first window)")
    ap.add_argument("--prior_median", type=float, default=15.0,
                    help="prior median angle used at TMIN with --filled [°]")
    ap.add_argument("--prior_range", type=float, default=25.0,
                    help="prior 5-95 percentile range used at TMIN with --filled [°]")
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--outfile", default=None,
                    help="where to write the figure (default: a dated file in FIGS_DIR)")
    ap.add_argument("--show", action="store_true", help="show the figure interactively")
    cli = ap.parse_args()
    if cli.sai_start_time is None or cli.sai_start_time <= cli.tmin:
        ap.error(f"--sai_start_time is required and must be later than --tmin ({cli.tmin})")
    return cli


def load_rows(cli):
    """The figure's rows: a title and a list of (start, cache) for each."""

    cli_tmin = argparse.Namespace(**{**vars(cli), "sai_start_time": None})
    starts = {"tmin": cli_tmin, "delayed": cli}

    rows, missing = [], []
    for scenario in cli.scenarios:
        for ramp in cli.sai_ramps:
            for d in cli.deg_p_dec:
                lines = []
                for start, c in starts.items():
                    p = cache_path(c, scenario, ramp, d)
                    if p.exists():
                        lines.append((start, dict(np.load(p))))
                    else:
                        missing.append(p)
                if not lines:
                    continue
                if len(lines) == 2 and not np.array_equal(lines[0][1]["years"],
                                                          lines[1][1]["years"]):
                    warnings.warn(f"{scenario} / {ramp} / {d}: the two SAI starts have "
                                  "different windows")

                title = (rf"CO$_2$ Scenario: {SCENARIO_NAMES.get(scenario, scenario)} | "
                         rf"SAI Scenario: {RAMP_NAMES[ramp]}")
                if len(cli.deg_p_dec) > 1:
                    title += rf" | Total SAI Cooling = {total_cooling(cli, d):g} $^\circ$C"
                rows.append({"title": title, "lines": lines})

    if missing:
        warnings.warn("no cache at\n  " + "\n  ".join(map(str, missing))
                      + "\nleft out of the figure; make them with theta_learning_extract.py "
                      "(with and without --sai_start_time)")
    if not rows:
        sys.exit("no caches found for this selection")
    return rows


def make_figure(cli, rows):
    plo, phi = cli.plo, cli.phi

    # the prior is the same draw for every configuration of a model
    prior = rows[0]["lines"][0][1]["prior"]
    for row in rows:
        for start, c in row["lines"]:
            if not np.allclose(c["prior"], prior, equal_nan=True):
                warnings.warn(f"{row['title']} ({start}): prior differs from the first row's")
    prior_range = np.nanpercentile(prior, phi) - np.nanpercentile(prior, plo)
    # with --filled, the TMIN point is the prior; scale to it so it sits at 1
    if cli.filled:
        prior_range = cli.prior_range

    nrows = len(rows)
    fig, ax = plt.subplots(nrows, 3, figsize=(30, 7.5 * nrows), sharex=True, squeeze=False)

    range_max = 0.0
    shown_thetas = set()
    for rowx, row in enumerate(rows):
        truth_drawn = set()
        for start, c in row["lines"]:
            ls = START_LINESTYLES[start]
            years = c["years"]
            for angx, th in enumerate(c["thetas"]):
                tr = c["truth"][angx]
                if np.isnan(tr):  # theta missing from this configuration
                    continue
                color = color_list[cli.thetas.index(int(th)) + 1]
                ang = c["angles"][angx]
                med = np.nanmedian(ang, axis=1)
                rng = np.nanpercentile(ang, phi, axis=1) - np.nanpercentile(ang, plo, axis=1)
                x = years
                if cli.filled:
                    x = np.hstack([[cli.tmin], years])
                    med = np.hstack([[cli.prior_median], med])
                    rng = np.hstack([[cli.prior_range], rng])
                range_max = max(range_max, float(np.nanmax(rng)))

                ax[rowx, 0].plot(x, med, linestyle=ls, color=color, zorder=100)
                if th not in truth_drawn:
                    ax[rowx, 0].axhline(tr, linestyle="dashed", linewidth=1.25, color=color)
                    truth_drawn.add(th)
                ax[rowx, 1].plot(x, med - tr, linestyle=ls, color=color, zorder=100)
                ax[rowx, 2].plot(x, rng, linestyle=ls, color=color, zorder=100)
                shown_thetas.add(int(th))

    y_ub = max(prior_range + cli.ylim_offset, 1.05 * range_max)
    for rowx in range(nrows):
        ax[rowx, 0].set_ylabel(r"med$(\vartheta)$ [°]", fontsize=YAXIS_LABEL_FONTSIZE)
        ax[rowx, 1].set_ylabel(r"med$(\vartheta) - \vartheta^\dagger$ [°]",
                               fontsize=YAXIS_LABEL_FONTSIZE)
        ax[rowx, 1].axhline(0, color="k", linestyle="solid")
        ax[rowx, 2].set_ylabel(f"{plo}–{phi} Percentile Range [°]",
                               fontsize=YAXIS_LABEL_FONTSIZE)
        ax[rowx, 2].set_ylim((0, y_ub))

        # the same quantity relative to the prior's range
        ax2_rel = ax[rowx, 2].twinx()
        ax2_rel.set_ylabel(f"Relative {plo}–{phi} Range [vs prior]",
                           fontsize=YAXIS_LABEL_FONTSIZE, labelpad=15)
        ax2_rel.spines["right"].set_visible(True)
        ax2_rel.set_ylim((0, y_ub / prior_range))
        ax2_rel.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)

    for a in ax[nrows - 1]:
        a.set_xlabel("Year", fontsize=XAXIS_LABEL_FONTSIZE)

    years = rows[0]["lines"][0][1]["years"]
    xlim = cli.xlim if cli.xlim is not None else (cli.tmin, years[-1] + 1)
    for a in ax.flatten():
        for w in years:
            a.axvline(w, linestyle="dotted", color="grey", linewidth=1.25)
        a.axvline(cli.sai_start_time, linestyle=START_LINESTYLES["delayed"], color="k",
                  linewidth=1.5)
        a.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
        a.set_xlim(xlim)

    # legends to the right of the top row: true angles, then SAI start below it
    theta_handles = [
        Line2D([], [], color=color_list[cli.thetas.index(th) + 1], linestyle="solid",
               label=r"$\vartheta^\dagger=${}$^\circ$".format(th))
        for th in cli.thetas if th in shown_thetas
    ]
    leg = ax[0, 2].legend(handles=theta_handles, loc="upper left", bbox_to_anchor=(1.25, 1.0),
                          ncols=1, frameon=True, fontsize=LEGEND_FONTSIZE)
    ax[0, 2].add_artist(leg)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(ax[0, 2].transAxes.inverted())
    start_years = {"tmin": cli.tmin, "delayed": cli.sai_start_time}
    start_handles = [
        Line2D([], [], color="k", linestyle=START_LINESTYLES[s],
               label=f"SAI Starts in {start_years[s]}")
        for s in START_LINESTYLES
    ]
    ax[0, 2].legend(handles=start_handles, loc="upper left",
                    bbox_to_anchor=(bb.x0, bb.y0 - 0.05), ncols=1, frameon=True,
                    fontsize=LEGEND_FONTSIZE)

    fig.subplots_adjust(hspace=0.25)

    for a, label in zip(ax.flatten(), string.ascii_uppercase):
        a.text(0.925, 0.98, label, transform=a.transAxes, fontsize=20,
               fontweight="bold", va="top", ha="left")

    for rowx, row in enumerate(rows):
        y = ax[rowx, 1].get_position().y1 + 0.01
        fig.text(0.5, y, row["title"], ha="center", va="bottom",
                 fontsize=ROW_TITLE_FONTSIZE, fontweight="bold")

    return fig


def report(rows):
    """Kept-member counts behind each row, and members with an undefined angle."""

    for row in rows:
        for start, c in row["lines"]:
            n_fin = np.isfinite(c["angles"]).sum(axis=2)
            print(f"{row['title']} | SAI start {start}: finite angles per (theta, window) "
                  f"min {n_fin.min()} / max {n_fin.max()} of {c['angles'].shape[2]}; "
                  f"cost-ratio screen kept min {c['n_kept'].min()}")


def main():
    cli = parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    rows = load_rows(cli)
    report(rows)
    fig = make_figure(cli, rows)

    if not cli.no_save:
        dpds = "_".join(f"{d:g}" for d in cli.deg_p_dec)
        name = (f"theta-learning-saistart{cli.sai_start_time}-{cli.nreg}reg"
                f"-{'_'.join(cli.scenarios)}-ramp{'_'.join(cli.sai_ramps)}-DEGpDEC{dpds}"
                f"-{cli.plo}-{cli.phi}range{'_filled' if cli.filled else ''}")
        out = cli.outfile or make_figure_filename(name, outdir=FIGS_DIR / "results")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"figure -> {out}")
    if cli.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
