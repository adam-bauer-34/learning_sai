"""Theta learning grid: screened median, bias, and 5-95 range against window.

Step 2 of 2 (step 1: theta_learning_extract.py, which writes the caches this
reads). One row per (CO2 scenario, SAI ramp), three panels per row, in the style
of analysis/notebooks/grid-bias-error.ipynb:

  - ensemble median angle, with the true angles dashed
  - bias, med(theta) - theta_true
  - 5-95 percentile range, with a second axis relative to the prior's range

Several --deg_p_dec values are either overlaid in each row (one line style per
total SAI cooling) or given rows of their own (--degpdec_layout rows). By
default (--filled), every curve starts at TMIN from the prior: median
--prior_median (15), bias --prior_median - theta_true, and range --prior_range
(25); --no-filled starts them at the first window instead.

To run (from reproduction/):
    python figure_mains/theta_learning_plot.py --nreg 3 \
        --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1 0.2
    python figure_mains/theta_learning_plot.py --nreg 3 \
        --scenarios H-ext M-ext L-ext VLHO-ext --deg_p_dec 0.1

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

from theta_learning_extract import MODELS, add_config_args, cache_path
from var_assim.config import FIGS_DIR
from var_assim.plotting import bias_perc_error_over_time as bpe
from var_assim.plotting.bias_perc_error_over_time import color_list
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

# every font size in the figure is the shared default times this
FONT_SCALE = 1.4
LEGEND_FONTSIZE = FONT_SCALE * bpe.LEGEND_FONTSIZE
ROW_TITLE_FONTSIZE = FONT_SCALE * bpe.ROW_TITLE_FONTSIZE
TICK_LABEL_FONTSIZE = FONT_SCALE * bpe.TICK_LABEL_FONTSIZE
XAXIS_LABEL_FONTSIZE = FONT_SCALE * bpe.XAXIS_LABEL_FONTSIZE
YAXIS_LABEL_FONTSIZE = FONT_SCALE * bpe.YAXIS_LABEL_FONTSIZE
PANEL_LABEL_FONTSIZE = FONT_SCALE * 20

# one per total cooling in overlay mode; dashed is reserved for the true angles
DPD_LINESTYLES = ["solid", "dashdot", "dotted", (0, (5, 1, 1, 1, 1, 1))]

# row-title names; scenarios not listed here keep their run name
SCENARIO_NAMES = {
    "H-ext": "High",
    "M-ext": "Medium",
    "L-ext": "Low",
    "VLHO-ext": "Very Low High Overshoot",
    "ssp245": "SSP2-4.5",
    "ssp585": "SSP5-8.5",
}
RAMP_NAMES = {
    "fast": r"Fast Ramp ($f^{\mathrm{SAI}}_t \propto t^{1/3}$)",
    "linear": r"Linear Ramp ($f^{\mathrm{SAI}}_t \propto t$)",
    "slow": r"Slow Ramp ($f^{\mathrm{SAI}}_t \propto t^3$)",
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--degpdec_layout", default="overlay", choices=["overlay", "rows"],
                    help="overlay deg_p_dec values in each row, or give each its own row")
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
    return ap.parse_args()


def total_cooling(cli, dpd):
    return dpd * cli.n_yrs_ramp / 10


def load_rows(cli):
    """The figure's rows: a title and a list of (deg_p_dec, cache) for each."""

    groups = [(s, r, [d]) for s in cli.scenarios for r in cli.sai_ramps
              for d in cli.deg_p_dec] if cli.degpdec_layout == "rows" else \
             [(s, r, cli.deg_p_dec) for s in cli.scenarios for r in cli.sai_ramps]
    split_dpd = cli.degpdec_layout == "rows" and len(cli.deg_p_dec) > 1

    rows, missing = [], []
    for scenario, ramp, dpds in groups:
        lines = []
        for d in dpds:
            p = cache_path(cli, scenario, ramp, d)
            if p.exists():
                lines.append((d, dict(np.load(p))))
            else:
                missing.append((scenario, ramp, d, p))
        if not lines:
            continue

        title = (rf"CO$_2$ Scenario: {SCENARIO_NAMES.get(scenario, scenario)} | "
                 rf"SAI Scenario: {RAMP_NAMES[ramp]}")
        if split_dpd:
            title += rf" | Total SAI Cooling = {total_cooling(cli, dpds[0]):g} $^\circ$C"
        rows.append({"title": title, "lines": lines})

    if missing:
        warnings.warn("no cache for (scenario, ramp, deg_p_dec) = "
                      + ", ".join(f"({s}, {r}, {d})" for s, r, d, _ in missing)
                      + "; left out of the figure")
    if not rows:
        sys.exit(
            "no caches found for this selection; make them with\n  python "
            "figure_mains/theta_learning_extract.py " + " ".join(sys.argv[1:])
        )
    return rows


def make_figure(cli, rows):
    plo, phi = cli.plo, cli.phi
    dpd_style = {d: DPD_LINESTYLES[i % len(DPD_LINESTYLES)]
                 for i, d in enumerate(cli.deg_p_dec)}
    overlay = cli.degpdec_layout == "overlay"

    # the prior is the same draw for every configuration of a model
    prior = rows[0]["lines"][0][1]["prior"]
    for row in rows:
        for _, c in row["lines"]:
            if not np.allclose(c["prior"], prior, equal_nan=True):
                warnings.warn(f"{row['title']}: prior differs from the first row's")
    prior_range = np.nanpercentile(prior, phi) - np.nanpercentile(prior, plo)
    # with --filled, the TMIN point is the prior; scale to it so it sits at 1
    if cli.filled:
        prior_range = cli.prior_range

    nrows = len(rows)
    fig, ax = plt.subplots(nrows, 3, figsize=(30, 9 * nrows), sharex=True, squeeze=False)

    range_max = 0.0
    shown_thetas = set()
    for rowx, row in enumerate(rows):
        truth_drawn = set()
        for d, c in row["lines"]:
            ls = dpd_style[d] if overlay else "solid"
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
        # extra pad keeps the bottom tick clear of the last year on the x axis
        ax2_rel.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE, pad=12)

    for a in ax[nrows - 1]:
        a.set_xlabel("Year", fontsize=XAXIS_LABEL_FONTSIZE)

    years = rows[0]["lines"][0][1]["years"]
    xlim = cli.xlim if cli.xlim is not None else (cli.tmin, years[-1] + 1)
    for a in ax.flatten():
        for w in years:
            a.axvline(w, linestyle="dotted", color="grey", linewidth=1.25)
        a.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
        a.tick_params(axis="x", pad=8)
        a.set_xlim(xlim)

    # ticks every 25 years from the first year, so it is labeled (x is shared)
    ax[0, 0].set_xticks(np.arange(xlim[0], xlim[1] + 1, 25))

    # legends to the right of the top row: true angles, then total cooling below it
    theta_handles = [
        Line2D([], [], color=color_list[cli.thetas.index(th) + 1], linestyle="solid",
               label=r"$\vartheta^\dagger=${}$^\circ$".format(th))
        for th in cli.thetas if th in shown_thetas
    ]
    leg = ax[0, 2].legend(handles=theta_handles, loc="upper left", bbox_to_anchor=(1.25, 1.0),
                          ncols=1, frameon=True, fontsize=LEGEND_FONTSIZE)

    shown_dpd = sorted({d for row in rows for d, _ in row["lines"]})
    if overlay and len(shown_dpd) > 1:
        ax[0, 2].add_artist(leg)
        fig.canvas.draw()
        bb = leg.get_window_extent().transformed(ax[0, 2].transAxes.inverted())
        dpd_handles = [
            Line2D([], [], color="k", linestyle=dpd_style[d],
                   label=rf"Total SAI Cooling = {total_cooling(cli, d):g} $^\circ$C")
            for d in shown_dpd
        ]
        ax[0, 2].legend(handles=dpd_handles, loc="upper left",
                        bbox_to_anchor=(bb.x0, bb.y0 - 0.05), ncols=1, frameon=True,
                        fontsize=LEGEND_FONTSIZE)

    fig.subplots_adjust(hspace=0.35, wspace=0.35)

    for a, label in zip(ax.flatten(), string.ascii_uppercase):
        a.text(0.925, 0.98, label, transform=a.transAxes, fontsize=PANEL_LABEL_FONTSIZE,
               fontweight="bold", va="top", ha="left")

    for rowx, row in enumerate(rows):
        y = ax[rowx, 1].get_position().y1 + 0.01
        fig.text(0.5, y, row["title"], ha="center", va="bottom",
                 fontsize=ROW_TITLE_FONTSIZE, fontweight="bold")

    return fig


def report(rows):
    """Kept-member counts behind each row, and members with an undefined angle."""

    for row in rows:
        for d, c in row["lines"]:
            n_fin = np.isfinite(c["angles"]).sum(axis=2)
            print(f"{row['title']} | DEGpDEC {d}: finite angles per (theta, window) "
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
        name = (f"theta-learning-{cli.nreg}reg-{'_'.join(cli.scenarios)}"
                f"-ramp{'_'.join(cli.sai_ramps)}-DEGpDEC{dpds}-{cli.degpdec_layout}"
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
