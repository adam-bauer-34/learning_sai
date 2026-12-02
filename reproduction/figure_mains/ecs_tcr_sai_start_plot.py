"""ECS and TCR 5-95 range against window when SAI starts at TMIN vs. later.

For the 2- or 3-region weak-constraint model, one row per (CO2 scenario, SAI
ramp, deg_p_dec) and two panels per row: the 5-95 percentile range of

  - ECS = F1_CO2 ln(2) / L
  - TCR = F1_CO2 ln(2) / (L + EPS G)

with one color per true angle, SAI starting at TMIN solid, and SAI starting at
--sai_start_time dash-dot (marked by a vertical dash-dot line). The right axis
gives the range relative to the prior's. Members are screened as in
theta_learning_extract.py (final/initial cost ratio <= --cost_ratio). By default
(--filled), every curve starts at TMIN from the prior's range.

Step 2 of 2 (step 1: ecs_tcr_extract.py, which writes the caches this reads,
with and without --sai_start_time).

To run (from reproduction/):
    python figure_mains/ecs_tcr_sai_start_plot.py --nreg 2 \
        --scenarios M-ext --sai_start_time 2040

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

from ecs_tcr_extract import QUANTITIES, cache_path, from_arrays
from theta_learning_extract import add_config_args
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

# SAI at TMIN, then delayed; matches theta_learning_sai_start_plot.py
START_LINESTYLES = {"tmin": "solid", "delayed": "dashdot"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.set_defaults(sai_ramps=["fast", "linear", "slow"])
    ap.add_argument("--plo", type=int, default=5, help="lower percentile")
    ap.add_argument("--phi", type=int, default=95, help="upper percentile")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="x-axis limits [year]; default TMIN to one year past the last window")
    ap.add_argument("--filled", action=argparse.BooleanOptionalAction, default=True,
                    help="start every curve at TMIN with the prior's range "
                         "(default; --no-filled to start at the first window)")
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--outfile", default=None,
                    help="where to write the figure (default: a dated file in FIGS_DIR)")
    ap.add_argument("--show", action="store_true", help="show the figure interactively")
    cli = ap.parse_args()
    if cli.sai_start_time is None or cli.sai_start_time <= cli.tmin:
        ap.error(f"--sai_start_time is required and must be later than --tmin ({cli.tmin})")
    return cli


def read_config(cli, scenario, ramp, dpd):
    """Screened ECS and TCR for every (theta, window), the prior's, and the truth,
    from the ecs_tcr_extract.py cache; None (with a warning) if there is none."""

    p = cache_path(cli, scenario, ramp, dpd)
    if not p.exists():
        warnings.warn(f"no ECS/TCR cache at\n  {p}\nleft out of the figure; make it with "
                      "ecs_tcr_extract.py (with and without --sai_start_time)")
        return None
    return from_arrays(np.load(p))


def load_rows(cli):
    """The figure's rows: a title and a list of (start, data) for each."""

    cli_tmin = argparse.Namespace(**{**vars(cli), "sai_start_time": None})
    starts = {"tmin": cli_tmin, "delayed": cli}

    rows = []
    for scenario in cli.scenarios:
        for ramp in cli.sai_ramps:
            for d in cli.deg_p_dec:
                lines = [(s, r) for s, c in starts.items()
                         if (r := read_config(c, scenario, ramp, d)) is not None]
                if not lines:
                    continue
                title = (rf"CO$_2$ Scenario: {SCENARIO_NAMES.get(scenario, scenario)} | "
                         rf"SAI Scenario: {RAMP_NAMES[ramp]}")
                if len(cli.deg_p_dec) > 1:
                    title += rf" | Total SAI Cooling = {total_cooling(cli, d):g} $^\circ$C"
                rows.append({"title": title, "lines": lines})

    if not rows:
        sys.exit("no ECS/TCR caches found for this selection")
    return rows


def prange(x, plo, phi, axis=None):
    return np.nanpercentile(x, phi, axis=axis) - np.nanpercentile(x, plo, axis=axis)


def make_figure(cli, rows):
    plo, phi = cli.plo, cli.phi

    # the prior is the same draw for every configuration of a model
    prior = rows[0]["lines"][0][1]["prior"]
    for row in rows:
        for start, r in row["lines"]:
            for q in QUANTITIES:
                if not np.allclose(r["prior"][q], prior[q], equal_nan=True):
                    warnings.warn(f"{row['title']} ({start}): {q} prior differs from the first row's")
    prior_range = {q: prange(prior[q], plo, phi) for q in QUANTITIES}

    nrows = len(rows)
    fig, ax = plt.subplots(nrows, 2, figsize=(20, 7.5 * nrows), sharex=True, squeeze=False)

    range_max = {q: 0.0 for q in QUANTITIES}
    shown_thetas = set()
    for rowx, row in enumerate(rows):
        for start, r in row["lines"]:
            ls = START_LINESTYLES[start]
            for angx, th in enumerate(cli.thetas):
                if np.isnan(r["truth"]["ECS"][angx]):  # theta missing from this configuration
                    continue
                color = color_list[angx + 1]
                for colx, q in enumerate(QUANTITIES):
                    rng = prange(r["vals"][q][angx], plo, phi, axis=1)
                    x = r["years"]
                    if cli.filled:
                        x = np.hstack([[cli.tmin], x])
                        rng = np.hstack([[prior_range[q]], rng])
                    range_max[q] = max(range_max[q], float(np.nanmax(rng)))
                    ax[rowx, colx].plot(x, rng, linestyle=ls, color=color, zorder=100)
                shown_thetas.add(th)

    for colx, q in enumerate(QUANTITIES):
        y_ub = 1.05 * max(range_max[q], prior_range[q])
        for rowx in range(nrows):
            ax[rowx, colx].set_ylabel(f"{q} {plo}–{phi} Percentile Range [K]",
                                      fontsize=YAXIS_LABEL_FONTSIZE)
            ax[rowx, colx].set_ylim((0, y_ub))

            # the same quantity relative to the prior's range
            ax_rel = ax[rowx, colx].twinx()
            ax_rel.set_ylabel(f"Relative {q} Range [vs prior]",
                              fontsize=YAXIS_LABEL_FONTSIZE, labelpad=15)
            ax_rel.spines["right"].set_visible(True)
            ax_rel.set_ylim((0, y_ub / prior_range[q]))
            ax_rel.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)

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
        Line2D([], [], color=color_list[angx + 1], linestyle="solid",
               label=r"$\vartheta^\dagger=${}$^\circ$".format(th))
        for angx, th in enumerate(cli.thetas) if th in shown_thetas
    ]
    leg = ax[0, 1].legend(handles=theta_handles, loc="upper left", bbox_to_anchor=(1.25, 1.0),
                          ncols=1, frameon=True, fontsize=LEGEND_FONTSIZE)
    ax[0, 1].add_artist(leg)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(ax[0, 1].transAxes.inverted())
    start_years = {"tmin": cli.tmin, "delayed": cli.sai_start_time}
    start_handles = [
        Line2D([], [], color="k", linestyle=START_LINESTYLES[s],
               label=f"SAI Starts in {start_years[s]}")
        for s in START_LINESTYLES
    ]
    ax[0, 1].legend(handles=start_handles, loc="upper left",
                    bbox_to_anchor=(bb.x0, bb.y0 - 0.05), ncols=1, frameon=True,
                    fontsize=LEGEND_FONTSIZE)

    fig.subplots_adjust(hspace=0.25, wspace=0.5)

    for a, label in zip(ax.flatten(), string.ascii_uppercase):
        a.text(0.925, 0.98, label, transform=a.transAxes, fontsize=20,
               fontweight="bold", va="top", ha="left")

    for rowx, row in enumerate(rows):
        y = ax[rowx, 0].get_position().y1 + 0.01
        x = 0.5 * (ax[rowx, 0].get_position().x0 + ax[rowx, 1].get_position().x1)
        fig.text(x, y, row["title"], ha="center", va="bottom",
                 fontsize=ROW_TITLE_FONTSIZE, fontweight="bold")

    return fig


def report(cli, rows):
    """True ECS / TCR, prior ranges, and kept-member counts behind each row."""

    for row in rows:
        for start, r in row["lines"]:
            print(f"{row['title']} | SAI start {start}")
            for q in QUANTITIES:
                print(f"  true {q}: " + ", ".join(
                    f"{th}: {v:.3f}" for th, v in zip(cli.thetas, r["truth"][q])))
                print(f"  prior {q} {cli.plo}-{cli.phi} range: "
                      f"{prange(r['prior'][q], cli.plo, cli.phi):.3f} K")
            print(f"  cost-ratio screen kept min {r['n_kept'].min()} of {cli.n_ens}")


def main():
    cli = parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    rows = load_rows(cli)
    report(cli, rows)
    fig = make_figure(cli, rows)

    if not cli.no_save:
        dpds = "_".join(f"{d:g}" for d in cli.deg_p_dec)
        name = (f"ecs-tcr-range-saistart{cli.sai_start_time}-{cli.nreg}reg"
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
