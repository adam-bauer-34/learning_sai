"""Relative theta range by SAI ramp and by CO2 scenario, as bars at two years.

Two stacked panels, one bar group per scenario and one bar per true angle in each
group:

  - top: SAI ramps (--sai_ramps) under one CO2 scenario (--sai_panel_scenario)
  - bottom: CO2 scenarios (--scenarios) under one SAI ramp (--co2_panel_ramp)

Each bar is the posterior 5-95 percentile range of theta relative to the prior's,
shaded at the first --years window (2050) and solid at the second (2100), drawn
over one another. The shaded bar is outlined so its top stays visible when the
solid bar is taller.

Reads the theta_learning_extract.py caches, so members are screened the same way
(final/initial cost ratio <= --cost_ratio).

To run (from reproduction/):
    python figure_mains/theta_range_bars_plot.py --nreg 2 \
        --scenarios H-ext M-ext L-ext VLHO-ext

Adam Michael Bauer
UChicago
"""

import argparse
import string
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from theta_learning_extract import add_config_args, cache_path
from theta_learning_plot import SCENARIO_NAMES
from var_assim.config import FIGS_DIR
from var_assim.plotting.bias_perc_error_over_time import (
    LEGEND_FONTSIZE,
    TICK_LABEL_FONTSIZE,
    XAXIS_LABEL_FONTSIZE,
    YAXIS_LABEL_FONTSIZE,
    color_list,
)
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

RAMP_LABELS = {"fast": "Fast", "linear": "Linear", "slow": "Slow"}
# the long scenario name does not fit under its bar group
TICK_NAMES = SCENARIO_NAMES | {"VLHO-ext": "Very Low\nHigh Overshoot"}
EARLY_ALPHA = 0.35


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.set_defaults(sai_ramps=["fast", "linear", "slow"])
    ap.add_argument("--sai_panel_scenario", default="M-ext",
                    help="CO2 scenario of the SAI-ramp panel")
    ap.add_argument("--co2_panel_ramp", default="linear", choices=["fast", "linear", "slow"],
                    help="SAI ramp of the CO2-scenario panel")
    ap.add_argument("--years", type=int, nargs=2, default=[2050, 2100],
                    metavar=("SHADED", "SOLID"), help="window end years")
    ap.add_argument("--plo", type=int, default=5, help="lower percentile")
    ap.add_argument("--phi", type=int, default=95, help="upper percentile")
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--outfile", default=None,
                    help="where to write the figure (default: a dated file in FIGS_DIR)")
    ap.add_argument("--show", action="store_true", help="show the figure interactively")
    cli = ap.parse_args()
    if len(cli.deg_p_dec) != 1:
        ap.error("give exactly one --deg_p_dec")
    return cli


def prange(x, plo, phi, axis=None):
    return np.nanpercentile(x, phi, axis=axis) - np.nanpercentile(x, plo, axis=axis)


def read_config(cli, scenario, ramp):
    """Relative theta range, (theta, year), and the prior draws of one configuration."""

    p = cache_path(cli, scenario, ramp, cli.deg_p_dec[0])
    if not p.exists():
        warnings.warn(f"{scenario} / {ramp}: no theta cache; make it with "
                      f"theta_learning_extract.py:\n  {p}")
        return None
    c = dict(np.load(p))
    missing = [y for y in cli.years if y not in c["years"]]
    if missing:
        raise ValueError(f"{p.name} has no window(s) {missing}; has {c['years']}")
    if list(c["thetas"]) != cli.thetas:
        raise ValueError(f"{p.name} has thetas {c['thetas']}, expected {cli.thetas}")

    yx = [list(c["years"]).index(y) for y in cli.years]
    rel = prange(c["angles"][:, yx], cli.plo, cli.phi, axis=2) / prange(c["prior"], cli.plo,
                                                                          cli.phi)
    # a theta missing from the configuration has no truth and all-NaN angles
    rel[np.isnan(c["truth"])] = np.nan
    return {"rel": rel, "prior": c["prior"], "n_kept": c["n_kept"]}


def load_panels(cli):
    """The two panels: a title, tick labels, and one configuration per bar group."""

    specs = [
        (rf"CO$_2$ Scenario: {SCENARIO_NAMES.get(cli.sai_panel_scenario, cli.sai_panel_scenario)}",
         "SAI Ramp",
         [(RAMP_LABELS[r], cli.sai_panel_scenario, r) for r in cli.sai_ramps]),
        (f"SAI Ramp: {RAMP_LABELS[cli.co2_panel_ramp]}",
         r"CO$_2$ Scenario",
         [(TICK_NAMES.get(s, s), s, cli.co2_panel_ramp) for s in cli.scenarios]),
    ]
    panels = []
    for title, xlabel, groups in specs:
        groups = [(lab, d) for lab, s, r in groups if (d := read_config(cli, s, r)) is not None]
        if not groups:
            sys.exit(f"no caches for the '{title}' panel")
        panels.append({"title": title, "xlabel": xlabel, "groups": groups})
    return panels


def make_figure(cli, panels):
    # the prior is the same draw for every configuration of a model
    prior = panels[0]["groups"][0][1]["prior"]
    for pan in panels:
        for lab, d in pan["groups"]:
            if not np.allclose(d["prior"], prior, equal_nan=True):
                warnings.warn(f"{pan['title']} / {lab}: prior differs from the first one's")

    nth = len(cli.thetas)
    width = 0.8 / nth
    fig, ax = plt.subplots(2, 1, figsize=(4 * max(len(p["groups"]) for p in panels), 14),
                           sharey=True)

    rel_max = 1.0
    for a, pan in zip(ax, panels):
        for g, (_, d) in enumerate(pan["groups"]):
            for i in range(nth):
                x = g + (i - (nth - 1) / 2) * width
                color = color_list[i + 1]
                early, late = d["rel"][i]
                a.bar(x, early, width, color=color, alpha=EARLY_ALPHA, zorder=10)
                a.bar(x, late, width, color=color, zorder=20)
                # outline on top, so the early bar shows even if the late one is taller
                a.bar(x, early, width, fill=False, edgecolor=color, linewidth=1.5, zorder=30)
                rel_max = max(rel_max, np.nanmax(d["rel"][i]))

        a.axhline(1.0, color="k", linestyle="dashed", linewidth=1.25, zorder=40)
        a.set_xticks(range(len(pan["groups"])), [lab for lab, _ in pan["groups"]])
        a.set_xlim(-0.5, len(pan["groups"]) - 0.5)
        a.set_xlabel(pan["xlabel"], fontsize=XAXIS_LABEL_FONTSIZE)
        a.set_title(pan["title"], fontsize=YAXIS_LABEL_FONTSIZE)
        a.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
        a.tick_params(axis="x", length=0)

    ax[0].set_ylim(0, 1.1 * rel_max)
    # one label for both panels; it is longer than either panel is tall
    fig.supylabel(rf"Relative {cli.plo}–{cli.phi} Range of $\vartheta$ [vs prior]",
                  fontsize=YAXIS_LABEL_FONTSIZE, x=0.06)

    for a, label in zip(ax, string.ascii_uppercase):
        a.text(0.02, 0.98, label, transform=a.transAxes, fontsize=20,
               fontweight="bold", va="top", ha="left", zorder=50)

    theta_handles = [Patch(color=color_list[i + 1],
                           label=r"$\vartheta^\dagger=${}$^\circ$".format(th))
                     for i, th in enumerate(cli.thetas)]
    year_handles = [
        Patch(facecolor="grey", alpha=EARLY_ALPHA, edgecolor="grey", label=str(cli.years[0])),
        Patch(facecolor="grey", label=str(cli.years[1])),
    ]
    # one legend: bbox_inches="tight" leaves out legends attached with add_artist
    spacer = Patch(color="none", label=" ")
    ax[0].legend(handles=[*theta_handles, spacer, *year_handles], loc="upper left",
                 bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=LEGEND_FONTSIZE)

    fig.subplots_adjust(hspace=0.45)
    return fig


def report(cli, panels):
    """The plotted relative ranges, (theta x year), behind each bar group."""

    for pan in panels:
        print(pan["title"])
        for lab, d in pan["groups"]:
            print(f"  {lab.replace(chr(10), ' ')}: kept min {d['n_kept'].min()} of {cli.n_ens}")
            for th, (early, late) in zip(cli.thetas, d["rel"]):
                print(f"    theta {th:2d}: {cli.years[0]} {early:.3f}  {cli.years[1]} {late:.3f}")


def main():
    cli = parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    panels = load_panels(cli)
    report(cli, panels)
    fig = make_figure(cli, panels)

    if not cli.no_save:
        name = (f"theta-range-bars-{cli.nreg}reg-SAIpanel{cli.sai_panel_scenario}"
                f"-ramp{'_'.join(cli.sai_ramps)}-CO2panel{cli.co2_panel_ramp}"
                f"-{'_'.join(cli.scenarios)}-DEGpDEC{cli.deg_p_dec[0]:g}"
                f"-{'_'.join(map(str, cli.years))}-{cli.plo}-{cli.phi}range")
        out = cli.outfile or make_figure_filename(name, outdir=FIGS_DIR / "results")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"figure -> {out}")
    if cli.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
