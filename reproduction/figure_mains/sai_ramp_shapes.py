"""SAI cooling over time for the three ramp shapes -- fast (t^1/3), linear, slow (t^3).

SAI starts in 2025, offsets 0.1 deg C / decade, ramps up over 50 years, and is held
constant to 2100. The curves come straight from `EmissionsBaseline`, so they are the
same ramps the model runs use.

To run (from reproduction/):
    python figure_mains/sai_ramp_shapes.py [--no-save] [--show]

Adam Michael Bauer
UChicago
"""

import argparse
import logging
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt

from var_assim.config import FIGS_DIR
from var_assim.emis import EmissionsBaseline
from var_assim.plotting.bias_perc_error_over_time import (
    LEGEND_FONTSIZE,
    TICK_LABEL_FONTSIZE,
    XAXIS_LABEL_FONTSIZE,
    YAXIS_LABEL_FONTSIZE,
    color_list,
)
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

SCENARIO = "M-ext"  # only sets the CO2 file read (input/scenariomip7_conc_paths.csv); the SAI ramp ignores it
SAI_START = 2025
TMAX = 2100
DEG_P_DEC = 0.1
N_YRS_RAMP = 50

RAMPS = ["fast", "linear", "slow"]
RAMP_LABELS = {
    "fast": r"Fast ($\Delta T\,(t/N)^{1/3}$)",
    "linear": r"Linear ($\Delta T\,(t/N)$)",
    "slow": r"Slow ($\Delta T\,(t/N)^{3}$)",
}
# Okabe-Ito, index 0 (black) reserved for reference lines
RAMP_COLORS = {r: color_list[i + 1] for i, r in enumerate(RAMPS)}


def sai_cooling(ramp):
    """Years and SAI cooling [deg C] for one ramp shape.

    `EmissionsBaseline` stores emissions = cooling * (L + G * EPS) / F_EFF_GEO, so
    with L = 1, G = 0 and F_EFF_GEO = 1 the emissions are the cooling itself.
    """

    args = SimpleNamespace(scenario=SCENARIO, sai_ramp=ramp, deg_p_dec=DEG_P_DEC)
    prior = SimpleNamespace(L_CEN=1.0, G_CEN=0.0, EPS_CEN=0.0)
    truth = SimpleNamespace(F_EFF_GEO_TR=1.0)
    e = EmissionsBaseline(
        logging.getLogger(__name__),
        args,
        SAI_START,
        TMAX,
        geo=True,
        Prior=prior,
        Truth=truth,
        T_START=SAI_START,
        T_END=SAI_START + N_YRS_RAMP,
        print_level=0,
    )

    return e.times_ext, e.emis["geo"]


def make_figure():
    fig, ax = plt.subplots(figsize=(8, 6))

    for ramp in RAMPS:
        t, cool = sai_cooling(ramp)
        ax.plot(t, cool, linestyle="solid", color=RAMP_COLORS[ramp],
                label=RAMP_LABELS[ramp])

    ax.set_xlim(SAI_START, TMAX)
    ax.set_ylim(0, None)
    # units are the paper convention: square brackets, not parentheses
    ax.set_xlabel("Year", fontsize=XAXIS_LABEL_FONTSIZE)
    ax.set_ylabel("SAI Cooling [°C]", fontsize=YAXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE - 3)
    # nudged right so the line samples clear the slow ramp
    ax.legend(loc="lower right", bbox_to_anchor=(1.06, 0.0),
              fontsize=LEGEND_FONTSIZE - 6, handlelength=1.0)

    ax.text(0.02, 0.98, "A", transform=ax.transAxes, fontsize=20,
            fontweight="bold", va="top", ha="left")

    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--outfile", default=None,
                    help="where to write the figure (default: a dated file in FIGS_DIR)")
    ap.add_argument("--show", action="store_true", help="show the figure")
    cli = ap.parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    fig = make_figure()

    if not cli.no_save:
        name = (f"sai-ramp-shapes-START{SAI_START}-DEGpDEC{DEG_P_DEC:g}"
                f"-NYRSRAMP{N_YRS_RAMP}")
        out = cli.outfile or make_figure_filename(name, outdir=FIGS_DIR / "cal")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"figure -> {out}")
    if cli.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
