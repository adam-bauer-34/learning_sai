"""Tangent linear model and cost-function gradient checks (Figure S4).

Plots log10(R_alpha - 1) (panel A, tangent linear model) and log10(Phi_alpha - 1)
(panel B, cost-function gradient from the adjoint) against the perturbation size
alpha, from the tlm_check.csv and cost_grad_check.csv files that
`var-assim --check_components` writes to

    <data dir>/checks/<model>/<git hash>[-dirty]_<timestamp>/

The most recent stamp with both files is plotted unless --stamp is given. Same
figure as analysis/notebooks/tlm-adj-grad.ipynb.

To run (from reproduction/):
    python figure_mains/tlm_gradient_check_plot.py --model pco2geowc_reg

Adam Michael Bauer
UChicago
"""

import argparse
import sys

import matplotlib.pyplot as plt
import pandas as pd

from var_assim.config import DATA_DIR_ABS, FIGS_DIR
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

CHECK_FILES = ("tlm_check.csv", "cost_grad_check.csv")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="pco2geowc_reg",
                    help="model whose checks to plot (a folder in <data dir>/checks)")
    ap.add_argument("--stamp", default=None,
                    help="check run to plot (a folder in <data dir>/checks/<model>); "
                         "default: the most recent")
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--outfile", default=None,
                    help="where to write the figure (default: a dated file in FIGS_DIR)")
    ap.add_argument("--show", action="store_true", help="show the figure interactively")
    return ap.parse_args()


def find_check_dir(model, stamp):
    root = DATA_DIR_ABS / "checks" / model
    if stamp is not None:
        d = root / stamp
        if not all((d / f).exists() for f in CHECK_FILES):
            sys.exit(f"{d} does not have {' and '.join(CHECK_FILES)}")
        return d

    runs = [d for d in root.glob("*") if all((d / f).exists() for f in CHECK_FILES)]
    if not runs:
        sys.exit(f"no check output with {' and '.join(CHECK_FILES)} under {root}")
    # stamps end in _<YYYYmmddTHHMMSS>, so the suffix orders them in time
    return max(runs, key=lambda d: d.name.rsplit("_", 1)[-1])


def make_figure(tlm_df, grad_df):
    fig, ax = plt.subplot_mosaic([["A", "B"]], figsize=(12, 5))

    ax["A"].semilogx(tlm_df["perturbation_size"], tlm_df["log(|norms - 1|)"])
    ax["B"].semilogx(grad_df["perturbation_size"], grad_df["log(phi - 1)"])

    ax["A"].set_ylabel(r"$\log_{10}(R_{\alpha} - 1)$")
    ax["A"].set_xlabel(r"Perturbation size, $\alpha$")

    ax["B"].set_ylabel(r"$\log_{10}(\Phi_{\alpha}$ - 1)")
    ax["B"].set_xlabel(r"Perturbation size, $\alpha$")

    for label in ax.keys():
        ax[label].text(0.87, 0.98, label, transform=ax[label].transAxes, fontsize=20,
                       fontweight="bold", va="top", ha="left")

    fig.tight_layout()
    return fig


def main():
    cli = parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    d = find_check_dir(cli.model, cli.stamp)
    print(f"check run: {d}")
    tlm_df = pd.read_csv(d / "tlm_check.csv")
    grad_df = pd.read_csv(d / "cost_grad_check.csv")
    fig = make_figure(tlm_df, grad_df)

    if not cli.no_save:
        out = cli.outfile or make_figure_filename("tlm-grad-check", outdir=FIGS_DIR / "checks")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"figure -> {out}")
    if cli.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
