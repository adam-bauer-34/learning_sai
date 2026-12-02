"""Conceptual model: standard errors of Gamma_CO2 and Gamma_SAI (Figs. 2, S1, S2, S3).

The regression model of Section 3.1, for one region,

    T_t = Gamma_CO2 ln(c_t / 278.3) + Gamma_SAI Delta_T (min(t, 50) / 50)^z + noise_t,

with t = 1 in year0 + 1, c_t the median ScenarioMIP7 CO2 pathways, and the
standard errors of (Gamma_CO2, Gamma_SAI) computed exactly from the design matrix
as observations are added one year at a time. The model, design matrix and
plotting live in conceptual/ (gamma_model.py, gamma_gls.py, gamma_plot.py); this
script reproduces the configurations of conceptual/gamma_ramps.ipynb and
conceptual/gamma_gls.ipynb used for the paper:

  (default)           white regional noise (sigma = 0.3), SAI from 2025:   Figure 2
  --year0 2075        as above, SAI from 2075:                              Figure S2
  --modulated         as above, plus 0.05 cos(t - t0) on the SAI regressor: Figure S3
  --global_noise      Delta_T = 0.5, regional AR(0) noise alone (solid) and
                      with global AR(1) noise (dash-dot), by GLS:           Figure S1

Reads input/scenariomip7_conc_paths.csv from the var_assim data directory
(VAR_ASSIM_DATA_DIR, set by the reproduction scripts).

To run (from reproduction/):
    python figure_mains/conceptual_se_figure.py --outfile figs/fig02.png

Adam Michael Bauer
UChicago
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "conceptual"))

import gamma_gls as gg  # noqa: E402
import gamma_model as gm  # noqa: E402
import gamma_plot as gp  # noqa: E402

from var_assim.config import DATA_DIR_ABS  # noqa: E402

CSV = DATA_DIR_ABS / "input" / "scenariomip7_conc_paths.csv"
STAT = "median"  # CO2 pathway statistic
Z_VALUES = [1 / 3, 1, 3]  # SAI ramp exponents: fast, linear, slow
DELTA_T = [0.5, 1.0]  # total SAI cooling [deg C]; the first is drawn solid
SIGMA = 0.3  # white regional noise std [K]

# global AR(1) internal variability for --global_noise (conceptual/gamma_gls.ipynb)
NOISE = gg.NoiseParams(sigma=SIGMA, G=1.6 * 4.9 / 2.2896, sig_IV=0.09, rho=0.2,
                       L_eff=2.2896, f=4.9)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year0", type=int, default=2025,
                    help="SAI and observations start in year0 + 1 (2025: Fig. 2; 2075: Fig. S2)")
    ap.add_argument("--modulated", action="store_true",
                    help="add 0.05 cos(t - t0) to the SAI regressor (Fig. S3)")
    ap.add_argument("--global_noise", action="store_true",
                    help="compare regional noise alone with added global AR(1) noise (Fig. S1)")
    ap.add_argument("--table", default=None, help="also write the SE table to this .csv")
    ap.add_argument("--outfile", required=True, help="where to write the figure")
    cli = ap.parse_args()
    if cli.global_noise and (cli.modulated or cli.year0 != 2025):
        ap.error("--global_noise is only set up for SAI from 2025 without modulation")
    return cli


def white_noise_figure(cli):
    """Figs. 2, S2, S3: raw SEs, color = CO2 scenario, line style = total cooling."""

    design = dict(t_ref=50.0, t_cap=50)
    if cli.modulated:
        design["modulated"] = True

    scen = gm.load_scenarios(CSV, STAT, cli.year0 + 1, 2100 + (cli.year0 - 2025))
    df = gm.se_table(scen, Z_VALUES, DELTA_T, sigma=SIGMA, year0=cli.year0, **design)
    xlim = (cli.year0 + 5, cli.year0 + 75)
    fig, _ = gp.plot_se_grid(df, rows=gp.DEFAULT_ROWS[:2], styles={0.5: "-", 1.0: "-."},
                             sharey="row", figsize=(15, 7.5), xlim=xlim)
    return fig, df


def global_noise_figure():
    """Fig. S1: Delta_T = 0.5, white regional noise vs. added global AR(1) noise (GLS)."""

    scen = gm.load_scenarios(CSV, STAT, 2026, 2100)
    df = gg.se_table(scen, Z_VALUES, DELTA_T, NOISE, t_ref=50.0, t_cap=50.0)
    fig, ax = gp.plot_se_grid(df[df.delta_T == 0.5], style="variant",
                              rows=gp.DEFAULT_ROWS[:2], figsize=(15, 8))

    h, labels = ax[0, 2].get_legend_handles_labels()
    labels[-2:] = ["Regional AR(0) Only", "Global AR(1)\n+ Regional AR(0)"]
    ax[0, 2].legend(h, labels, loc="upper left", fontsize=12, ncol=2)
    return fig, df


def main():
    cli = parse_args()
    if not CSV.exists():
        sys.exit(f"CO2 pathways not found at {CSV}")

    fig, df = global_noise_figure() if cli.global_noise else white_noise_figure(cli)

    out = Path(cli.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=350)
    print(f"figure -> {out}")
    if cli.table:
        df.to_csv(cli.table, index=False)
        print(f"table -> {cli.table}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
