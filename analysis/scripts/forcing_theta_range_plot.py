"""Theta learning in forcing space: median CO2 forcing vs SAI forcing, colored by range.

One panel per true angle. Each (CO2 scenario, SAI ramp, deg_p_dec) configuration
puts two points in every panel, at the end of the --years windows (2050 as x's,
2100 as o's by default):

  - x: ensemble median of the posterior CO2 forcing, F1_CO2 ln(C_t / 278.3)
  - y: SAI forcing, -F_EFF_GEO_TR * emis_geo(t); prescribed, so the same for
    every member
  - color: the posterior 5-95 percentile range of theta relative to the prior's
  - size: the SAI ramp; every ramp reaches the same plateau, so after the ramp
    ends the points coincide and are drawn nested, largest underneath

Angles come from the theta_learning_extract.py caches, so members are screened
the same way (final/initial cost ratio <= --cost_ratio); the CO2 forcing uses the
same screen. Reads only F1_CO2 and the cost history of each output file (I/O only).

To run (from the repo root):
    python analysis/scripts/forcing_theta_range_plot.py --nreg 2 \
        --scenarios M-ext --sai_ramps linear --deg_p_dec 0.1

Adam Michael Bauer
UChicago
"""

import argparse
import logging
import string
import sys
import warnings

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from theta_learning_extract import MODELS, add_config_args, cache_path, configs, output_path
from theta_learning_plot import RAMP_NAMES, SCENARIO_NAMES, total_cooling
from var_assim.calibration.noise import ClimateModelNoise
from var_assim.calibration.priors import ClimateModelPriors
from var_assim.calibration.truth import ClimateModelTruth
from var_assim.config import FIGS_DIR, NOISE_PATH, PRIOR_PATH, TRUTH_PATH
from var_assim.emis import EmissionsBaseline
from var_assim.plotting.bias_perc_error_over_time import (
    LEGEND_FONTSIZE,
    TICK_LABEL_FONTSIZE,
    XAXIS_LABEL_FONTSIZE,
    YAXIS_LABEL_FONTSIZE,
)
from var_assim.plotting.presets import get_presets
from var_assim.plotting.utils import make_figure_filename

# preindustrial CO2 in get_forcing [ppm]
CO2_PI = 278.3
# one marker per year, in --years order
YEAR_MARKERS = ["X", "o", "s", "D"]
# marker area per SAI ramp; every ramp plateaus at the same forcing, so the late
# points coincide and are nested, largest drawn first
RAMP_SIZES = {"fast": 900, "linear": 450, "slow": 150}
RAMP_LABELS = {"fast": "Fast", "linear": "Linear", "slow": "Slow"}
CMAP = "viridis"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--years", type=int, nargs="+", default=[2050, 2100],
                    help="window end years to plot (one marker each)")
    ap.add_argument("--plo", type=int, default=5, help="lower percentile")
    ap.add_argument("--phi", type=int, default=95, help="upper percentile")
    ap.add_argument("--clim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="colorbar limits on the relative range; default the data's")
    ap.add_argument("--ncols", type=int, default=3, help="panels per row")
    ap.add_argument("--no-save", action="store_true", help="do not write the figure")
    ap.add_argument("--show", action="store_true", help="show the figure interactively")
    cli = ap.parse_args()
    if len(cli.years) > len(YEAR_MARKERS):
        ap.error(f"at most {len(YEAR_MARKERS)} --years")
    return cli


def run_args(cli, scenario, ramp, dpd, theta):
    """The namespace a run was launched with, enough to rebuild its calibration."""

    return argparse.Namespace(
        model=MODELS[cli.nreg], scenario=scenario, noise_model=cli.noise_model,
        tmin=cli.tmin, theta=theta, ecs=cli.ecs, deg_p_dec=dpd,
        n_yrs_ramp=cli.n_yrs_ramp, reg_noise=True, sai_ramp=ramp,
        conc_stat=cli.conc_stat, debug=False,
    )


def emissions(cli, args):
    """The emissions baseline of the longest window, as the runner builds it."""

    Noise = ClimateModelNoise.from_cli_and_yaml(args, NOISE_PATH)
    Prior = ClimateModelPriors.from_cli_and_yaml_and_noise(args, PRIOR_PATH, Noise)
    Truth = ClimateModelTruth.from_cli_and_yaml(args, TRUTH_PATH)
    start = cli.tmin if cli.sai_start_time is None else cli.sai_start_time
    return EmissionsBaseline(logging.getLogger(__name__), args, cli.tmin, max(cli.years),
                             geo=True, Prior=Prior, Truth=Truth, T_START=start,
                             T_END=start + cli.n_yrs_ramp, print_level=0)


def prange(x, plo, phi, axis=None):
    return np.nanpercentile(x, phi, axis=axis) - np.nanpercentile(x, plo, axis=axis)


def read_config(cli, scenario, ramp, dpd):
    """Forcings and relative theta range for every (theta, year) of one configuration."""

    cpath = cache_path(cli, scenario, ramp, dpd)
    if not cpath.exists():
        warnings.warn(f"{scenario} / {ramp} / {dpd}: no theta cache; make it with "
                      f"theta_learning_extract.py:\n  {cpath}")
        return None
    c = dict(np.load(cpath))
    missing_years = [y for y in cli.years if y not in c["years"]]
    if missing_years:
        raise ValueError(f"{cpath.name} has no window(s) {missing_years}; has {c['years']}")
    yx = [list(c["years"]).index(y) for y in cli.years]

    prior_range = prange(c["prior"], cli.plo, cli.phi)
    rel = prange(c["angles"][:, yx], cli.plo, cli.phi, axis=2) / prior_range

    nth, ny = len(cli.thetas), len(cli.years)
    f_co2 = np.full((nth, ny), np.nan)
    f_sai = np.full((nth, ny), np.nan)
    n_kept = np.zeros((nth, ny), dtype=int)
    for i, th in enumerate(cli.thetas):
        path = output_path(cli, scenario, ramp, dpd, th)
        if np.isnan(c["truth"][i]) or not path.exists():
            continue
        e = emissions(cli, run_args(cli, scenario, ramp, dpd, th))
        ds = nc.Dataset(path)
        try:
            for j, y in enumerate(cli.years):
                g = ds.groups[str(y)]
                vari = [str(v) for v in g.variables["vari"][:]]

                c0 = np.asarray(g.variables["cost_hist"][:, 0], dtype=float)
                c1 = np.asarray(g.variables["cost_hist"][:, -1], dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(c0 == 0, np.inf, c1 / c0)
                keep = np.isfinite(ratio) & (ratio <= cli.cost_ratio)

                f1 = np.asarray(g.variables["controls"][:, vari.index("F1_CO2")], dtype=float)
                tx = int(np.flatnonzero(e.times_ext == y)[0])
                f_co2[i, j] = np.median(f1[keep] * np.log(e.conc["CO2"][tx] / CO2_PI))
                f_sai[i, j] = e.forcing["geo"][tx]
                n_kept[i, j] = int(keep.sum())
        finally:
            ds.close()

    return {"ramp": ramp, "f_co2": f_co2, "f_sai": f_sai, "rel": rel, "n_kept": n_kept,
            "prior_range": prior_range, "prior": c["prior"],
            "label": (f"{SCENARIO_NAMES.get(scenario, scenario)} / {ramp}"
                      + (f" / {total_cooling(cli, dpd):g} °C" if len(cli.deg_p_dec) > 1 else ""))}


def make_figure(cli, data):
    # the prior is the same draw for every configuration of a model
    prior = data[0]["prior"]
    for d in data:
        if not np.allclose(d["prior"], prior, equal_nan=True):
            warnings.warn(f"{d['label']}: prior differs from the first configuration's")

    rel_all = np.concatenate([d["rel"].ravel() for d in data])
    clim = cli.clim if cli.clim is not None else (np.nanmin(rel_all), np.nanmax(rel_all))
    norm = Normalize(*clim)

    nth = len(cli.thetas)
    ncols = min(cli.ncols, nth)
    nrows = -(-nth // ncols)
    fig, ax = plt.subplots(nrows, ncols, figsize=(7 * ncols, 6 * nrows),
                           sharex=True, sharey=True, squeeze=False)

    # largest first, so smaller markers sit on top where points coincide
    by_size = sorted(data, key=lambda d: -RAMP_SIZES[d["ramp"]])
    for i, th in enumerate(cli.thetas):
        a = ax.flat[i]
        for k, d in enumerate(by_size):
            for j in range(len(cli.years)):
                a.scatter(d["f_co2"][i, j], d["f_sai"][i, j], c=[d["rel"][i, j]],
                          cmap=CMAP, norm=norm, marker=YEAR_MARKERS[j],
                          s=RAMP_SIZES[d["ramp"]], edgecolors="k", linewidths=1.0,
                          zorder=100 + k)
        a.set_title(r"$\vartheta^\dagger=${}$^\circ$".format(th), fontsize=YAXIS_LABEL_FONTSIZE)
        a.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
    for a in ax.flat[nth:]:
        a.set_visible(False)

    # pad the limits so the markers clear the frame
    for get, set_ in ((ax[0, 0].get_xlim, ax[0, 0].set_xlim),
                      (ax[0, 0].get_ylim, ax[0, 0].set_ylim)):
        lo, hi = get()
        pad = 0.1 * (hi - lo)
        set_((lo - pad, hi + pad))

    for a in ax[-1]:
        a.set_xlabel(r"Median CO$_2$ Forcing [W/m²]", fontsize=XAXIS_LABEL_FONTSIZE)
    for a in ax[:, 0]:
        a.set_ylabel("SAI Forcing [W/m²]", fontsize=YAXIS_LABEL_FONTSIZE)

    for a, label in zip(ax.flat[:nth], string.ascii_uppercase):
        a.text(0.03, 0.97, label, transform=a.transAxes, fontsize=20,
               fontweight="bold", va="top", ha="left")

    year_handles = [
        Line2D([], [], color="none", marker=YEAR_MARKERS[j], markersize=14,
               markerfacecolor="w", markeredgecolor="k", label=str(y))
        for j, y in enumerate(cli.years)
    ]
    ax[0, -1].legend(handles=year_handles, loc="upper right", frameon=True,
                     fontsize=LEGEND_FONTSIZE)

    # the ramp legend goes in the last panel, whose upper right is also empty
    shown_ramps = [r for r in RAMP_SIZES if r in {d["ramp"] for d in data}]
    if len(shown_ramps) > 1:
        ramp_handles = [
            Line2D([], [], color="none", marker="o", markersize=np.sqrt(RAMP_SIZES[r]),
                   markerfacecolor="lightgrey", markeredgecolor="k", label=RAMP_LABELS[r])
            for r in shown_ramps
        ]
        ax.flat[nth - 1].legend(handles=ramp_handles, title="SAI Ramp", loc="upper right",
                                frameon=True, fontsize=LEGEND_FONTSIZE,
                                title_fontsize=LEGEND_FONTSIZE, labelspacing=1.0)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label(rf"Relative {cli.plo}–{cli.phi} Range of $\vartheta$ [vs prior]",
                 fontsize=YAXIS_LABEL_FONTSIZE)
    cb.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)

    return fig


def report(cli, data):
    """The plotted values behind each configuration."""

    for d in data:
        print(f"{d['label']}: prior {cli.plo}-{cli.phi} range {d['prior_range']:.3f}°, "
              f"cost-ratio screen kept min {d['n_kept'].min()} of {cli.n_ens}")
        print("    theta  year   F_CO2 [W/m²]  F_SAI [W/m²]  rel range")
        for i, th in enumerate(cli.thetas):
            for j, y in enumerate(cli.years):
                print(f"    {th:5d}  {y}  {d['f_co2'][i, j]:12.4f}  {d['f_sai'][i, j]:12.4f}"
                      f"  {d['rel'][i, j]:9.3f}")


def main():
    cli = parse_args()

    presets, _ = get_presets()
    plt.rcParams.update(presets)

    data = [d for s, r, dpd in configs(cli) if (d := read_config(cli, s, r, dpd)) is not None]
    if not data:
        sys.exit("no configurations found for this selection")
    report(cli, data)
    fig = make_figure(cli, data)

    if not cli.no_save:
        dpds = "_".join(f"{d:g}" for d in cli.deg_p_dec)
        name = (f"forcing-theta-range-{cli.nreg}reg-{'_'.join(cli.scenarios)}"
                f"-ramp{'_'.join(cli.sai_ramps)}-DEGpDEC{dpds}"
                f"-{'_'.join(map(str, cli.years))}-{cli.plo}-{cli.phi}range")
        out = make_figure_filename(name, outdir=FIGS_DIR / "results")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"figure -> {out}")
    if cli.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
