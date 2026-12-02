"""Extract screened per-member angles for the theta-learning figure.

Step 1 of 2 (step 2: theta_learning_plot.py). For each (CO2 scenario, SAI ramp,
deg_p_dec) configuration of the 2- or 3-region weak-constraint model, this reads
only the small variables of each output file (the files are 15-20 GB), screens
the ensemble, computes the angle of every kept member at every window, and caches
the result to one .npz per configuration in data/processed/theta_learning/.

Member screen: final/initial cost ratio <= --cost_ratio (0.5), as in
filter_by_cost_ratio_memeff, then angles above --angle_max (90) are masked, as in
filter_by_max_conceivable. Screened members are NaN in the cache.

True angles are computed from each file's controls_truth, so the cache describes
what was actually run. The prior is the iteration-0 controls of the first window.

Output files are read from, and caches written to, the var_assim data directory
(VAR_ASSIM_DATA_DIR, set by the reproduction scripts). The caches in the Zenodo
archive were made with this script.

To run (from reproduction/; I/O only, a few seconds per configuration):
    python figure_mains/theta_learning_extract.py --nreg 3 \
        --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1 0.2

Adam Michael Bauer
UChicago
"""

import argparse
import sys
import warnings

import netCDF4 as nc
import numpy as np

from var_assim.config import DATA_DIR_ABS, SMIP7_SCENARIOS
from var_assim.plotting.pproc import get_angle_r2, get_angle_r3

MODELS = {2: "pco2geowc_reg_noic", 3: "pco2geowc3_reg_noic"}
CACHE_DIR = DATA_DIR_ABS / "processed" / "theta_learning"


def add_config_args(ap):
    """Arguments that pick the configurations; shared with theta_learning_plot.py."""

    ap.add_argument("--nreg", type=int, required=True, choices=sorted(MODELS),
                    help="number of regions: 2 -> pco2geowc_reg_noic, 3 -> pco2geowc3_reg_noic")
    ap.add_argument("--scenarios", nargs="+", required=True,
                    choices=["ssp245", "ssp585", *SMIP7_SCENARIOS],
                    help="CO2 concentration scenarios")
    ap.add_argument("--sai_ramps", nargs="+", default=["linear"],
                    choices=["fast", "linear", "slow"], help="SAI ramp rates")
    ap.add_argument("--deg_p_dec", nargs="+", type=float, default=[0.1],
                    help="SAI cooling rates [°C / decade]")
    ap.add_argument("--noise_model", default="AR1", choices=["AR1", "AR0"])
    ap.add_argument("--windowing", default="gradual")
    ap.add_argument("--tmin", type=int, default=2025)
    ap.add_argument("--ecs", type=float, default=3.0)
    ap.add_argument("--n_yrs_ramp", type=int, default=50)
    ap.add_argument("--sai_start_time", type=int, default=None,
                    help="year SAI begins (default: --tmin)")
    ap.add_argument("--n_ens", type=int, default=1000)
    ap.add_argument("--conc_stat", default="median", choices=["mean", "median"],
                    help="CO2 statistic of the ScenarioMIP7 runs (ignored for ssp)")
    ap.add_argument("--thetas", type=int, nargs="+", default=[5, 10, 15, 20, 25, 30])
    ap.add_argument("--cost_ratio", type=float, default=0.5,
                    help="keep members with final/initial cost ratio <= this")
    ap.add_argument("--angle_max", type=float, default=90.0,
                    help="angles above this are masked")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--overwrite", action="store_true",
                    help="redo configurations that are already cached")
    return ap.parse_args()


def configs(cli):
    """Every (scenario, ramp, deg_p_dec) combination, in command-line order."""

    return [(s, r, d) for s in cli.scenarios for r in cli.sai_ramps for d in cli.deg_p_dec]


def sai_tag(cli):
    """SAI starting after TMIN is the only tagged case, as in postprocessing."""

    start = cli.sai_start_time
    return f"_SAISTART{start}" if start is not None and start != cli.tmin else ""


def output_path(cli, scenario, ramp, dpd, theta):
    """Mirrors postprocessing.make_master_datatree for the regional-noise runs."""

    model = MODELS[cli.nreg]
    conc_tag = f"_CO2{cli.conc_stat}" if scenario in SMIP7_SCENARIOS else ""
    return DATA_DIR_ABS / "output" / model / (
        f"var-assim-output_{scenario}_{model}_{cli.windowing}_{cli.noise_model}+reg"
        f"_TMIN{cli.tmin}_THETA{theta}_ECS{cli.ecs}"
        f"_ramprate{ramp}_DEGpDEC{dpd}_NYRSRAMP{cli.n_yrs_ramp}"
        f"_Nens{cli.n_ens}{sai_tag(cli)}{conc_tag}.nc"
    )


def cache_path(cli, scenario, ramp, dpd):
    model = MODELS[cli.nreg]
    conc_tag = f"_CO2{cli.conc_stat}" if scenario in SMIP7_SCENARIOS else ""
    return CACHE_DIR / (
        f"{model}_{scenario}_{cli.windowing}_{cli.noise_model}+reg_TMIN{cli.tmin}"
        f"_ECS{cli.ecs}_ramprate{ramp}_DEGpDEC{dpd}_NYRSRAMP{cli.n_yrs_ramp}"
        f"_Nens{cli.n_ens}{sai_tag(cli)}{conc_tag}_ratio{cli.cost_ratio}_amax{cli.angle_max}.npz"
    )


def angles_from_controls(ctrl, vari, nreg):
    """Angle of every row of a (members, vari) controls array, using all regions."""

    ix = {name: vari.index(name) for name in vari}
    regs = range(1, nreg + 1)
    a = ctrl[:, [ix[f"ALPHA_R{r}"] for r in regs]]
    b = ctrl[:, [ix[f"BETA_R{r}"] for r in regs]]
    l, e, g = (ctrl[:, ix[name]] for name in ("L", "EPS", "G"))

    angle_fn = get_angle_r3 if nreg == 3 else get_angle_r2
    # both return a length-1 array, so reduce to a scalar
    return np.array([np.ravel(angle_fn(*a[i], *b[i], l[i], e[i], g[i]))[0]
                     for i in range(ctrl.shape[0])])


def extract(cli, scenario, ramp, dpd):
    """Screened angles for every (theta, window) of one configuration."""

    paths = {th: output_path(cli, scenario, ramp, dpd, th) for th in cli.thetas}
    missing = [th for th in cli.thetas if not paths[th].exists()]
    if missing:
        warnings.warn(
            f"{scenario} / {ramp} / {dpd}: missing theta = {', '.join(map(str, missing))}:\n  "
            + "\n  ".join(str(paths[th]) for th in missing)
        )
    if len(missing) == len(cli.thetas):
        return None

    nth = len(cli.thetas)
    windows = None
    angles = truth = n_kept = n_over = prior_ref = None

    for i, th in enumerate(cli.thetas):
        if th in missing:
            continue
        ds = nc.Dataset(paths[th])
        try:
            wins = sorted(ds.groups, key=int)
            if windows is None:
                windows = wins
                angles = np.full((nth, len(windows), cli.n_ens), np.nan)
                truth = np.full(nth, np.nan)
                n_kept = np.zeros((nth, len(windows)), dtype=int)
                n_over = np.zeros((nth, len(windows)), dtype=int)
            elif wins != windows:
                raise ValueError(f"THETA{th} has windows {wins}, expected {windows}")

            for j, w in enumerate(windows):
                g = ds.groups[w]
                vari = [str(v) for v in g.variables["vari"][:]]

                if j == 0:
                    ct = np.asarray(g.variables["controls_truth"][:], dtype=float)
                    truth[i] = angles_from_controls(ct[None, :], vari, cli.nreg)[0]

                    # the prior is the same draw in every file; check that it is
                    prior = np.asarray(g.variables["controls_hist"][:, :, 0], dtype=float)
                    if prior_ref is None:
                        prior_ref, prior_vari = prior, vari
                    elif not np.allclose(prior, prior_ref, rtol=1e-6, atol=0):
                        warnings.warn(f"{paths[th].name}: prior draws differ from the first file")

                c0 = np.asarray(g.variables["cost_hist"][:, 0], dtype=float)
                c1 = np.asarray(g.variables["cost_hist"][:, -1], dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(c0 == 0, np.inf, c1 / c0)
                keep = np.isfinite(ratio) & (ratio <= cli.cost_ratio)

                post = np.asarray(g.variables["controls"][:], dtype=float)
                ang = np.full(post.shape[0], np.nan)
                ang[keep] = angles_from_controls(post[keep], vari, cli.nreg)
                over = keep & (ang > cli.angle_max)
                ang[over] = np.nan

                angles[i, j] = ang
                n_kept[i, j] = int(keep.sum())
                n_over[i, j] = int(over.sum())
        finally:
            ds.close()

    ang_prior = angles_from_controls(prior_ref, prior_vari, cli.nreg)
    ang_prior = np.where(ang_prior > cli.angle_max, np.nan, ang_prior)

    return {
        "angles": angles,
        "truth": truth,
        "prior": ang_prior,
        "thetas": np.array(cli.thetas),
        "years": np.array([int(w) for w in windows]),
        "n_kept": n_kept,
        "n_over_angle_max": n_over,
        "cost_ratio": cli.cost_ratio,
        "angle_max": cli.angle_max,
        "nreg": cli.nreg,
        "scenario": scenario,
        "sai_ramp": ramp,
        "deg_p_dec": dpd,
        "n_yrs_ramp": cli.n_yrs_ramp,
        "sai_start_time": cli.tmin if cli.sai_start_time is None else cli.sai_start_time,
        "source_paths": np.array([str(paths[th]) for th in cli.thetas]),
    }


def report(res):
    print(f"  true angles: " + ", ".join(
        f"{th}: {tr:.3f}" for th, tr in zip(res["thetas"], res["truth"])))
    print("  kept members (cost-ratio screen) / masked > angle_max:")
    print("    theta  " + "  ".join(f"{y:>9d}" for y in res["years"]))
    for th, nk, no in zip(res["thetas"], res["n_kept"], res["n_over_angle_max"]):
        print(f"    {th:5d}  " + "  ".join(f"{k:>5d}/{o:<3d}" for k, o in zip(nk, no)))


def main():
    cli = parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for scenario, ramp, dpd in configs(cli):
        out = cache_path(cli, scenario, ramp, dpd)
        print(f"{MODELS[cli.nreg]} | {scenario} | ramp {ramp} | DEGpDEC {dpd}")
        if out.exists() and not cli.overwrite:
            print(f"  cached, skipping (--overwrite to redo): {out}")
            continue

        res = extract(cli, scenario, ramp, dpd)
        if res is None:
            print("  no output files, nothing cached")
            continue
        report(res)
        np.savez(out, **res)
        print(f"  cache -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
