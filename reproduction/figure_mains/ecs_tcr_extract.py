"""Extract screened per-member ECS and TCR for the SAI-start ECS/TCR figure.

Step 1 of 2 (step 2: ecs_tcr_sai_start_plot.py). For each (CO2 scenario, SAI ramp,
deg_p_dec) configuration of the 2- or 3-region weak-constraint model, this reads
only the small variables of each output file, screens the ensemble exactly as
theta_learning_extract.py does (final/initial cost ratio <= --cost_ratio), and
caches

  - ECS = F1_CO2 ln(2) / L
  - TCR = F1_CO2 ln(2) / (L + EPS G)

for every kept member at every window, plus the truth and the prior, to one .npz
per configuration in <data dir>/processed/ecs_tcr/. Screened members are NaN.

Output files are read from, and caches written to, the var_assim data directory
(VAR_ASSIM_DATA_DIR, set by the reproduction scripts). The caches in the Zenodo
archive were made with this script.

To run (from reproduction/; I/O only, a few seconds per configuration), once for
SAI starting at TMIN and once for the delayed start:
    python figure_mains/ecs_tcr_extract.py --nreg 2 --scenarios M-ext \
        --sai_ramps fast linear slow
    python figure_mains/ecs_tcr_extract.py --nreg 2 --scenarios M-ext \
        --sai_ramps fast linear slow --sai_start_time 2040

Adam Michael Bauer
UChicago
"""

import argparse
import sys
import warnings

import netCDF4 as nc
import numpy as np

from theta_learning_extract import MODELS, add_config_args, configs, output_path, sai_tag
from var_assim.config import DATA_DIR_ABS, SMIP7_SCENARIOS

CACHE_DIR = DATA_DIR_ABS / "processed" / "ecs_tcr"
QUANTITIES = ["ECS", "TCR"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--overwrite", action="store_true",
                    help="redo configurations that are already cached")
    return ap.parse_args()


def cache_path(cli, scenario, ramp, dpd):
    """Named like the theta_learning_extract.py caches, without the angle cap."""

    model = MODELS[cli.nreg]
    conc_tag = f"_CO2{cli.conc_stat}" if scenario in SMIP7_SCENARIOS else ""
    return CACHE_DIR / (
        f"{model}_{scenario}_{cli.windowing}_{cli.noise_model}+reg_TMIN{cli.tmin}"
        f"_ECS{cli.ecs}_ramprate{ramp}_DEGpDEC{dpd}_NYRSRAMP{cli.n_yrs_ramp}"
        f"_Nens{cli.n_ens}{sai_tag(cli)}{conc_tag}_ratio{cli.cost_ratio}.npz"
    )


def ecs_tcr(ctrl, vari):
    """ECS and TCR of every row of a (members, vari) controls array [K]."""

    ix = {name: vari.index(name) for name in vari}
    f2x = ctrl[:, ix["F1_CO2"]] * np.log(2)
    lam, eps, gam = (ctrl[:, ix[name]] for name in ("L", "EPS", "G"))
    return {"ECS": f2x / lam, "TCR": f2x / (lam + eps * gam)}


def read_config(cli, scenario, ramp, dpd):
    """Screened ECS and TCR for every (theta, window), the prior's, and the truth."""

    paths = {th: output_path(cli, scenario, ramp, dpd, th) for th in cli.thetas}
    missing = [th for th in cli.thetas if not paths[th].exists()]
    if missing:
        warnings.warn(f"{scenario} / {ramp} / {dpd}: missing theta = "
                      + ", ".join(map(str, missing)) + ":\n  "
                      + "\n  ".join(str(paths[th]) for th in missing))
    if len(missing) == len(cli.thetas):
        return None

    nth = len(cli.thetas)
    windows = vals = truth = prior = None
    n_kept = None
    for i, th in enumerate(cli.thetas):
        if th in missing:
            continue
        ds = nc.Dataset(paths[th])
        try:
            wins = sorted(ds.groups, key=int)
            if windows is None:
                windows = wins
                vals = {q: np.full((nth, len(windows), cli.n_ens), np.nan) for q in QUANTITIES}
                truth = {q: np.full(nth, np.nan) for q in QUANTITIES}
                n_kept = np.zeros((nth, len(windows)), dtype=int)
            elif wins != windows:
                raise ValueError(f"THETA{th} has windows {wins}, expected {windows}")

            for j, w in enumerate(windows):
                g = ds.groups[w]
                vari = [str(v) for v in g.variables["vari"][:]]

                if j == 0:
                    ct = np.asarray(g.variables["controls_truth"][:], dtype=float)
                    for q, v in ecs_tcr(ct[None, :], vari).items():
                        truth[q][i] = v[0]
                    if prior is None:
                        prior = ecs_tcr(np.asarray(g.variables["controls_hist"][:, :, 0],
                                                   dtype=float), vari)

                c0 = np.asarray(g.variables["cost_hist"][:, 0], dtype=float)
                c1 = np.asarray(g.variables["cost_hist"][:, -1], dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(c0 == 0, np.inf, c1 / c0)
                keep = np.isfinite(ratio) & (ratio <= cli.cost_ratio)

                post = np.asarray(g.variables["controls"][:], dtype=float)
                for q, v in ecs_tcr(post[keep], vari).items():
                    vals[q][i, j, keep] = v
                n_kept[i, j] = int(keep.sum())
        finally:
            ds.close()

    return {"vals": vals, "truth": truth, "prior": prior, "n_kept": n_kept,
            "years": np.array([int(w) for w in windows])}


def to_arrays(res, cli, scenario, ramp, dpd):
    """Flatten read_config's nested dicts into named arrays for np.savez."""

    out = {"n_kept": res["n_kept"], "years": res["years"], "thetas": np.array(cli.thetas),
           "cost_ratio": cli.cost_ratio, "nreg": cli.nreg, "scenario": scenario,
           "sai_ramp": ramp, "deg_p_dec": dpd, "n_yrs_ramp": cli.n_yrs_ramp,
           "sai_start_time": cli.tmin if cli.sai_start_time is None else cli.sai_start_time}
    for q in QUANTITIES:
        out[f"vals_{q}"] = res["vals"][q]
        out[f"truth_{q}"] = res["truth"][q]
        out[f"prior_{q}"] = res["prior"][q]
    return out


def from_arrays(c):
    """Inverse of to_arrays: the dict layout read_config returns."""

    return {"vals": {q: c[f"vals_{q}"] for q in QUANTITIES},
            "truth": {q: c[f"truth_{q}"] for q in QUANTITIES},
            "prior": {q: c[f"prior_{q}"] for q in QUANTITIES},
            "n_kept": c["n_kept"], "years": c["years"]}


def main():
    cli = parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for scenario, ramp, dpd in configs(cli):
        out = cache_path(cli, scenario, ramp, dpd)
        print(f"{MODELS[cli.nreg]} | {scenario} | ramp {ramp} | DEGpDEC {dpd}"
              f"{' | SAI from ' + str(cli.sai_start_time) if cli.sai_start_time else ''}")
        if out.exists() and not cli.overwrite:
            print(f"  cached, skipping (--overwrite to redo): {out}")
            continue

        res = read_config(cli, scenario, ramp, dpd)
        if res is None:
            print("  no output files, nothing cached")
            continue
        print(f"  cost-ratio screen kept min {res['n_kept'].min()} of {cli.n_ens}")
        np.savez(out, **to_arrays(res, cli, scenario, ramp, dpd))
        print(f"  cache -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
