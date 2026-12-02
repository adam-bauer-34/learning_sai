"""Uncentered cosine similarity between the CO2 and SAI forcings (Table S1).

For each SAI ramp (fast t^1/3, linear, slow t^3) and SAI start year, the
similarity between the CO2 forcing and the SAI forcing over 2025 to each
assimilation window end year:

    s = <f_CO2, f_SAI> / (|f_CO2| |f_SAI|),

  - f_CO2(t) = F1_CO2 ln(C_t / 278.3), with C_t the median Medium (M-ext) CO2
    pathway and F1_CO2 its true value (config/truth.yaml)
  - f_SAI(t) = -F_EFF_GEO emis_geo(t), the SAI forcing the model runs use
    (EmissionsBaseline; 0.1 deg C per decade, ramped up over 50 years)

"Uncentered" means the means are not removed. Windows that end before SAI
begins have no SAI forcing and are left blank. The table is printed and written
as .csv and as a LaTeX tabular.

To run (from reproduction/):
    python figure_mains/forcing_similarity_table.py --outfile figs/tableS01.csv

Adam Michael Bauer
UChicago
"""

import argparse
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from var_assim.config import PRIOR_PATH, TRUTH_PATH
from var_assim.emis import EmissionsBaseline

CO2_PI = 278.3  # preindustrial CO2 in the model's forcing [ppm]
TMIN = 2025
TMAX = 2100
RAMPS = ["fast", "linear", "slow"]
RAMP_LABELS = {"fast": r"Fast ($t^{1/3}$)", "linear": r"Linear ($t$)", "slow": r"Slow ($t^3$)"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="M-ext", help="ScenarioMIP7 CO2 pathway")
    ap.add_argument("--sai_starts", type=int, nargs="+", default=[2025, 2040])
    ap.add_argument("--windows", type=int, nargs="+",
                    default=[2030, 2035, 2040, 2050, 2060, 2075, 2100],
                    help="window end years (the 'gradual' assimilation windows)")
    ap.add_argument("--deg_p_dec", type=float, default=0.1)
    ap.add_argument("--n_yrs_ramp", type=int, default=50)
    ap.add_argument("--outfile", default=None,
                    help="where to write the .csv (a .tex with the same stem is written too)")
    return ap.parse_args()


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def forcings(cli, ramp, sai_start, truth, prior):
    """Years and the CO2 and SAI forcing time series [W m^-2], TMIN to TMAX."""

    g_truth = truth["global"]
    g_prior = prior["global"]
    f1_co2 = g_truth["F1_CO2_TR"]
    # the SAI amplitude uses the central feedbacks, as in the model runs
    l_cen = g_prior["F1_CO2_CEN"] * np.log(2) / g_prior["ECS_CEN"]
    e = EmissionsBaseline(
        logging.getLogger(__name__),
        SimpleNamespace(scenario=cli.scenario, sai_ramp=ramp, deg_p_dec=cli.deg_p_dec,
                        conc_stat="median"),
        TMIN,
        TMAX,
        geo=True,
        Prior=SimpleNamespace(L_CEN=l_cen, G_CEN=g_prior["G_CEN"], EPS_CEN=g_prior["EPS_CEN"]),
        Truth=SimpleNamespace(F_EFF_GEO_TR=g_truth["F_EFF_GEO_TR"]),
        T_START=sai_start,
        T_END=sai_start + cli.n_yrs_ramp,
        print_level=0,
    )
    f_co2 = f1_co2 * np.log(e.conc["CO2"] / CO2_PI)
    return e.times_ext, f_co2, e.forcing["geo"]


def similarity(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if nb == 0:  # no SAI forcing yet
        return np.nan
    return float(a @ b / (na * nb))


def make_table(cli):
    truth, prior = load_yaml(TRUTH_PATH), load_yaml(PRIOR_PATH)
    rows = []
    for ramp in RAMPS:
        for start in cli.sai_starts:
            t, f_co2, f_sai = forcings(cli, ramp, start, truth, prior)
            row = {"sai_ramp": ramp, "sai_start": start}
            for w in cli.windows:
                k = t <= w
                row[str(w)] = similarity(f_co2[k], f_sai[k])
            rows.append(row)
    return pd.DataFrame(rows)


def to_latex(df, windows):
    lines = [
        r"\begin{tabular}{ll" + "r" * len(windows) + "}",
        r"\toprule",
        r" & & \multicolumn{" + str(len(windows)) + r"}{c}{Window end year} \\",
        r"\cmidrule(lr){3-" + str(len(windows) + 2) + "}",
        r"SAI ramp & SAI start & " + " & ".join(map(str, windows)) + r" \\",
        r"\midrule",
    ]
    for ramp, grp in df.groupby("sai_ramp", sort=False):
        for i, (_, r) in enumerate(grp.iterrows()):
            label = RAMP_LABELS[ramp] if i == 0 else ""
            vals = ["--" if np.isnan(r[str(w)]) else f"${r[str(w)]:.2f}$" for w in windows]
            lines.append(f"{label} & {r['sai_start']} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    cli = parse_args()
    df = make_table(cli)

    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 120):
        print(df.to_string(index=False, na_rep="-"))

    if cli.outfile:
        out = Path(cli.outfile)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, float_format="%.4f")
        tex = out.with_suffix(".tex")
        tex.write_text(to_latex(df, cli.windows))
        print(f"table -> {out}\ntable -> {tex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
