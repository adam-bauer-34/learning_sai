"""Assemble the Zenodo data archive from the original data directory (maintainers only).

Copies every file the figure scripts read in their default mode from the
original data directory into --dest, laid out as the scripts expect, writes an
md5 manifest and a short README, and (with --tar) packs it all into
<dest>.tar.gz for upload.

The ECS/TCR caches (processed/ecs_tcr) must exist first; make them with
figure_mains/ecs_tcr_extract.py (see the README, "Rebuilding the Zenodo archive").

To run (from reproduction/):
    python tools/make_zenodo_archive.py --source /path/to/learning_sai/data \
        --dest zenodo_data --tar

Adam Michael Bauer
UChicago
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

CONC = "CO2median"
COMMON = "gradual_AR1+reg_TMIN2025_ECS3.0"
MODELS = {2: "pco2geowc_reg_noic", 3: "pco2geowc3_reg_noic"}

# (regions, scenario, ramp, deg_p_dec, SAI start or None) behind each figure
THETA_CONFIGS = (
    # Figure 3 (2 regions) and Figure S9 (3 regions)
    [(n, "M-ext", r, d, None) for n in (2, 3) for r in ("fast", "linear", "slow") for d in (0.1, 0.2)]
    # Figure 4 (2 regions) and Figure S10 (3 regions); M-ext linear 0.1 is above
    + [(n, s, "linear", 0.1, None) for n in (2, 3) for s in ("H-ext", "L-ext", "VLHO-ext")]
    # Figure S5: SAI from 2040 (the 2025 starts are above)
    + [(2, "M-ext", r, 0.1, 2040) for r in ("fast", "linear", "slow")]
)
ECS_TCR_CONFIGS = [(2, "M-ext", r, 0.1, s) for r in ("fast", "linear", "slow") for s in (None, 2040)]

# Figure S4: the check run plotted in the paper
CHECK_DIR = "checks/pco2geowc_reg/86974a5_20260731T123841"
CHECK_FILES = ["tlm_check.csv", "cost_grad_check.csv", "adj_id_check.csv", "run_metadata.csv"]

INPUTS = ["input/scenariomip7_conc_paths.csv"]


def stem(nreg, scenario, ramp, dpd, sai_start):
    sai = f"_SAISTART{sai_start}" if sai_start else ""
    return (f"{MODELS[nreg]}_{scenario}_{COMMON}_ramprate{ramp}_DEGpDEC{dpd}"
            f"_NYRSRAMP50_Nens1000{sai}_{CONC}")


def archive_files():
    files = list(INPUTS)
    files += [f"processed/theta_learning/{stem(*c)}_ratio0.5_amax90.0.npz" for c in THETA_CONFIGS]
    files += [f"processed/ecs_tcr/{stem(*c)}_ratio0.5.npz" for c in ECS_TCR_CONFIGS]
    files += [f"{CHECK_DIR}/{f}" for f in CHECK_FILES]
    return files


README = """Data for "Inferring Stratospheric Aerosol Injection Climate Response Inequality"
Bauer, A. M., B. B. Cael, D. W. Keith. Environmental Research Letters (2026).

These are the files the figure scripts in the paper's reproduction package
(reproduction/ in the code repository) read by default. Unpack this archive and
set zenodo_data_dir in reproduction/config/paths.yaml to the unpacked folder.

input/scenariomip7_conc_paths.csv
    CO2 concentration pathways (ppm, 1750-2501) for the ScenarioMIP7 scenarios,
    from FaIR; the model runs and the conceptual model use the median.

processed/theta_learning/*.npz
    Per-member posterior SAI angle parameter for every true angle (5-30 deg) and
    assimilation window, after the cost-ratio screen, one file per configuration
    (model, CO2 scenario, SAI ramp, cooling rate, SAI start). Made from the raw
    model output by reproduction/figure_mains/theta_learning_extract.py.
    Figures 3, 4, S5, S9, S10, S11.

processed/ecs_tcr/*.npz
    The same for ECS and TCR. Made by reproduction/figure_mains/ecs_tcr_extract.py.
    Figure S6.

checks/pco2geowc_reg/86974a5_20260731T123841/
    Tangent linear model, adjoint and cost-function gradient checks written by
    `var-assim --check_components`. Figure S4.

The raw model output these caches were made from (~2 TB of netCDF) can be
regenerated with the reproduction scripts' --simulate option.

MANIFEST.md5 lists the md5 checksum of every file (check with `md5sum -c MANIFEST.md5`).
"""


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True,
                    help="original data directory (has input/, processed/, checks/)")
    ap.add_argument("--dest", type=Path, required=True, help="archive directory to create")
    ap.add_argument("--tar", action="store_true", help="also write <dest>.tar.gz")
    ap.add_argument("--list", action="store_true", help="only print the file list")
    cli = ap.parse_args()

    files = archive_files()
    if cli.list:
        print("\n".join(files))
        return 0

    missing = [f for f in files if not (cli.source / f).exists()]
    if missing:
        sys.exit("missing from --source:\n  " + "\n  ".join(missing))

    cli.dest.mkdir(parents=True, exist_ok=True)
    lines = []
    for f in files:
        out = cli.dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cli.source / f, out)
        lines.append(f"{md5(out)}  {f}")
    (cli.dest / "MANIFEST.md5").write_text("\n".join(lines) + "\n")
    (cli.dest / "README.txt").write_text(README)

    size = sum((cli.dest / f).stat().st_size for f in files) / 1e6
    print(f"{len(files)} files ({size:.1f} MB) -> {cli.dest}")

    if cli.tar:
        tar = cli.dest.parent / f"{cli.dest.name}.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            t.add(cli.dest, arcname=cli.dest.name)
        print(f"archive -> {tar} ({tar.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
