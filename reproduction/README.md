# Reproduction code package for "Inferring Stratospheric Aerosol Injection Climate Response Inequality"

By: Adam Michael Bauer -- ambauer [at] uchicago [dot] edu

Citation of journal article: Bauer, A. M., B. B. Cael, D. W. Keith. (2026). Inferring Stratospheric Aerosol Injection Climate Response Inequality. Forthcoming in *Environmental Research Letters*. (Link to the journal page will be added once the paper is in print.)

Data: Zenodo, [doi:10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX) (`zenodo_data.tar.gz`, 11 MB).

## General package overview

This set of codes reproduces every figure and table produced by code in *Inferring Stratospheric Aerosol Injection Climate Response Inequality* and its *Supplementary Information*. (Figure 1 is a schematic and is not made by code.) The package lives in the `reproduction/` folder of the code repository. It uses the two models in the rest of the repository:

- the **conceptual model** (`conceptual/`), a regression model whose standard errors are computed directly in seconds (Figures 2 and S1–S3);
- the **Bayesian learning model** (`src/var_assim/`, installed as the `var_assim` Python package), an ensemble of variational data assimilations with a reduced complexity regional climate model (Figures 3, 4, S4–S6 and S9–S11).

The Bayesian model's simulations are expensive: one simulation takes about 40 minutes (2-region model) or about 4 hours (3-region model) on 16 cores, and the paper uses 126 of them. So every figure drawn from the Bayesian model has two modes:

1. **Default:** the figure is drawn from the processed model output archived on Zenodo. This takes seconds to a minute per figure on a laptop.
2. **`--simulate`:** the simulations behind the figure are rerun from scratch, one after another, and the figure is drawn from the new output. This takes days to weeks on a single machine, so the script warns you and asks before it starts. If you have access to an HPC, you can run the simulations there in parallel instead (see *Running the simulations on an HPC*).

Each script is numbered after the figure it creates. An `si` before the script name indicates that figure is in the *Supplementary Information*. So `03_angle_sai_scenarios.sh` makes Figure 3 of the *main text*, while `si03_conceptual_oscillatory_sai.sh` makes Figure S3 of the *Supplementary Information*. Here is the full table:

| Figure desired | Code to run | Notes |
|----------|----------|----------|
| Figure 1: SAI angle parameter schematic | - | Schematic; not made by code. |
| Figure 2: Conceptual model results | `02_conceptual_model.sh` | - |
| Figure 3: SAI angle learning across SAI scenario designs | `03_angle_sai_scenarios.sh` | `--simulate`: 36 runs, 2-region model. |
| Figure 4: SAI angle learning across CO₂ scenarios | `04_angle_co2_scenarios.sh` | `--simulate`: 24 runs, 2-region model (6 shared with Figure 3). |
| Figure S1: Conceptual model results with global noise | `si01_conceptual_global_noise.sh` | - |
| Figure S2: Conceptual model where SAI begins in 2075 | `si02_conceptual_sai_start_2075.sh` | - |
| Figure S3: Conceptual model with oscillatory SAI forcing | `si03_conceptual_oscillatory_sai.sh` | - |
| Figure S4: Tangent linear model and cost function gradient verification | `si04_tlm_gradient_check.sh` | `--simulate` reruns the checks (a few minutes). See *Known issues*. |
| Figure S5: SAI angle learning across SAI scenario designs and SAI start dates | `si05_angle_sai_start_2040.sh` | `--simulate`: 36 runs, 2-region model (18 shared with Figure 3). |
| Figure S6: ECS and TCR posteriors across SAI ramps and start times | `si06_ecs_tcr_sai_start_2040.sh` | `--simulate`: the same 36 runs as Figure S5. |
| Table S1: Similarity between forcing time series | `sitab01_forcing_similarity.sh` | Written as `.csv` and as a LaTeX table. |
| Figure S7: SAI ramps | `si07_sai_ramps.sh` | - |
| Figure S8: ϑ and β priors | `si08_theta_beta_priors.sh` | Reruns the β prior calibration (about 10 seconds). See *Known issues*. |
| Figure S9: SAI angle learning across SAI scenario designs, three region model | `si09_angle_sai_scenarios_3reg.sh` | `--simulate`: 36 runs, 3-region model. |
| Figure S10: SAI angle learning across CO₂ scenarios, three region model | `si10_angle_co2_scenarios_3reg.sh` | `--simulate`: 24 runs, 3-region model (6 shared with Figure S9). |
| Figure S11: Comparing uncertainty reduction across SAI ramps and CO₂ scenarios | `si11_range_bars.sh` | `--simulate`: 36 runs, all shared with Figures 3 and 4. |

Tables S2–S8 list model parameters. Their values are in the repository's `config/` folder: Tables S2 and S3 in `config/noise.yaml`, Tables S4 and S5 in `config/priors.yaml`, and Tables S6–S8 in `config/truth.yaml`. Two unit conversions connect the files to the tables: the paper's CO₂ forcing is F₂ₓ = `F1_CO2` × ln 2, and the paper's β values are the `BETA` values in the files divided by the SAI forcing efficacy, 0.09 (`F_EFF_GEO_TR` in `config/truth.yaml`). *Calibrating the model* below explains where the values come from.

`run_all.sh` runs every script in order.

## How to run the code

### Step 1: Get the code

Clone the repository (or download the archived release of the code) and move into the package folder:
```
git clone https://github.com/adam-bauer-34/learning_sai.git
cd learning_sai/reproduction
```
**Note:** You can run the scripts from any folder, but all paths below are relative to `reproduction/`.

### Step 2: Set up the Python environment

Use the `environment.yml` file in this folder to create a Python environment with all of the dependencies. I recommend using `conda` or `mamba` to do this. Then install the model itself (the `var_assim` package and its `var-assim` command) into the environment:
```
conda env create -f environment.yml
conda activate var_assim_sai
pip install -e ..
```
`environment.yml` pins the versions that produced the paper's figures. `environment_full_linux.yml` lists every package (with exact builds) of that environment, if you are on Linux and want an exact match.

**Note:** You should be operating in this environment whenever you run the scripts. Without it, I make no guarantees any of this will run on your machine.

### Step 3: Download the data and tell the scripts where it is

Download `zenodo_data.tar.gz` from the Zenodo record above and unpack it in `reproduction/`:
```
tar -xzf zenodo_data.tar.gz
```
This creates `reproduction/zenodo_data/`, which is where the scripts look by default. If you unpack the archive somewhere else, open `config/paths.yaml` and set `zenodo_data_dir` to that folder:
```yaml
zenodo_data_dir: /path/to/zenodo_data
```
`config/paths.yaml` holds the other two paths the package uses: `figs_dir`, where figures and tables are written (default `reproduction/figs/`), and `simulation_data_dir`, where `--simulate` writes model output (default `reproduction/sim_data/`). Relative paths in the file are relative to `reproduction/`.

To check that the download is intact, run `md5sum -c MANIFEST.md5` inside `zenodo_data/`. The archive contains:

| Path in the archive | Contents | Used by |
|----------|----------|----------|
| `input/scenariomip7_conc_paths.csv` | ScenarioMIP7 CO₂ concentration pathways from FaIR (the median is used) | every figure that uses CO₂ concentrations, and every simulation |
| `processed/theta_learning/*.npz` | posterior SAI angle parameter of every ensemble member, for every true angle and assimilation window, one file per configuration | Figures 3, 4, S5, S9, S10, S11 |
| `processed/ecs_tcr/*.npz` | the same for ECS and TCR | Figure S6 |
| `checks/pco2geowc_reg/86974a5_20260731T123841/` | tangent linear model, adjoint and gradient checks | Figure S4 |

The `.npz` files are made from the raw model output (about 2 TB of netCDF, too large to archive) by `figure_mains/theta_learning_extract.py` and `figure_mains/ecs_tcr_extract.py`. `--simulate` runs the same scripts on the new output.

### Step 4: Make the figures

To run the codes, simply run the numbered script that makes the figure you want. You may first need to execute
```
chmod +x *.sh hpc/*.sh
```
to grant execution permissions (hence the `+x`) to the scripts.

As an example, if you want to recreate Figure 3, which shows how quickly the SAI angle parameter is learned under different SAI ramps, run:
```
./03_angle_sai_scenarios.sh
```
Notice the first bit of the script name, `03`, matches the figure number. All figures are written to `figs/` (or wherever `figs_dir` in `config/paths.yaml` points), named after the figure, e.g. `figs/fig03_angle_sai_scenarios.png`. To make everything at once, run `./run_all.sh`; in the default mode this takes a few minutes.

### Rerunning the simulations (`--simulate`)

To redo the simulations behind a figure rather than use the archived output, add `--simulate`:
```
./03_angle_sai_scenarios.sh --simulate
```
The script lists how many simulations it will run, how long they should take, and how much memory and disk they need, and asks before starting (pass `--yes` to skip the question, e.g. in a batch job). It then

1. runs each simulation that has no output yet in `simulation_data_dir`, **one after another** (each simulation still uses all but one of your CPU cores, through Dask);
2. extracts the posterior angles (or ECS and TCR) from the new output into `simulation_data_dir/processed/`;
3. draws the figure from them.

Output that already exists is never recomputed, so an interrupted run picks up where it stopped, and figures that share simulations (see the table above) reuse each other's output. Each simulation's log is written to `simulation_data_dir/logs/`.

What to expect:

| | per simulation (16 cores) | memory | output | all of the paper |
|----------|----------|----------|----------|----------|
| 2-region model | ~40 minutes | ~30 GB | ~15 GB | 72 simulations |
| 3-region model | ~4 hours | ~42 GB | ~19 GB | 54 simulations |

Rerunning every simulation in the paper takes about 280 hours (12 days) on a 16-core machine, proportionally longer with fewer cores, and needs about 2 TB of disk. Point `simulation_data_dir` at a disk with enough space before you start. If you have an HPC, see the next section.

`si04_tlm_gradient_check.sh --simulate` is different: it reruns the tangent linear, adjoint and gradient checks without any data assimilation, which takes a few minutes. It downloads the RCMIP input files (about 70 MB, from [doi:10.5281/zenodo.4589756](https://doi.org/10.5281/zenodo.4589756)) the first time, so it needs an internet connection.

#### Simulation settings

Every simulation in the paper is one call of the model's `var-assim` command, for example
```
var-assim --model pco2geowc_reg_noic --scenario M-ext --sai_ramp linear --deg_p_dec 0.1 --theta 15 \
    --n_ens 1000 --windowing gradual --tmin 2025 --noise_model AR1 --ecs 3.0 --n_yrs_ramp 50 \
    --conc_stat median --reg_noise --save_output
```
with

| Option | Meaning | Values in the paper |
|----------|----------|----------|
| `--model` | 2- or 3-region model | `pco2geowc_reg_noic` (main text), `pco2geowc3_reg_noic` (Figures S9, S10) |
| `--scenario` | ScenarioMIP7 CO₂ pathway | `H-ext`, `M-ext`, `L-ext`, `VLHO-ext` (High, Medium, Low, Very Low High Overshoot) |
| `--sai_ramp` | SAI ramp shape, ξ in Eqn. (2.6) | `fast` (ξ = 1/3), `linear` (ξ = 1), `slow` (ξ = 3) |
| `--deg_p_dec` | SAI cooling per decade over the 50-year ramp | `0.1` (0.5 °C total), `0.2` (1 °C total) |
| `--sai_start_time` | year SAI starts (default 2025) | `2040` (Figures S5, S6) |
| `--theta` | true SAI angle parameter [°] | 5, 10, 15, 20, 25, 30 |
| `--windowing gradual` | observations assimilated through | 2030, 2035, 2040, 2050, 2060, 2075, 2100 |

Run `var-assim --help` for all options. The model's calibration (priors, true parameters, noise) is read from `config/*.yaml` in the repository; the random seeds are set in `src/var_assim/config.py`.

## Running the simulations on an HPC

The paper's simulations were run on the University of Chicago's Midway3 cluster, which uses Slurm, with the scripts `experiments/submit_job.sh` and `experiments/runner.sbatch` in the repository. Each configuration is one Slurm array job with one task per true angle. To use them on your cluster:

1. **Reconfigure `experiments/runner.sbatch` for your cluster.** Change these lines:
   - `#SBATCH --account=pi-bbcael`: your allocation.
   - `#SBATCH --partition=caslake`: a partition on your cluster.
   - `#SBATCH --mail-user=...` and `#SBATCH --mail-type=...`: your email address, or delete both lines.
   - `cd /project/bbcael/ambauer/learning_sai`: the path to your copy of the repository.
   - `module load python/miniforge-25.3.0` and `source activate /project/bbcael/ambauer/envs/var_assim_sai`: however you activate the `var_assim_sai` environment on your cluster.

   `experiments/submit_job.sh` requests 16 CPUs and 80 GB of memory per task; change `CPUS_PER_TASK` and `MEM` there if your nodes differ.
2. **Set `simulation_data_dir`** in `config/paths.yaml` to a disk with about 2 TB free (e.g. scratch).
3. **Submit.** From `reproduction/`, check what will be submitted, then submit:
   ```
   ./hpc/submit_paper_sims.sh --dry-run
   ./hpc/submit_paper_sims.sh
   ```
   This submits the 21 configurations of the paper (126 simulations) as 21 array jobs. Use `--regions 2` or `--regions 3` to submit only the 2-region (main text, Figures S5, S6, S11) or 3-region (Figures S9, S10) simulations. Configurations whose output already exists are skipped. The wall-time limits (4 hours for 2-region and 5 hours for 3-region jobs) are set at the top of `hpc/submit_paper_sims.sh`; 3-region jobs took up to 4.4 hours on Midway3, so raise the limit on slower hardware. Slurm logs are written to `logs/` in the repository root.

   The jobs find `simulation_data_dir` through the environment variables `VAR_ASSIM_DATA_DIR` and `VAR_ASSIM_PERF_DIR`, which `submit_paper_sims.sh` sets and `sbatch` passes on to the jobs by default. If your cluster does not pass the submitting environment to jobs, add `export VAR_ASSIM_DATA_DIR=<simulation_data_dir>` and `export VAR_ASSIM_PERF_DIR=<simulation_data_dir>/perf_reports` to `runner.sbatch`.
4. **Make the figures.** When the jobs have finished, run the figure scripts with `--simulate`, e.g. `./03_angle_sai_scenarios.sh --simulate`. They find the finished output, run nothing, and draw the figures from it.

## Calibrating the model

The scripts in `calibration/` show how the priors and true parameters in `config/` were calibrated:

- `calibration/check_global_priors.py` derives the global priors (Table S4) from the published estimates they come from (F₂ₓ from Smith et al. (2020); λ from ECS = 3 °C and the Sherwood et al. (2020) range; γ so that TCR matches the IPCC AR6 estimate; ε from Cummins et al. (2020)), prints the conversions next to the values in `config/priors.yaml`, and plots the implied ECS and TCR distributions against the published ranges. Run `python calibration/check_global_priors.py`; figures go to `figs/calibration/`.
- `calibration/calibrate_beta_priors.py` calibrates the regional β priors (Table S5) so that the implied prior on ϑ matches the 5th, 50th and 95th percentiles reported by Harding et al. (2023), finds the true β values for each true ϑ (Tables S7 and S8), and reports how far both are from `config/priors.yaml` and `config/truth.yaml`. It never edits the config files. `si08_theta_beta_priors.sh` runs it and draws Figure S8.
- The internal variability parameters (Tables S2 and S3) are taken from the literature and set directly in `config/noise.yaml`.

## Directory layout

```
learning_sai/
├── src/var_assim/          the Bayesian learning model (installed by `pip install -e ..`)
├── config/                 the model's calibration: priors, true parameters, noise, assimilation windows
├── conceptual/             the conceptual model (gamma_model.py, gamma_gls.py, gamma_plot.py)
├── experiments/            Slurm scripts used for the paper's simulations
└── reproduction/           this package
    ├── README.md
    ├── environment.yml, environment_full_linux.yml
    ├── config/paths.yaml   where the data are and where figures go
    ├── 02_*.sh ... si11_*.sh, sitab01_*.sh, run_all.sh
    ├── figure_mains/       Python scripts that the numbered scripts call
    ├── calibration/        prior calibration scripts
    ├── hpc/                submit_paper_sims.sh: every simulation, as Slurm array jobs
    ├── lib/                shared shell and Python helpers
    └── tools/              make_zenodo_archive.py: rebuilds the Zenodo archive (maintainers)
```

To run an individual step yourself, call the Python scripts in `figure_mains/` directly; each one documents its options (`python figure_mains/theta_learning_plot.py --help`). They read data from, and write caches to, the folder in the environment variable `VAR_ASSIM_DATA_DIR`, which the numbered scripts set from `config/paths.yaml`. For example, to draw Figure 3 by hand:
```
export VAR_ASSIM_DATA_DIR=$PWD/zenodo_data
python figure_mains/theta_learning_plot.py --nreg 2 --scenarios M-ext \
    --sai_ramps fast linear slow --deg_p_dec 0.1 0.2 --outfile figs/fig03.png
```

## Known issues

- **Figure S4 with `--simulate`.** The published checks were run with an earlier version of the model code (commit `86974a5`), using the model variant `pco2geowc_reg`, the SSP2-4.5 scenario and ϑ† = 15°; `--simulate` reruns them with these settings and the current code. The rerun gives the same "V"-shaped curves, with slightly different values (e.g. a minimum of log₁₀(R_α − 1) of −9.3 rather than −9.0). The default mode plots the archived checks, which reproduces the published figure exactly.
- **Figure S8.** Rerunning the β calibration recovers the two-region values in `config/priors.yaml` and `config/truth.yaml` to within 10⁻⁸. For the three-region model, the optimizer stops slightly away from the values used in the paper (by about 1% of the prior standard deviation, e.g. β₃ = −0.121 rather than −0.119 in the units of Table S5), because the misfit is nearly flat there. The figure is drawn with the values in `config/priors.yaml`, which the simulations used; pass `--plot_calibrated` to `calibration/calibrate_beta_priors.py` to draw it with the rerun's values instead.
- **CO₂ pathways.** `input/scenariomip7_conc_paths.csv` was made with FaIR (Smith et al., 2024) from the ScenarioMIP7 emissions outside this repository, and is provided as an input.
- **Bit-for-bit reproducibility of `--simulate`.** The random seeds are fixed, but I have not checked that rerunning the simulations on different hardware reproduces the archived output exactly; floating-point differences in the optimizer may change individual ensemble members slightly.

## Rebuilding the Zenodo archive (maintainers)

With the raw model output in a data folder `<data>` (with `output/`, `input/` and `checks/` inside), the archive is rebuilt from `reproduction/` by extracting the caches and collecting the files:
```
export VAR_ASSIM_DATA_DIR=<data>
python figure_mains/theta_learning_extract.py --nreg 2 --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1 0.2
# ... and likewise for each configuration in the table above (the numbered scripts list them)
python figure_mains/ecs_tcr_extract.py --nreg 2 --scenarios M-ext --sai_ramps fast linear slow
python figure_mains/ecs_tcr_extract.py --nreg 2 --scenarios M-ext --sai_ramps fast linear slow --sai_start_time 2040
python tools/make_zenodo_archive.py --source <data> --dest zenodo_data --tar
```
`python tools/make_zenodo_archive.py --list` prints the files the archive must contain.

---

The simulations were run on Midway3 `caslake` nodes at the University of Chicago Research Computing Center (16 cores and 80 GB of memory per simulation). The figures were made on a Midway3 login node (Intel Xeon Gold 6346).

Last edited: 1 December, 2026.
