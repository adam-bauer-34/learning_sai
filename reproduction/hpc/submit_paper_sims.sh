#!/usr/bin/env bash
# Submit every simulation in the paper to Slurm: one array job per configuration,
# with one array task per true angle (5, 10, ..., 30 deg).
#
# This calls the repository's experiments/submit_job.sh, which submits
# experiments/runner.sbatch. Edit runner.sbatch for your cluster first (README,
# "Running the simulations on an HPC"). Output is written to simulation_data_dir
# in config/paths.yaml, where the figure scripts look for it with --simulate.
#
# Usage (from anywhere):
#   ./hpc/submit_paper_sims.sh [--regions 2|3|both] [--dry-run]
#
#   --regions   submit only the 2-region (main text, Figs. S5, S6, S11) or the
#               3-region (Figs. S9, S10) simulations; default both
#   --dry-run   print the submissions instead of submitting them
#
# Configurations whose six output files all exist are skipped.

FIGURE="Submit the paper's simulations to Slurm"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib/common.sh"

REGIONS="both"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --regions) REGIONS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h | --help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
case "${REGIONS}" in 2 | 3 | both) ;; *) die "--regions must be 2, 3 or both" ;; esac

check_environment
load_paths
use_sim_data   # exports VAR_ASSIM_DATA_DIR and VAR_ASSIM_PERF_DIR; sbatch passes them to the jobs

# Wall-time limits used for the paper; raise them on slower hardware
TIME_2REG="4:00:00"
TIME_3REG="5:00:00"

COMMON=(--n_ens 1000 --windowing gradual --tmin 2025 --noise_model AR1 --reg_noise)

N_SUBMITTED=0
N_SKIPPED=0

# submit NREG SCENARIO RAMP DEG_P_DEC [SAI_START]
submit() {
    local nreg=$1 scenario=$2 ramp=$3 dpd=$4 sai_start=${5:-}
    [[ "${REGIONS}" == both || "${REGIONS}" == "${nreg}" ]] || return 0

    local model time theta n_have=0 extra=()
    model="$(model_for "${nreg}")"
    for theta in "${THETAS[@]}"; do
        [[ -f "$(output_file "${model}" "${scenario}" "${ramp}" "${dpd}" "${theta}" "${sai_start}")" ]] \
            && n_have=$((n_have + 1))
    done
    if ((n_have == ${#THETAS[@]})); then
        echo "  [done] ${model} ${scenario} ${ramp} ${dpd}${sai_start:+ SAI from ${sai_start}}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    time="${TIME_2REG}"
    [[ "${nreg}" == 3 ]] && time="${TIME_3REG}"
    [[ -n "${sai_start}" ]] && extra=(--sai_start_time "${sai_start}")

    local cmd=(./experiments/submit_job.sh --model "${model}" --time "${time}" "${COMMON[@]}"
               --scenario "${scenario}" --sai_ramp "${ramp}" --deg_p_dec "${dpd}"
               ${extra[@]+"${extra[@]}"})
    if [[ "${DRY_RUN}" == 1 ]]; then
        echo "  ${cmd[*]}"
    else
        "${cmd[@]}"
    fi
    N_SUBMITTED=$((N_SUBMITTED + 1))
}

# submit_job.sh and runner.sbatch use paths relative to the repository root
cd "${REPO_ROOT}"
echo "Simulation output: ${SIM_DATA_DIR}/output"
[[ "${DRY_RUN}" == 1 ]] && echo "(dry run: nothing is submitted)"

# ---- 2-region model (pco2geowc_reg_noic) --------------------------------
# Figure 3 (and Figs. S5, S6, S11): Medium CO2, three ramps, 0.5 and 1 deg C cooling
for ramp in fast linear slow; do
    for dpd in 0.1 0.2; do
        submit 2 M-ext "${ramp}" "${dpd}"
    done
done
# Figure 4 (and Fig. S11): High, Low and Very Low High Overshoot CO2, linear ramp
for scenario in H-ext L-ext VLHO-ext; do
    submit 2 "${scenario}" linear 0.1
done
# Figures S5 and S6: SAI starting in 2040
for ramp in fast linear slow; do
    submit 2 M-ext "${ramp}" 0.1 2040
done

# ---- 3-region model (pco2geowc3_reg_noic) -------------------------------
# Figure S9: Medium CO2, three ramps, 0.5 and 1 deg C cooling
for ramp in fast linear slow; do
    for dpd in 0.1 0.2; do
        submit 3 M-ext "${ramp}" "${dpd}"
    done
done
# Figure S10: High, Low and Very Low High Overshoot CO2, linear ramp
for scenario in H-ext L-ext VLHO-ext; do
    submit 3 "${scenario}" linear 0.1
done

verb="Submitted"
[[ "${DRY_RUN}" == 1 ]] && verb="Would submit"
echo "${verb} ${N_SUBMITTED} array jobs ($((N_SUBMITTED * ${#THETAS[@]})) runs); skipped ${N_SKIPPED} finished configurations."
echo "When the jobs finish, run the figure scripts with --simulate to extract and plot."
