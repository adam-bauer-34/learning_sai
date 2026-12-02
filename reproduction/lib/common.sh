# Shared setup for the numbered figure scripts. Source it, don't run it.
#
# A figure script sets FIGURE (a one-line description) and USES_MODEL_OUTPUT
# (1 if the figure is drawn from the Bayesian model's output, 0 otherwise),
# sources this file, and calls `setup "$@"`. After that:
#
#   - the working directory is reproduction/
#   - FIGS_DIR, ZENODO_DATA_DIR and SIM_DATA_DIR hold the paths in config/paths.yaml
#   - VAR_ASSIM_DATA_DIR points the var_assim package and the figure scripts at
#     the Zenodo data (default) or at SIM_DATA_DIR (--simulate)
#   - SIMULATE is 1 if --simulate was passed
#
# Written for bash 3.2 (the macOS default), so no associative arrays and empty
# arrays are expanded with the ${a[@]+"${a[@]}"} idiom.

set -euo pipefail

REPRO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${REPRO_DIR}/.." && pwd)"
cd "${REPRO_DIR}"

# Headless-safe plotting
export MPLBACKEND="${MPLBACKEND:-Agg}"

# True SAI angle parameters [deg]; each configuration is run once per value
THETAS=(5 10 15 20 25 30)

# Settings shared by every simulation in the paper (README, "Simulation settings")
SIM_COMMON=(--n_ens 1000 --windowing gradual --tmin 2025 --noise_model AR1
            --ecs 3.0 --n_yrs_ramp 50 --conc_stat median --reg_noise)

# Cost of one run on a 16-core node, from the Slurm logs of the paper's runs:
# wall time [h], peak memory [GB], and output size [GB]
HOURS_2REG=0.7;  RAM_2REG=34;  DISK_2REG=15
HOURS_3REG=4.2;  RAM_3REG=42;  DISK_3REG=19

SIMULATE=0
ASSUME_YES=0
PLAN=()

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    local name
    name="$(basename "$0")"
    echo "${FIGURE}"
    echo
    if [[ "${USES_MODEL_OUTPUT}" == 1 ]]; then
        echo "Usage: ./${name} [--simulate] [--yes]"
        echo
        echo "  (default)    draw the figure from the Zenodo data (config/paths.yaml: zenodo_data_dir)"
        echo "  --simulate   rerun the model simulations behind the figure, one after another,"
        echo "               then draw it from the new output (config/paths.yaml: simulation_data_dir)."
        echo "               Runs whose output already exists are skipped."
        echo "  --yes, -y    do not ask for confirmation before starting simulations"
    else
        echo "Usage: ./${name}"
        echo
        echo "  This figure does not use output from the Bayesian model, so there is no --simulate."
    fi
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --simulate) SIMULATE=1 ;;
            -y | --yes) ASSUME_YES=1 ;;
            -h | --help) usage; exit 0 ;;
            *) usage >&2; echo >&2; die "unknown argument: $1" ;;
        esac
        shift
    done

    if [[ "${SIMULATE}" == 1 && "${USES_MODEL_OUTPUT}" != 1 ]]; then
        echo "NOTE: this figure does not use output from the Bayesian model; ignoring --simulate."
        SIMULATE=0
    fi
}

check_environment() {
    command -v python > /dev/null 2>&1 \
        || die "python not found. Activate the environment first: conda activate var_assim_sai (README, step 2)."
    python -c "import var_assim" 2> /dev/null \
        || die "cannot import var_assim. Activate the environment (conda activate var_assim_sai) and install the package with 'pip install -e .' from the repository root (README, step 2)."
    if [[ "${SIMULATE}" == 1 ]]; then
        command -v var-assim > /dev/null 2>&1 \
            || die "the var-assim command was not found. Run 'pip install -e .' from the repository root (README, step 2)."
    fi
}

load_paths() {
    local exports
    exports="$(python "${REPRO_DIR}/lib/paths.py")" || die "could not read config/paths.yaml"
    eval "${exports}"
    mkdir -p "${FIGS_DIR}"
    export VAR_ASSIM_FIGS_DIR="${FIGS_DIR}"
}

use_zenodo_data() {
    [[ -d "${ZENODO_DATA_DIR}" ]] \
        || die "Zenodo data not found at ${ZENODO_DATA_DIR}.
       Download the archive (README, step 3) and unpack it there, or set
       zenodo_data_dir in config/paths.yaml to where you unpacked it."
    export VAR_ASSIM_DATA_DIR="${ZENODO_DATA_DIR}"
}

use_sim_data() {
    export VAR_ASSIM_DATA_DIR="${SIM_DATA_DIR}"
    export VAR_ASSIM_PERF_DIR="${SIM_DATA_DIR}/perf_reports"
    mkdir -p "${SIM_DATA_DIR}/input" "${SIM_DATA_DIR}/output" "${SIM_DATA_DIR}/processed" \
             "${SIM_DATA_DIR}/checks" "${SIM_DATA_DIR}/logs" "${VAR_ASSIM_PERF_DIR}"

    # The model reads its CO2 pathways from <data dir>/input; copy them from the
    # Zenodo archive. (RCMIP inputs, used only by the Figure S4 check, are
    # downloaded automatically by the model.)
    local f="scenariomip7_conc_paths.csv"
    if [[ ! -f "${SIM_DATA_DIR}/input/${f}" ]]; then
        [[ -f "${ZENODO_DATA_DIR}/input/${f}" ]] \
            || die "${f} is needed to simulate but was not found in ${ZENODO_DATA_DIR}/input.
       Download the Zenodo archive (README, step 3) or copy the file to ${SIM_DATA_DIR}/input."
        cp "${ZENODO_DATA_DIR}/input/${f}" "${SIM_DATA_DIR}/input/${f}"
    fi
}

# Input files (CO2 pathways) for figures that are not drawn from model output
use_zenodo_inputs() {
    local f="${ZENODO_DATA_DIR}/input/scenariomip7_conc_paths.csv"
    [[ -f "${f}" ]] \
        || die "${f} not found. Download the Zenodo archive (README, step 3) and unpack it at
       ${ZENODO_DATA_DIR}, or set zenodo_data_dir in config/paths.yaml."
    export VAR_ASSIM_DATA_DIR="${ZENODO_DATA_DIR}"
}

setup() {
    parse_args "$@"
    check_environment
    load_paths

    echo "=============================================================================="
    echo " ${FIGURE}"
    if [[ "${USES_MODEL_OUTPUT}" != 1 ]]; then
        use_zenodo_inputs
        echo " inputs  : ${VAR_ASSIM_DATA_DIR}/input"
    elif [[ "${SIMULATE}" == 1 ]]; then
        use_sim_data
        echo " mode    : --simulate (model output in ${SIM_DATA_DIR})"
    else
        use_zenodo_data
        echo " mode    : Zenodo data (${ZENODO_DATA_DIR})"
    fi
    echo " figures : ${FIGS_DIR}"
    echo "=============================================================================="
}

# --------------------------------------------------------------------------
# Simulations
# --------------------------------------------------------------------------

model_for() {
    case "$1" in
        2) echo "pco2geowc_reg_noic" ;;
        3) echo "pco2geowc3_reg_noic" ;;
        *) die "number of regions must be 2 or 3, got $1" ;;
    esac
}

# output_file MODEL SCENARIO RAMP DEG_P_DEC THETA [SAI_START]
# Mirrors the file name written by var_assim.postprocessing.make_master_datatree
output_file() {
    local model=$1 scenario=$2 ramp=$3 dpd=$4 theta=$5 sai_start=${6:-}
    local sai_tag=""
    [[ -n "${sai_start}" ]] && sai_tag="_SAISTART${sai_start}"
    echo "${SIM_DATA_DIR}/output/${model}/var-assim-output_${scenario}_${model}_gradual_AR1+reg_TMIN2025_THETA${theta}_ECS3.0_ramprate${ramp}_DEGpDEC${dpd}_NYRSRAMP50_Nens1000${sai_tag}_CO2median.nc"
}

# plan NREG SCENARIO RAMP DEG_P_DEC [SAI_START]
# Add one configuration (run for every true angle in THETAS) to the plan
plan() {
    PLAN+=("$*")
}

# Number of planned (configuration, theta) runs with no output yet, as "N2 N3"
count_pending() {
    local n2=0 n3=0 line nreg scenario ramp dpd sai_start theta model
    for line in ${PLAN[@]+"${PLAN[@]}"}; do
        read -r nreg scenario ramp dpd sai_start <<< "${line}"
        model="$(model_for "${nreg}")"
        for theta in "${THETAS[@]}"; do
            [[ -f "$(output_file "${model}" "${scenario}" "${ramp}" "${dpd}" "${theta}" "${sai_start}")" ]] && continue
            if [[ "${nreg}" == 2 ]]; then n2=$((n2 + 1)); else n3=$((n3 + 1)); fi
        done
    done
    echo "${n2} ${n3}"
}

simulation_warning() {
    local n2=$1 n3=$2 duration disk ram runs
    # e.g. "25 hours (~1.0 days)" or "0.7 hours"
    duration="$(awk -v a="${n2}" -v b="${n3}" -v ha="${HOURS_2REG}" -v hb="${HOURS_3REG}" \
        'BEGIN { h = a * ha + b * hb
                 if (h < 10) printf "%.1f hours", h; else printf "%.0f hours", h
                 if (h >= 24) printf " (~%.1f days)", h / 24 }')"
    disk=$((n2 * DISK_2REG + n3 * DISK_3REG))
    ram=${RAM_2REG}
    ((n3 > 0)) && ram=${RAM_3REG}
    runs="ensemble data assimilations"
    ((n2 + n3 == 1)) && runs="ensemble data assimilation"

    cat << EOF

------------------------------------------------------------------------------
 WARNING: --simulate will run $((n2 + n3)) ${runs} (${n2} with the
 2-region model, ${n3} with the 3-region model), ONE AFTER ANOTHER on this machine.

 On the 16-core HPC nodes used for the paper, one 2-region run took ~40 minutes
 and one 3-region run ~4 hours. Expect roughly ${duration} here with
 16 cores, and proportionally longer with fewer. Each run needs up to
 ~${ram} GB of RAM and writes 15-19 GB to ${SIM_DATA_DIR}/output
 (~${disk} GB in total).

 With access to an HPC, run the simulations there in parallel instead (README,
 "Running the simulations on an HPC"), then rerun this script with --simulate:
 runs whose output already exists are skipped.
------------------------------------------------------------------------------
EOF
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        echo " NOTE: inside Slurm job ${SLURM_JOB_ID}. The runs still go one after another"
        echo " within this allocation; see the README to run them as parallel jobs."
        echo
    fi
}

confirm() {
    [[ "${ASSUME_YES}" == 1 ]] && return 0
    # non-interactive shells (batch jobs, nohup) proceed without asking
    [[ -t 0 ]] || return 0
    local answer
    read -r -p "Start the simulations? [y/N] " answer
    case "${answer}" in
        [yY] | [yY][eE][sS]) ;;
        *) echo "Aborted; nothing was run."; exit 1 ;;
    esac
}

# run_one NREG SCENARIO RAMP DEG_P_DEC THETA [SAI_START]
run_one() {
    local nreg=$1 scenario=$2 ramp=$3 dpd=$4 theta=$5 sai_start=${6:-}
    local model out log extra=()
    model="$(model_for "${nreg}")"
    out="$(output_file "${model}" "${scenario}" "${ramp}" "${dpd}" "${theta}" "${sai_start}")"
    if [[ -f "${out}" ]]; then
        echo "  [done] $(basename "${out}")"
        return 0
    fi

    [[ -n "${sai_start}" ]] && extra=(--sai_start_time "${sai_start}")
    log="${SIM_DATA_DIR}/logs/$(basename "${out}" .nc).log"
    echo "  [run ] ${model} | ${scenario} | ${ramp} ramp | ${dpd} deg C/decade | theta ${theta}${sai_start:+ | SAI from ${sai_start}}"
    echo "         started $(date '+%Y-%m-%d %H:%M'); log: ${log}"

    # run from the repository root so the log records the code's git hash
    if ! (cd "${REPO_ROOT}" && var-assim --model "${model}" --scenario "${scenario}" \
        --sai_ramp "${ramp}" --deg_p_dec "${dpd}" --theta "${theta}" \
        "${SIM_COMMON[@]}" ${extra[@]+"${extra[@]}"} --save_output) > "${log}" 2>&1; then
        die "simulation failed; see ${log}"
    fi
    [[ -f "${out}" ]] || die "simulation finished but ${out} was not written; see ${log}"
}

# Run every planned configuration that has no output yet
run_plan() {
    local pending n2 n3 line nreg scenario ramp dpd sai_start theta
    pending="$(count_pending)"
    read -r n2 n3 <<< "${pending}"

    if ((n2 + n3 == 0)); then
        echo "All model output for this figure is already in ${SIM_DATA_DIR}/output; no simulations to run."
        return 0
    fi

    simulation_warning "${n2}" "${n3}"
    confirm

    for line in "${PLAN[@]}"; do
        read -r nreg scenario ramp dpd sai_start <<< "${line}"
        for theta in "${THETAS[@]}"; do
            run_one "${nreg}" "${scenario}" "${ramp}" "${dpd}" "${theta}" "${sai_start}"
        done
    done
    echo "All simulations for this figure are complete."
}
