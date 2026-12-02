#!/usr/bin/env bash
# Figure S4: tangent linear model and cost-function gradient verification.
#
# Usage: ./si04_tlm_gradient_check.sh [--simulate]
#   --simulate reruns the checks with the settings of the published figure
#   (model pco2geowc_reg, SSP2-4.5, theta = 15 deg). This takes a few minutes, skips
#   the assimilation, and downloads the RCMIP input files (~70 MB) on first use.

FIGURE="Figure S4: tangent linear model and cost-function gradient checks"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

MODEL="pco2geowc_reg"

if [[ "${SIMULATE}" == 1 ]]; then
    log="${SIM_DATA_DIR}/logs/checks_${MODEL}.log"
    echo "Running the tangent linear, adjoint and gradient checks (no assimilation); log: ${log}"
    (cd "${REPO_ROOT}" && var-assim --model "${MODEL}" --scenario ssp245 --noise_model AR1 \
        --reg_noise --windowing debug --tmin 2025 --theta 15 --ecs 3.0 --n_ens 10 \
        --check_components --no_opt) > "${log}" 2>&1 \
        || die "the checks failed; see ${log}"
fi

# plots the most recent check run in <data dir>/checks/${MODEL}
python figure_mains/tlm_gradient_check_plot.py --model "${MODEL}" \
    --outfile "${FIGS_DIR}/figS04_tlm_gradient_check.png"
