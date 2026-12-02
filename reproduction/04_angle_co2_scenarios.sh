#!/usr/bin/env bash
# Figure 4: SAI angle learning across CO2 scenarios.
# 2-region model, High/Medium/Low/Very Low High Overshoot CO2, linear SAI ramp,
# 0.5 deg C total cooling.
#
# Usage: ./04_angle_co2_scenarios.sh [--simulate] [--yes]
#   --simulate reruns 24 simulations (4 configurations x 6 true angles).

FIGURE="Figure 4: SAI angle learning across CO2 scenarios"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

SELECT=(--nreg 2 --scenarios H-ext M-ext L-ext VLHO-ext --sai_ramps linear --deg_p_dec 0.1)

if [[ "${SIMULATE}" == 1 ]]; then
    for scenario in H-ext M-ext L-ext VLHO-ext; do
        plan 2 "${scenario}" linear 0.1
    done
    run_plan
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --overwrite
fi

python figure_mains/theta_learning_plot.py "${SELECT[@]}" \
    --outfile "${FIGS_DIR}/fig04_angle_co2_scenarios.png"
