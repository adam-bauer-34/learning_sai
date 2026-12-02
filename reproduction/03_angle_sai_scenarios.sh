#!/usr/bin/env bash
# Figure 3: SAI angle learning across SAI scenario designs.
# 2-region model, Medium CO2, fast/linear/slow SAI ramps, 0.5 and 1 deg C total cooling.
#
# Usage: ./03_angle_sai_scenarios.sh [--simulate] [--yes]
#   --simulate reruns 36 simulations (6 configurations x 6 true angles).

FIGURE="Figure 3: SAI angle learning across SAI scenario designs"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

SELECT=(--nreg 2 --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1 0.2)

if [[ "${SIMULATE}" == 1 ]]; then
    for ramp in fast linear slow; do
        for dpd in 0.1 0.2; do
            plan 2 M-ext "${ramp}" "${dpd}"
        done
    done
    run_plan
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --overwrite
fi

python figure_mains/theta_learning_plot.py "${SELECT[@]}" \
    --outfile "${FIGS_DIR}/fig03_angle_sai_scenarios.png"
