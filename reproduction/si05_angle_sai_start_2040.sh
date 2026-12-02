#!/usr/bin/env bash
# Figure S5: SAI angle learning across SAI scenario designs and SAI start dates.
# 2-region model, Medium CO2, three ramps, 0.5 deg C cooling; SAI starting in 2025
# (as Figure 3) and in 2040.
#
# Usage: ./si05_angle_sai_start_2040.sh [--simulate] [--yes]
#   --simulate reruns 36 simulations (6 configurations x 6 true angles), 18 of which
#   are shared with Figure 3.

FIGURE="Figure S5: SAI angle learning when SAI starts in 2025 vs. 2040"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

SELECT=(--nreg 2 --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1)

if [[ "${SIMULATE}" == 1 ]]; then
    for ramp in fast linear slow; do
        plan 2 M-ext "${ramp}" 0.1
        plan 2 M-ext "${ramp}" 0.1 2040
    done
    run_plan
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --overwrite
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --sai_start_time 2040 --overwrite
fi

python figure_mains/theta_learning_sai_start_plot.py "${SELECT[@]}" --sai_start_time 2040 \
    --outfile "${FIGS_DIR}/figS05_angle_sai_start_2040.png"
