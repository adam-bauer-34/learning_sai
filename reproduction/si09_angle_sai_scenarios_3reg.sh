#!/usr/bin/env bash
# Figure S9: SAI angle learning across SAI scenario designs, three-region model.
# As Figure 3 with the 3-region model.
#
# Usage: ./si09_angle_sai_scenarios_3reg.sh [--simulate] [--yes]
#   --simulate reruns 36 simulations (6 configurations x 6 true angles) of the
#   3-region model, ~4 hours each on 16 cores.

FIGURE="Figure S9: SAI angle learning across SAI scenario designs (3 regions)"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

SELECT=(--nreg 3 --scenarios M-ext --sai_ramps fast linear slow --deg_p_dec 0.1 0.2)

if [[ "${SIMULATE}" == 1 ]]; then
    for ramp in fast linear slow; do
        for dpd in 0.1 0.2; do
            plan 3 M-ext "${ramp}" "${dpd}"
        done
    done
    run_plan
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --overwrite
fi

python figure_mains/theta_learning_plot.py "${SELECT[@]}" \
    --outfile "${FIGS_DIR}/figS09_angle_sai_scenarios_3reg.png"
