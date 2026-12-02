#!/usr/bin/env bash
# Figure S10: SAI angle learning across CO2 scenarios, three-region model.
# As Figure 4 with the 3-region model.
#
# Usage: ./si10_angle_co2_scenarios_3reg.sh [--simulate] [--yes]
#   --simulate reruns 24 simulations (4 configurations x 6 true angles) of the
#   3-region model, ~4 hours each on 16 cores; 6 are shared with Figure S9.

FIGURE="Figure S10: SAI angle learning across CO2 scenarios (3 regions)"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

SELECT=(--nreg 3 --scenarios H-ext M-ext L-ext VLHO-ext --sai_ramps linear --deg_p_dec 0.1)

if [[ "${SIMULATE}" == 1 ]]; then
    for scenario in H-ext M-ext L-ext VLHO-ext; do
        plan 3 "${scenario}" linear 0.1
    done
    run_plan
    python figure_mains/theta_learning_extract.py "${SELECT[@]}" --overwrite
fi

python figure_mains/theta_learning_plot.py "${SELECT[@]}" \
    --outfile "${FIGS_DIR}/figS10_angle_co2_scenarios_3reg.png"
