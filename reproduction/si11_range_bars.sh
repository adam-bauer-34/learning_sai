#!/usr/bin/env bash
# Figure S11: uncertainty reduction in theta across SAI ramps and CO2 scenarios,
# in 2050 and 2100 (2-region model, 0.5 deg C cooling).
#
# Usage: ./si11_range_bars.sh [--simulate] [--yes]
#   --simulate reruns 36 simulations (6 configurations x 6 true angles), all shared
#   with Figures 3 and 4.

FIGURE="Figure S11: uncertainty reduction across SAI ramps and CO2 scenarios"
USES_MODEL_OUTPUT=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

if [[ "${SIMULATE}" == 1 ]]; then
    for ramp in fast slow; do
        plan 2 M-ext "${ramp}" 0.1
    done
    for scenario in H-ext M-ext L-ext VLHO-ext; do
        plan 2 "${scenario}" linear 0.1
    done
    run_plan
    python figure_mains/theta_learning_extract.py --nreg 2 --scenarios M-ext \
        --sai_ramps fast slow --deg_p_dec 0.1 --overwrite
    python figure_mains/theta_learning_extract.py --nreg 2 --scenarios H-ext M-ext L-ext VLHO-ext \
        --sai_ramps linear --deg_p_dec 0.1 --overwrite
fi

python figure_mains/theta_range_bars_plot.py --nreg 2 --scenarios H-ext M-ext L-ext VLHO-ext \
    --sai_ramps fast linear slow --deg_p_dec 0.1 --sai_panel_scenario M-ext --co2_panel_ramp linear \
    --outfile "${FIGS_DIR}/figS11_range_bars.png"
