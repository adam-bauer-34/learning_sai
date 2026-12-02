#!/usr/bin/env bash
# Figure S6: ECS and TCR posteriors across SAI ramps and start times.
# Same simulations as Figure S5.
#
# Usage: ./si06_ecs_tcr_sai_start_2040.sh [--simulate] [--yes]
#   --simulate reruns 36 simulations (6 configurations x 6 true angles), all shared
#   with Figure S5.

FIGURE="Figure S6: ECS and TCR learning when SAI starts in 2025 vs. 2040"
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
    python figure_mains/ecs_tcr_extract.py "${SELECT[@]}" --overwrite
    python figure_mains/ecs_tcr_extract.py "${SELECT[@]}" --sai_start_time 2040 --overwrite
fi

python figure_mains/ecs_tcr_sai_start_plot.py "${SELECT[@]}" --sai_start_time 2040 \
    --outfile "${FIGS_DIR}/figS06_ecs_tcr_sai_start_2040.png"
