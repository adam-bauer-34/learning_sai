#!/usr/bin/env bash
# Figure 2: conceptual model results.
# Standard errors of Gamma_CO2 and Gamma_SAI as observations accumulate, for each
# CO2 scenario and SAI ramp, with SAI starting in 2025. Computed directly (seconds).
#
# Usage: ./02_conceptual_model.sh

FIGURE="Figure 2: conceptual model results"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/conceptual_se_figure.py --year0 2025 \
    --outfile "${FIGS_DIR}/fig02_conceptual_model.png"
