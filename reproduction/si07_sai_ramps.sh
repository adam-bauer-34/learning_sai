#!/usr/bin/env bash
# Figure S7: SAI ramps (fast, linear, slow), as used by the model runs.
#
# Usage: ./si07_sai_ramps.sh

FIGURE="Figure S7: SAI ramps"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/sai_ramp_shapes.py --outfile "${FIGS_DIR}/figS07_sai_ramps.png"
