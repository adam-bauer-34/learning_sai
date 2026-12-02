#!/usr/bin/env bash
# Figure S1: conceptual model results with global noise.
# As Figure 2 (0.5 deg C cooling), with regional AR(0) noise alone and with added
# global AR(1) internal variability, estimated by generalized least squares.
#
# Usage: ./si01_conceptual_global_noise.sh

FIGURE="Figure S1: conceptual model results with global noise"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/conceptual_se_figure.py --global_noise \
    --outfile "${FIGS_DIR}/figS01_conceptual_global_noise.png"
