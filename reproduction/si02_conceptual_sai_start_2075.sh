#!/usr/bin/env bash
# Figure S2: conceptual model where SAI begins in 2075.
#
# Usage: ./si02_conceptual_sai_start_2075.sh

FIGURE="Figure S2: conceptual model where SAI begins in 2075"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/conceptual_se_figure.py --year0 2075 \
    --outfile "${FIGS_DIR}/figS02_conceptual_sai_start_2075.png"
