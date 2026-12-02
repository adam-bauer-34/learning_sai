#!/usr/bin/env bash
# Figure S3: conceptual model with oscillatory SAI forcing.
# As Figure 2, with an annual 0.05 deg C modulation of the SAI cooling.
#
# Usage: ./si03_conceptual_oscillatory_sai.sh

FIGURE="Figure S3: conceptual model with oscillatory SAI forcing"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/conceptual_se_figure.py --year0 2025 --modulated \
    --outfile "${FIGS_DIR}/figS03_conceptual_oscillatory_sai.png"
