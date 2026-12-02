#!/usr/bin/env bash
# Figure S8: theta and beta priors.
# Reruns the calibration of the beta priors to the Harding et al. (2023) theta
# prior (about a minute), reports how close it lands to config/priors.yaml and
# config/truth.yaml, and draws the figure.
#
# Usage: ./si08_theta_beta_priors.sh

FIGURE="Figure S8: theta and beta priors"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python calibration/calibrate_beta_priors.py \
    --outfile "${FIGS_DIR}/figS08_theta_beta_priors.png"
