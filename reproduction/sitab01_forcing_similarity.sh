#!/usr/bin/env bash
# Table S1: uncentered cosine similarity between the CO2 and SAI forcings.
# Written as .csv and as a LaTeX tabular.
#
# Usage: ./sitab01_forcing_similarity.sh

FIGURE="Table S1: similarity between forcing time series"
USES_MODEL_OUTPUT=0
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"
setup "$@"

python figure_mains/forcing_similarity_table.py \
    --outfile "${FIGS_DIR}/tableS01_forcing_similarity.csv"
