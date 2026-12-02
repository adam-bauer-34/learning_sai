#!/usr/bin/env bash
# Make every figure and table, in paper order.
#
# Usage: ./run_all.sh [--simulate] [--yes]
#   Arguments are passed to each script. Without --simulate everything is drawn
#   from the Zenodo data in a few minutes. With --simulate, every simulation in
#   the paper is rerun on this machine, one after another (weeks; see the README
#   for running them on an HPC instead).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

for script in 0[2-9]_*.sh si[0-9][0-9]_*.sh sitab[0-9][0-9]_*.sh; do
    echo
    echo ">>> ${script}"
    "./${script}" "$@"
done

echo
echo "All figures and tables are in the figs_dir set in config/paths.yaml."
