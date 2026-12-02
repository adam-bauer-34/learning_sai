"""Print the paths in config/paths.yaml as shell `export` lines.

Used by lib/common.sh as `eval "$(python lib/paths.py)"`. Relative paths are
resolved against the reproduction/ directory, so the scripts work from anywhere.
"""

import shlex
import sys
from pathlib import Path

import yaml

REPRO_DIR = Path(__file__).resolve().parent.parent
PATHS_FILE = REPRO_DIR / "config" / "paths.yaml"

# yaml key -> exported shell variable
KEYS = {
    "zenodo_data_dir": "ZENODO_DATA_DIR",
    "simulation_data_dir": "SIM_DATA_DIR",
    "figs_dir": "FIGS_DIR",
}


def main():
    with open(PATHS_FILE, "r") as f:
        paths = yaml.safe_load(f) or {}

    missing = [k for k in KEYS if not paths.get(k)]
    if missing:
        sys.exit(f"{PATHS_FILE}: missing {', '.join(missing)}")

    for key, var in KEYS.items():
        p = Path(str(paths[key])).expanduser()
        if not p.is_absolute():
            p = REPRO_DIR / p
        print(f"export {var}={shlex.quote(str(p.resolve()))}")


if __name__ == "__main__":
    main()
