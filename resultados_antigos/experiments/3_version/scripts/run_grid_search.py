#!/usr/bin/env python3
"""Run Grid Search for Version 3 hyperparameter selection."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qfl.experiments.grid_search import run_grid_search_experiment
from qfl.utils.logging import configure_logging


def main():
    configure_logging()
    config_path = ROOT / "experiments" / "3_version" / "configs" / "grid_search.yaml"
    output_dir = ROOT / "experiments" / "3_version" / "outputs"
    print(f"Starting Grid Search using {config_path}...")
    res = run_grid_search_experiment(config_path, output_dir)
    print(f"Grid search completed. Results: {res}")


if __name__ == "__main__":
    main()
