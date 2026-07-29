#!/usr/bin/env python3
from __future__ import annotations
import argparse
from qfl.experiments.confirmatory import run_confirmatory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a locked-test V3 confirmatory experiment")
    parser.add_argument("--config", required=True); parser.add_argument("--best-config", required=True)
    parser.add_argument("--evaluation-split", choices=["test"], default="test"); parser.add_argument("--output-dir")
    args = parser.parse_args(); run_confirmatory(args.config, args.best_config, args.output_dir)


if __name__ == "__main__": main()
