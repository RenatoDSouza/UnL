#!/usr/bin/env python3
"""Run the complete V3 protocol with one command."""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qfl.experiments.scientific_pipeline import ScientificPipeline, load_pipeline_config


def main() -> None:
    parser = argparse.ArgumentParser(description="QFL scientific pipeline V3")
    parser.add_argument("--config", default="experiments/pipeline_v3.yaml")
    parser.add_argument("--output-root", default="resultados")
    parser.add_argument("--run-id", help="Stable ID used to resume a previous execution")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Explicitly allow CPU execution (slow)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_pipeline_config(args.config)
    result = ScientificPipeline(
        config, args.config, output_root=args.output_root, run_id=args.run_id,
        resume=not args.no_resume, dry_run=args.dry_run, smoke=args.smoke, force_cpu=args.cpu,
    ).run()
    print(json.dumps({key: result.get(key) for key in ("run_id", "status", "health", "plan") if key in result}, indent=2))


if __name__ == "__main__": main()
