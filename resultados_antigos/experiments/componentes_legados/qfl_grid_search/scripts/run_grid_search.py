#!/usr/bin/env python3
"""Materialize and inspect the deterministic V3 screening grid."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from qfl.experiments.grid_search import expand_grid, configuration_hash
from qfl.utils.provenance import atomic_write_json, collect_provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="experiments/qfl_grid_search/outputs/grid_v3")
    parser.add_argument("--dry-run", action="store_true", help="Only validate and materialize the manifest")
    args = parser.parse_args()
    payload = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    candidates = expand_grid(payload); output = Path(args.output_dir); (output / "trials").mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "planned" if args.dry_run else "awaiting_trial_backend",
        "selection_split": payload.get("selection_split"),
        "test_accessed": False,
        "config_hash": configuration_hash(payload),
        "num_candidates": len(candidates),
        "candidates": [c.__dict__ for c in candidates],
        "provenance": collect_provenance(config_path=args.config, seeds=payload.get("seeds", {})),
    }
    atomic_write_json(output / "manifest.json", manifest)
    if not args.dry_run:
        raise SystemExit("Manifest created. Use the Python run_candidate API with an explicit validation-only trial backend.")


if __name__ == "__main__": main()
