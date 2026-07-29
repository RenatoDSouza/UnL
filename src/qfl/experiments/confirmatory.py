"""Locked-test confirmatory experiment orchestration."""

from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from qfl.experiments.pipeline import load_training_config, run_training_experiment
from qfl.utils.provenance import atomic_write_json, collect_provenance


SELECTED_FIELDS = {"encoding", "num_layers", "learning_rate", "local_epochs", "data_reuploads", "num_rounds"}


def load_locked_configuration(config_path: str | Path, best_config_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import yaml
    confirmatory = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    best_artifact = json.loads(Path(best_config_path).read_text(encoding="utf-8"))
    best = best_artifact.get("candidate", best_artifact)
    for key in SELECTED_FIELDS:
        if key in confirmatory and key in best and confirmatory[key] != best[key]:
            raise ValueError(f"Confirmatory config silently overrides selected field {key!r}")
    merged = dict(confirmatory)
    mapping = {"encoding": "encoding_modes", "learning_rate": "train_lr", "local_epochs": "train_epochs"}
    for key in SELECTED_FIELDS:
        if key in best:
            merged[mapping.get(key, key)] = [best[key]] if key == "encoding" else best[key]
    merged["evaluation_split"] = "test"
    seeds = merged.get("seeds", {})
    if isinstance(seeds, dict):
        merged["seeds"] = seeds.get("model_initialization", [])
    if len(merged.get("seeds", [])) < 5:
        raise ValueError("Confirmatory evaluation requires at least five initialization seeds")
    return merged, best_artifact


def run_confirmatory(config_path: str | Path, best_config_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    payload, best = load_locked_configuration(config_path, best_config_path)
    if output_dir is not None: payload["output_dir"] = str(output_dir)
    config = load_training_config(payload)
    summary = run_training_experiment(config)
    summary["selection_artifact"] = best
    summary["provenance"] = collect_provenance(config_path=config_path, seeds={"model_initialization": config.seeds}, status="completed")
    atomic_write_json(Path(config.output_dir) / "confirmatory_summary.json", summary)
    return summary
