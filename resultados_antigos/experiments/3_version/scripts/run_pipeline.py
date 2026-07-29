#!/usr/bin/env python3
"""Unified End-to-End Pipeline for Version 3 (Training Grid Search -> Unlearning Grid Search -> 10 Seeds -> Statistical Summary)."""

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qfl.experiments.grid_search import run_grid_search_experiment
from qfl.experiments.training_grid_search import run_training_grid_search
from qfl.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def main():
    configure_logging()
    version_dir = ROOT / "experiments" / "3_version"
    config_path = version_dir / "configs" / "full_experiment.yaml"

    if not config_path.exists():
        config_path = version_dir / "config.yaml"

    LOGGER.info("==================================================================")
    LOGGER.info("STARTING UNIFIED PIPELINE FOR VERSION 3 IN %s", version_dir)
    LOGGER.info("==================================================================")

    # ------------------------------------------------ Phase 1: Training Grid Search
    LOGGER.info("[PHASE 1/5] Running Training Grid Search...")
    t1_start = time.perf_counter()
    train_grid_res = run_training_grid_search(config_path, version_dir)
    LOGGER.info("[PHASE 1/5] Completed in %.2fs. Best Training Params: %s", time.perf_counter() - t1_start, train_grid_res.get("best_training_hyperparameters"))

    # Load best training hyperparameters
    best_train_file = version_dir / "outputs" / "grid_search" / "best_training_hyperparameters.json"
    if best_train_file.exists():
        with open(best_train_file, "r", encoding="utf-8") as btf:
            best_train_hp = json.load(btf)
        with open(config_path, "r", encoding="utf-8") as cf:
            import yaml
            raw_cfg = yaml.safe_load(cf)
        raw_cfg["train_lr"] = best_train_hp.get("train_lr", raw_cfg.get("train_lr", 0.2))
        raw_cfg["train_epochs"] = best_train_hp.get("train_epochs", raw_cfg.get("train_epochs", 20))
        raw_cfg["num_layers"] = best_train_hp.get("num_layers", raw_cfg.get("num_layers", 2))
        raw_cfg["data_reuploads"] = best_train_hp.get("data_reuploads", raw_cfg.get("data_reuploads", 2))
        with open(config_path, "w", encoding="utf-8") as cf:
            yaml.dump(raw_cfg, cf)

    # ----------------------------------------------- Phase 2: Unlearning Grid Search
    LOGGER.info("[PHASE 2/5] Running Unlearning Grid Search...")
    t2_start = time.perf_counter()
    unlearn_grid_res = run_grid_search_experiment(config_path, version_dir / "outputs")
    LOGGER.info("[PHASE 2/5] Completed in %.2fs. Best Unlearning Params: %s", time.perf_counter() - t2_start, unlearn_grid_res.get("best_hyperparameters"))

    # --------------------------------------------- Phase 3: Final 10-Seed Experiment
    LOGGER.info("[PHASE 3/5] Running Final 10-Seed Experiment...")
    t3_start = time.perf_counter()
    import importlib
    run_final_mod = importlib.import_module("experiments.3_version.scripts.run_final_experiment")
    run_final_mod.main()
    LOGGER.info("[PHASE 3/5] Completed in %.2fs.", time.perf_counter() - t3_start)

    # ------------------------------------- Phase 4 & 5: Summaries & Statistical Tests
    LOGGER.info("[PHASE 4/5 & 5/5] Generating Statistical Summaries, Bootstrap CIs & Wilcoxon Tests...")
    run_summary_mod = importlib.import_module("experiments.3_version.scripts.summarize_results")
    run_summary_mod.main()

    LOGGER.info("==================================================================")
    LOGGER.info("UNIFIED PIPELINE SUCCESSFULLY COMPLETED FOR VERSION 3!")
    LOGGER.info("==================================================================")


if __name__ == "__main__":
    main()
