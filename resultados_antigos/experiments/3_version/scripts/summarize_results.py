#!/usr/bin/env python3
"""Summarize final results, compute statistics, paired Wilcoxon tests, and export CSV/JSON."""

import csv
import json
import logging
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qfl.evaluation.statistical_tests import run_paired_statistical_test
from qfl.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def compute_summary_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.array(values, dtype=float)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {
        "mean": m,
        "std": sd,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": float(m - 1.96 * se),
        "ci95_high": float(m + 1.96 * se),
    }


def main():
    configure_logging()
    final_dir = ROOT / "experiments" / "3_version" / "outputs" / "final_runs"
    summary_dir = ROOT / "experiments" / "3_version" / "outputs" / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    if not final_dir.exists():
        LOGGER.error("Final runs directory %s does not exist.", final_dir)
        return

    run_files = list(final_dir.glob("*.json"))
    LOGGER.info("Found %d final run files in %s", len(run_files), final_dir)

    runs = []
    for rf in run_files:
        try:
            with open(rf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status") == "completed":
                runs.append(data)
        except Exception:
            pass

    if not runs:
        LOGGER.warning("No completed runs found to summarize.")
        return

    # Group by encoding
    by_encoding: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_encoding.setdefault(r["encoding"], []).append(r)

    summary_output = {}
    stat_tests_output = []

    for encoding, enc_runs in by_encoding.items():
        summary_output[encoding] = {}
        modes = ["no_unlearning", "shap_only", "qfi_only", "shap_qfi", "retrain_complete"]

        metrics_data: dict[str, dict[str, list[float]]] = {m: {} for m in modes}

        for r in enc_runs:
            b_dict = r.get("baselines", {})
            for m in modes:
                if m not in b_dict:
                    continue
                bm = b_dict[m]
                metrics_data[m].setdefault("forget_accuracy_after", []).append(bm.get("forget_accuracy_after", bm.get("forget_accuracy", 0.0)))
                metrics_data[m].setdefault("retain_accuracy_after", []).append(bm.get("retain_accuracy_after", bm.get("retain_accuracy", 0.0)))
                metrics_data[m].setdefault("mia_auc_after", []).append(bm.get("mia_auc_after", bm.get("mia_auc", 0.5)))
                metrics_data[m].setdefault("duration", []).append(bm.get("duration", 0.0))

        # Compute summary stats per mode
        for m in modes:
            summary_output[encoding][m] = {
                "num_runs": len(enc_runs),
                "forget_accuracy": compute_summary_stats(metrics_data[m].get("forget_accuracy_after", [])),
                "retain_accuracy": compute_summary_stats(metrics_data[m].get("retain_accuracy_after", [])),
                "mia_auc": compute_summary_stats(metrics_data[m].get("mia_auc_after", [])),
                "duration": compute_summary_stats(metrics_data[m].get("duration", [])),
            }

        # Run statistical tests: shap_qfi vs other baselines
        sq_forget = np.array(metrics_data["shap_qfi"].get("forget_accuracy_after", []))
        sq_retain = np.array(metrics_data["shap_qfi"].get("retain_accuracy_after", []))
        sq_mia = np.array(metrics_data["shap_qfi"].get("mia_auc_after", []))

        for other_m in ["no_unlearning", "shap_only", "qfi_only", "retrain_complete"]:
            oth_forget = np.array(metrics_data[other_m].get("forget_accuracy_after", []))
            oth_retain = np.array(metrics_data[other_m].get("retain_accuracy_after", []))
            oth_mia = np.array(metrics_data[other_m].get("mia_auc_after", []))

            if len(sq_forget) == len(oth_forget) and len(sq_forget) >= 2:
                t_forget = run_paired_statistical_test(sq_forget, oth_forget, "forget_accuracy")
                t_retain = run_paired_statistical_test(sq_retain, oth_retain, "retain_accuracy")
                t_mia = run_paired_statistical_test(sq_mia, oth_mia, "mia_auc")

                stat_tests_output.append({"encoding": encoding, "comparison": f"shap_qfi vs {other_m}", "forget_accuracy": t_forget, "retain_accuracy": t_retain, "mia_auc": t_mia})

    # Save summary JSON
    with open(summary_dir / "unlearning_summary_v3.json", "w", encoding="utf-8") as sf:
        json.dump(summary_output, sf, indent=2)

    with open(summary_dir / "statistical_tests.json", "w", encoding="utf-8") as stf:
        json.dump(stat_tests_output, stf, indent=2)

    # Save CSV
    csv_path = summary_dir / "aggregated_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["encoding", "baseline", "metric", "mean", "std", "ci95_low", "ci95_high"])
        for enc, enc_data in summary_output.items():
            for mode, m_data in enc_data.items():
                for met in ["forget_accuracy", "retain_accuracy", "mia_auc", "duration"]:
                    s = m_data[met]
                    writer.writerow([enc, mode, met, s["mean"], s["std"], s["ci95_low"], s["ci95_high"]])

    LOGGER.info("Summary and statistical tests successfully written to %s", summary_dir)


if __name__ == "__main__":
    main()
