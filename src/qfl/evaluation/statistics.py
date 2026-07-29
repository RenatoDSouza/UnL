"""Small-sample summaries and paired comparisons for scientific runs."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.stats import t


def summarize_samples(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"mean": None, "sd": None, "median": None, "min": None, "max": None, "ci95_low": None, "ci95_high": None, "cv": None, "n": 0, "uncertainty_estimable": False}
    result = {"mean": float(np.mean(a)), "sd": None, "median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)), "ci95_low": None, "ci95_high": None, "cv": None, "n": int(len(a)), "uncertainty_estimable": len(a) >= 2}
    if len(a) >= 2:
        sd = float(np.std(a, ddof=1)); se = sd / np.sqrt(len(a)); critical = float(t.ppf((1 + confidence) / 2, len(a) - 1))
        result.update(sd=sd, ci95_low=result["mean"] - critical * se, ci95_high=result["mean"] + critical * se, cv=sd / abs(result["mean"]) if result["mean"] != 0 else None)
    return result


def paired_comparison(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> dict[str, Any]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or not len(x):
        raise ValueError("paired samples must be non-empty and have identical shapes")
    diff = x - y
    summary = summarize_samples(diff)
    summary["effect_size_paired"] = float(np.mean(diff) / np.std(diff, ddof=1)) if len(diff) >= 2 and np.std(diff, ddof=1) > 0 else None
    return summary


def holm_adjust(p_values: list[float] | np.ndarray) -> list[float]:
    p = np.asarray(p_values, dtype=float); order = np.argsort(p); adjusted = np.empty(len(p)); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx])); adjusted[idx] = running
    return adjusted.tolist()
