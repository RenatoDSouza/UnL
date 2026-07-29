"""Bootstrap confidence intervals and hypothesis testing for unlearning evaluation."""

from __future__ import annotations

from typing import Callable, Any

import numpy as np


def bootstrap_metric_ci(
    member_scores: np.ndarray,
    nonmember_scores: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Stratified bootstrap confidence interval for a membership classification metric."""
    if len(member_scores) == 0 or len(nonmember_scores) == 0:
        return {"estimate": 0.5, "ci_lower": 0.5, "ci_upper": 0.5}

    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    scores = np.concatenate([member_scores, nonmember_scores])
    point_estimate = float(metric_fn(labels, scores))

    rng = np.random.default_rng(seed)
    n_m = len(member_scores)
    n_nm = len(nonmember_scores)
    boot_estimates: list[float] = []

    for _ in range(max(10, n_resamples)):
        idx_m = rng.choice(n_m, size=n_m, replace=True)
        idx_nm = rng.choice(n_nm, size=n_nm, replace=True)
        b_scores = np.concatenate([member_scores[idx_m], nonmember_scores[idx_nm]])
        b_labels = labels
        try:
            boot_estimates.append(float(metric_fn(b_labels, b_scores)))
        except Exception:
            boot_estimates.append(point_estimate)

    alpha = (1.0 - confidence_level) / 2.0
    ci_lower = float(np.percentile(boot_estimates, alpha * 100))
    ci_upper = float(np.percentile(boot_estimates, (1.0 - alpha) * 100))

    return {
        "estimate": point_estimate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def paired_bootstrap_difference_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap for difference in metrics between two methods."""
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "p_value": 1.0}

    diffs = scores_a - scores_b
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means: list[float] = []

    for _ in range(max(10, n_resamples)):
        b_idx = rng.choice(n, size=n, replace=True)
        boot_means.append(float(np.mean(diffs[b_idx])))

    alpha = (1.0 - confidence_level) / 2.0
    ci_lower = float(np.percentile(boot_means, alpha * 100))
    ci_upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))

    # Two-sided empirical p-value for mean_diff == 0
    p_val = float(np.mean(np.abs(boot_means - mean_diff) >= abs(mean_diff)))

    return {
        "mean_diff": mean_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_val,
    }
