"""Statistical hypothesis tests and effect sizes comparing unlearning methods."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d effect size for paired samples."""
    diff = x - y
    if len(diff) < 2:
        return 0.0
    sd_diff = float(np.std(diff, ddof=1)) + 1e-12
    return float(np.mean(diff) / sd_diff)


def compute_rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial correlation effect size for Wilcoxon signed-rank test."""
    diff = x - y
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
    from scipy.stats import rankdata

    abs_diff = np.abs(diff)
    ranks = rankdata(abs_diff)
    w_pos = float(np.sum(ranks[diff > 0]))
    w_neg = float(np.sum(ranks[diff < 0]))
    total = w_pos + w_neg
    if total == 0:
        return 0.0
    return float((w_pos - w_neg) / total)


def run_paired_statistical_test(
    scores_method_a: np.ndarray,
    scores_method_b: np.ndarray,
    metric_name: str = "metric",
) -> dict[str, Any]:
    """Run Wilcoxon signed-rank and paired t-test between two methods over multiple seeds."""
    if len(scores_method_a) != len(scores_method_b) or len(scores_method_a) < 2:
        return {
            "metric": metric_name,
            "n_samples": len(scores_method_a),
            "mean_a": float(np.mean(scores_method_a)) if len(scores_method_a) else 0.0,
            "mean_b": float(np.mean(scores_method_b)) if len(scores_method_b) else 0.0,
            "mean_diff": 0.0,
            "wilcoxon_stat": None,
            "wilcoxon_p_value": 1.0,
            "ttest_stat": None,
            "ttest_p_value": 1.0,
            "cohens_d": 0.0,
            "rank_biserial": 0.0,
        }

    from scipy.stats import ttest_rel, wilcoxon

    diff = scores_method_a - scores_method_b
    mean_a = float(np.mean(scores_method_a))
    mean_b = float(np.mean(scores_method_b))
    mean_diff = float(np.mean(diff))

    # Wilcoxon signed-rank
    w_stat, w_p = None, 1.0
    if not np.all(diff == 0):
        try:
            res_w = wilcoxon(scores_method_a, scores_method_b)
            w_stat = float(res_w.statistic)
            w_p = float(res_w.pvalue)
        except Exception:
            pass

    # Paired t-test
    t_stat, t_p = None, 1.0
    if not np.all(diff == 0):
        try:
            res_t = ttest_rel(scores_method_a, scores_method_b)
            t_stat = float(res_t.statistic)
            t_p = float(res_t.pvalue)
        except Exception:
            pass

    cohens_d = compute_cohens_d_paired(scores_method_a, scores_method_b)
    rank_bis = compute_rank_biserial(scores_method_a, scores_method_b)

    return {
        "metric": metric_name,
        "n_samples": len(scores_method_a),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "std_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p_value": w_p,
        "ttest_stat": t_stat,
        "ttest_p_value": t_p,
        "cohens_d": cohens_d,
        "rank_biserial": rank_bis,
    }
