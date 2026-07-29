"""Unit tests for bootstrap confidence intervals and statistical testing."""

import numpy as np
import pytest

from qfl.evaluation.bootstrap import bootstrap_metric_ci, paired_bootstrap_difference_ci
from qfl.evaluation.statistical_tests import compute_cohens_d_paired, compute_rank_biserial, run_paired_statistical_test


def test_bootstrap_metric_ci():
    m_scores = np.array([0.9, 0.8, 0.85, 0.95, 0.88])
    nm_scores = np.array([0.2, 0.1, 0.15, 0.3, 0.25])

    def metric_auc(labels, scores):
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))

    res = bootstrap_metric_ci(m_scores, nm_scores, metric_auc, n_resamples=50, seed=42)
    assert res["ci_lower"] <= res["ci_upper"]
    assert 0.0 <= res["estimate"] <= 1.0


def test_run_paired_statistical_test():
    a = np.array([0.8, 0.82, 0.85, 0.79, 0.88])
    b = np.array([0.7, 0.72, 0.75, 0.69, 0.78])

    res = run_paired_statistical_test(a, b, "test_acc")
    assert res["mean_diff"] > 0.0
    assert res["cohens_d"] > 0.0
    assert "wilcoxon_p_value" in res
