"""Unit tests for MIA attack variants and metrics."""

import numpy as np
import pytest

from qfl.evaluation.mia import compute_attack_metrics, evaluate_multiple_mias
from qfl.quantum.model import QuantumClassifier


def test_compute_attack_metrics():
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3])
    metrics = compute_attack_metrics(labels, scores)
    assert metrics["auc"] == pytest.approx(1.0)
    assert "tpr_at_1_fpr" in metrics
    assert "tpr_at_5_fpr" in metrics


def test_evaluate_multiple_mias():
    model = QuantumClassifier(num_wires=2, num_layers=1, prefer_gpu=False)
    x_m = np.random.randn(6, 2)
    y_m = np.array([0, 1, 0, 1, 0, 1])
    x_nm = np.random.randn(6, 2)
    y_nm = np.array([1, 0, 1, 0, 1, 0])

    res = evaluate_multiple_mias(model, x_m, y_m, x_nm, y_nm, train_classifier=True)
    assert "loss_attack" in res
    assert "confidence_attack" in res
    assert "entropy_attack" in res
    assert "margin_attack" in res
    assert "learned_attack" in res
    assert res["loss_attack"]["auc"] >= 0.0
