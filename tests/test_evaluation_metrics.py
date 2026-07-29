import numpy as np
import pytest
from qfl.evaluation.predictive import evaluate_predictions


def test_predictive_metrics_known_values():
    metrics = evaluate_predictions(np.array([0, 0, 1, 1]), np.array([.1, .6, .8, .9]))
    assert metrics["accuracy"] == .75
    assert metrics["balanced_accuracy"] == .75


def test_nonfinite_probabilities_are_invalid():
    with pytest.raises(ValueError, match="finite"):
        evaluate_predictions(np.array([0, 1]), np.array([.1, np.nan]))
