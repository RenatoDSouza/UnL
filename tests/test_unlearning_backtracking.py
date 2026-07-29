"""Unit tests for backtracking, stop reasons, and objective functions in hybrid unlearning."""

import numpy as np
import pytest

from qfl.federated.hybrid_unlearning import (
    HybridSHAPQFIUnlearner,
    UnlearningIterationLog,
    compute_unlearning_objective,
    summarize_shap_mask,
)
from qfl.quantum.model import QuantumClassifier


def test_compute_unlearning_objective():
    obj, comps = compute_unlearning_objective(
        forget_accuracy=0.7,
        retain_accuracy=0.8,
        retain_loss=0.2,
        retrain_forget_accuracy=0.7,
        retrain_retain_accuracy=0.8,
        retain_loss_before=0.2,
    )
    assert obj == pytest.approx(0.0)
    assert comps["forget_distance"] == pytest.approx(0.0)
    assert comps["retain_accuracy_drop"] == pytest.approx(0.0)


def test_summarize_shap_mask():
    shap_vals = np.array([0.1, 0.4, 0.2, 0.8])
    mask = np.array([0.0, 1.0, 0.0, 1.0])
    summary = summarize_shap_mask(shap_vals, mask, threshold=0.3)
    assert summary["selected_parameters"] == 2
    assert summary["total_parameters"] == 4
    assert summary["mask_density"] == pytest.approx(0.5)
    assert summary["shap_max"] == pytest.approx(0.8)


def test_ascent_stop_reason_and_logging():
    model = QuantumClassifier(num_wires=2, num_layers=1, prefer_gpu=False)
    unlearner = HybridSHAPQFIUnlearner(model)

    x_f = np.random.randn(5, 2)
    y_f = np.array([0, 1, 0, 1, 0])
    x_r = np.random.randn(5, 2)
    y_r = np.array([1, 0, 1, 0, 1])
    mask = np.ones(model.flat_weights.size)

    steps, qfi_cond, accepted_sizes, logs, stop_reason, diagnostics = unlearner.ascent(
        x_forget=x_f,
        y_forget=y_f,
        x_retain=x_r,
        y_retain=y_r,
        mask=mask,
        use_qfi=True,
        retrain_forget_accuracy=0.5,
        retrain_retain_accuracy=0.5,
        retain_loss_before=0.3,
        lr=0.1,
        max_steps=2,
    )

    assert isinstance(stop_reason, str)
    assert len(stop_reason) > 0
    assert isinstance(logs, tuple)
    if len(logs) > 0:
        assert isinstance(logs[0], UnlearningIterationLog)
