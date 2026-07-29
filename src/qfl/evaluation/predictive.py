"""Strict binary predictive metrics at global and client level."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(probabilities, edges[1:-1]), n_bins - 1)
    total = len(y_true)
    return float(sum(
        np.sum(bins == idx) / total * abs(np.mean(y_true[bins == idx]) - np.mean(probabilities[bins == idx]))
        for idx in range(n_bins) if np.any(bins == idx)
    )) if total else 0.0


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, *, threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 2:
        if p.shape[1] != 2:
            raise ValueError("probabilities must have two columns for binary classification")
        p = p[:, 1]
    p = p.reshape(-1)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("labels and probabilities must be non-empty and have equal lengths")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    pred = (p >= threshold).astype(int)
    unique = np.unique(y)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)) if len(unique) == 2 else None,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "log_loss": float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "single_class": len(unique) < 2,
    }


def evaluate_federated_predictions(client_data: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Aggregate ``client_id -> (labels, probabilities)`` into micro/macro views."""
    if not client_data:
        raise ValueError("At least one client is required")
    per_client = {cid: evaluate_predictions(y, p) for cid, (y, p) in client_data.items()}
    all_y = np.concatenate([np.asarray(y) for y, _ in client_data.values()])
    all_p = np.concatenate([np.asarray(p)[:, 1] if np.asarray(p).ndim == 2 else np.asarray(p) for _, p in client_data.values()])
    micro = evaluate_predictions(all_y, all_p)
    numeric = ("accuracy", "balanced_accuracy", "roc_auc", "f1", "precision", "recall", "log_loss", "brier_score", "ece")
    macro = {
        key: float(np.mean([m[key] for m in per_client.values() if m[key] is not None]))
        if any(m[key] is not None for m in per_client.values()) else None
        for key in numeric
    }
    balanced = [m["balanced_accuracy"] for m in per_client.values()]
    return {"micro": micro, "macro": macro, "per_client": per_client, "worst_client_balanced_accuracy": float(min(balanced))}
