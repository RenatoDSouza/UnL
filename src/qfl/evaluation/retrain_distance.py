"""Direct distance metrics comparing unlearned models to the retrained reference."""

from __future__ import annotations

import numpy as np

from qfl.quantum.model import QuantumClassifier


def compute_retrain_distances(
    model_unlearn: QuantumClassifier,
    model_retrain: QuantumClassifier,
    x_forget: np.ndarray,
    y_forget: np.ndarray,
    x_retain: np.ndarray,
    y_retain: np.ndarray,
    forget_acc_unlearn: float,
    forget_acc_retrain: float,
    retain_acc_unlearn: float,
    retain_acc_retrain: float,
    mia_auc_unlearn: float,
    mia_auc_retrain: float,
) -> dict[str, float]:
    """Compute distances between the unlearned model and retrained reference."""
    dist_forget_acc = abs(forget_acc_unlearn - forget_acc_retrain)
    dist_retain_acc = abs(retain_acc_unlearn - retain_acc_retrain)
    dist_mia_auc = abs(mia_auc_unlearn - mia_auc_retrain)

    # Functional prediction distance
    def pred_dist(x: np.ndarray) -> float:
        if len(x) == 0:
            return 0.0
        p_u = np.asarray(model_unlearn.predict_proba(x))[:, 1]
        p_r = np.asarray(model_retrain.predict_proba(x))[:, 1]
        return float(np.mean(np.abs(p_u - p_r)))

    dist_pred_forget = pred_dist(x_forget)
    dist_pred_retain = pred_dist(x_retain)

    # Relative weight distance
    w_u = model_unlearn.flat_weights
    w_r = model_retrain.flat_weights
    norm_diff = float(np.linalg.norm(w_u - w_r))
    norm_retrain = float(np.linalg.norm(w_r)) + 1e-12
    dist_weights = norm_diff / norm_retrain

    return {
        "distance_forget_accuracy": dist_forget_acc,
        "distance_retain_accuracy": dist_retain_acc,
        "distance_mia_auc": dist_mia_auc,
        "distance_prediction_forget": dist_pred_forget,
        "distance_prediction_retain": dist_pred_retain,
        "distance_weights": dist_weights,
    }
