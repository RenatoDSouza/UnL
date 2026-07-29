"""Reference-based effectiveness criteria for machine unlearning."""

from __future__ import annotations
from typing import Any
import numpy as np


def functional_prediction_distance(model, retrained_model, x: np.ndarray) -> float:
    if not len(x):
        raise ValueError("Functional distance requires a non-empty audit set")
    left = np.asarray(model.predict_proba(x), dtype=float)[:, 1]
    right = np.asarray(retrained_model.predict_proba(x), dtype=float)[:, 1]
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Non-finite model probabilities")
    return float(np.mean(np.abs(left - right)))


def classify_unlearning_effectiveness(
    *, weights_before: np.ndarray, weights_after: np.ndarray,
    distance_before: float, distance_after: float, retain_metric_drop: float,
    weight_tolerance: float = 1e-10, min_improvement: float = 1e-4, retain_margin: float = 0.02,
    computational_failure: bool = False,
) -> dict[str, Any]:
    if computational_failure or not np.isfinite([distance_before, distance_after, retain_metric_drop]).all():
        return {"effectiveness": "failed", "changed_weights": False, "improved_reference_distance": False, "retain_damage_ok": False}
    changed = float(np.linalg.norm(np.asarray(weights_after) - np.asarray(weights_before))) > weight_tolerance
    improved = distance_after < distance_before - min_improvement
    retain_ok = retain_metric_drop <= retain_margin
    if not changed or not improved:
        label = "harmful" if distance_after > distance_before + min_improvement or retain_metric_drop > retain_margin else "no_effect"
    else:
        label = "effective" if retain_ok else "partially_effective"
    return {"effectiveness": label, "changed_weights": changed, "improved_reference_distance": improved, "retain_damage_ok": retain_ok}


def continuous_unlearning_objective(
    *, forget_loss: float, retrain_forget_loss: float, retain_loss: float,
    retrain_retain_loss: float, prediction_distance: float, parameter_step_norm: float,
    w_forget: float = 1.0, w_retain: float = 1.0, w_pred: float = 1.0, w_reg: float = 0.01,
) -> float:
    return float(w_forget * abs(forget_loss - retrain_forget_loss) + w_retain * abs(retain_loss - retrain_retain_loss) + w_pred * prediction_distance + w_reg * parameter_step_norm)
