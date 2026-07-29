"""Leakage-resistant membership-inference evaluation."""

from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def evaluate_membership_scores(
    calibration_member_scores: np.ndarray, calibration_nonmember_scores: np.ndarray,
    evaluation_member_scores: np.ndarray, evaluation_nonmember_scores: np.ndarray,
) -> dict[str, Any]:
    cm, cn = np.asarray(calibration_member_scores), np.asarray(calibration_nonmember_scores)
    em, en = np.asarray(evaluation_member_scores), np.asarray(evaluation_nonmember_scores)
    if min(map(len, (cm, cn, em, en))) == 0:
        raise ValueError("Calibration and evaluation member/non-member sets must be non-empty")
    calibration_labels = np.r_[np.ones(len(cm)), np.zeros(len(cn))]
    calibration_scores = np.r_[cm, cn]
    fpr, tpr, thresholds = roc_curve(calibration_labels, calibration_scores)
    threshold = float(thresholds[int(np.argmax(tpr - fpr))])
    labels = np.r_[np.ones(len(em)), np.zeros(len(en))]; scores = np.r_[em, en]
    pred = scores >= threshold
    tp = np.mean(pred[:len(em)]); fp = np.mean(pred[len(em):])
    efpr, etpr, _ = roc_curve(labels, scores)
    at = lambda target: float(etpr[max(0, np.searchsorted(efpr, target, side="right") - 1)])
    return {"roc_auc": float(roc_auc_score(labels, scores)), "advantage": float(tp - fp), "threshold_from_validation": threshold, "tpr_at_fpr_1pct": at(0.01), "tpr_at_fpr_10pct": at(0.10), "n_members": len(em), "n_nonmembers": len(en)}
