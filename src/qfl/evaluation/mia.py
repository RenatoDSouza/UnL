"""Membership Inference Attack (MIA) evaluation with multiple attack variants."""

from __future__ import annotations

from typing import Any

import numpy as np

from qfl.quantum.model import QuantumClassifier


def per_sample_loss(model: QuantumClassifier, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(0, dtype=float)
    probs = np.asarray(model.predict_proba(x))[:, 1]
    return (probs - y.astype(float)) ** 2


def per_sample_probabilities(model: QuantumClassifier, x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.empty((0, 2), dtype=float)
    return np.asarray(model.predict_proba(x), dtype=float)


def compute_tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = int(np.clip(idx, 0, len(tpr) - 1))
    return float(tpr[idx])


def compute_attack_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2 or len(scores) == 0:
        return {
            "auc": 0.5,
            "balanced_accuracy": 0.5,
            "accuracy": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tpr_at_1_fpr": 0.0,
            "tpr_at_5_fpr": 0.0,
        }
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    try:
        auc = float(roc_auc_score(labels, scores))
    except Exception:
        auc = 0.5

    # Optimal threshold for classification metrics
    median_thresh = float(np.median(scores))
    preds = (scores >= median_thresh).astype(int)

    acc = float(accuracy_score(labels, preds))
    b_acc = float(balanced_accuracy_score(labels, preds))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec = float(recall_score(labels, preds, zero_division=0))
    f1 = float(f1_score(labels, preds, zero_division=0))
    tpr1 = compute_tpr_at_fpr(labels, scores, 0.01)
    tpr5 = compute_tpr_at_fpr(labels, scores, 0.05)

    return {
        "auc": auc,
        "balanced_accuracy": b_acc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tpr_at_1_fpr": tpr1,
        "tpr_at_5_fpr": tpr5,
    }


def evaluate_multiple_mias(
    model: QuantumClassifier,
    x_members: np.ndarray,
    y_members: np.ndarray,
    x_nonmembers: np.ndarray,
    y_nonmembers: np.ndarray,
    train_classifier: bool = True,
) -> dict[str, dict[str, float]]:
    empty_metrics = compute_attack_metrics(np.array([]), np.array([]))
    if len(x_members) == 0 or len(x_nonmembers) == 0:
        return {
            "loss_attack": empty_metrics,
            "confidence_attack": empty_metrics,
            "entropy_attack": empty_metrics,
            "margin_attack": empty_metrics,
            "learned_attack": empty_metrics,
        }

    probs_m = per_sample_probabilities(model, x_members)
    probs_n = per_sample_probabilities(model, x_nonmembers)
    loss_m = per_sample_loss(model, x_members, y_members)
    loss_n = per_sample_loss(model, x_nonmembers, y_nonmembers)

    labels = np.concatenate([np.ones(len(x_members)), np.zeros(len(x_nonmembers))])

    # 1. Loss Attack: Score = -loss
    scores_loss = np.concatenate([-loss_m, -loss_n])
    res_loss = compute_attack_metrics(labels, scores_loss)

    # 2. Confidence Attack: Score = probability of true label
    conf_m = probs_m[np.arange(len(y_members)), y_members.astype(int)]
    conf_n = probs_n[np.arange(len(y_nonmembers)), y_nonmembers.astype(int)]
    scores_conf = np.concatenate([conf_m, conf_n])
    res_conf = compute_attack_metrics(labels, scores_conf)

    # 3. Entropy Attack: Score = -entropy
    eps = 1e-12
    ent_m = -np.sum(probs_m * np.log(probs_m + eps), axis=1)
    ent_n = -np.sum(probs_n * np.log(probs_n + eps), axis=1)
    scores_ent = np.concatenate([-ent_m, -ent_n])
    res_ent = compute_attack_metrics(labels, scores_ent)

    # 4. Margin Attack: Score = abs(p - 0.5)
    margin_m = np.abs(probs_m[:, 1] - 0.5)
    margin_n = np.abs(probs_n[:, 1] - 0.5)
    scores_margin = np.concatenate([margin_m, margin_n])
    res_margin = compute_attack_metrics(labels, scores_margin)

    # 5. Learned Attack: Logistic Regression on features (loss, conf, ent, margin)
    res_learned = empty_metrics
    if train_classifier and len(x_members) >= 4 and len(x_nonmembers) >= 4:
        feat_m = np.column_stack([loss_m, conf_m, ent_m, margin_m])
        feat_n = np.column_stack([loss_n, conf_n, ent_n, margin_n])
        X = np.vstack([feat_m, feat_n])
        y = labels

        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=min(3, min(len(x_members), len(x_nonmembers))), shuffle=True, random_state=0)
        oof_scores = np.zeros(len(y), dtype=float)
        try:
            for train_idx, val_idx in skf.split(X, y):
                clf = LogisticRegression(max_iter=200, random_state=0)
                clf.fit(X[train_idx], y[train_idx])
                oof_scores[val_idx] = clf.predict_proba(X[val_idx])[:, 1]
            res_learned = compute_attack_metrics(labels, oof_scores)
        except Exception:
            res_learned = res_loss

    return {
        "loss_attack": res_loss,
        "confidence_attack": res_conf,
        "entropy_attack": res_ent,
        "margin_attack": res_margin,
        "learned_attack": res_learned,
    }
