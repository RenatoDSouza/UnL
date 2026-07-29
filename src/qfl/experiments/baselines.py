"""Classical comparators fitted on the same federated client splits."""

from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from qfl.evaluation.predictive import evaluate_federated_predictions


def evaluate_classical_baselines(clients, split: str = "validation", seed: int = 42) -> dict[str, Any]:
    if split not in {"validation", "test"}: raise ValueError("split must be validation or test")
    x_train = np.concatenate([c.x_train for c in clients]); y_train = np.concatenate([c.y_train for c in clients])
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "mlp": MLPClassifier(hidden_layer_sizes=(8,), max_iter=500, random_state=seed),
    }
    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        data = {}
        for c in clients:
            x, y = (c.x_val, c.y_val) if split == "validation" else (c.x_test, c.y_test)
            if x is not None and len(x): data[c.client_id] = (y, model.predict_proba(x))
        metrics = evaluate_federated_predictions(data)
        metrics["num_parameters"] = int(sum(np.size(v) for key in ("coef_", "intercept_", "coefs_", "intercepts_") for v in ([getattr(model, key)] if hasattr(model, key) and not isinstance(getattr(model, key), list) else getattr(model, key, []))))
        results[name] = metrics
    return results
