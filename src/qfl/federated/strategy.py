"""Federated execution orchestration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

from qfl.common.types import FederatedResult
from qfl.federated.client import FederatedClient
from qfl.federated.metrics import evaluate_accuracy
from qfl.federated.server import FederatedServer

LOGGER = logging.getLogger(__name__)


@dataclass
class FederatedTrainingRun:
    server: FederatedServer
    clients: list[FederatedClient]
    evaluation_split: str = "validation"
    eval_cap: int | None = None
    fail_on_metric_error: bool = True

    def __post_init__(self) -> None:
        if self.evaluation_split not in {"validation", "test"}:
            raise ValueError("Evaluation split must be validation or test")

    def run(
        self,
        num_rounds: int = 1,
        initial_weights: np.ndarray | None = None,
        on_round_complete: Callable[[FederatedResult], None] | None = None,
    ) -> list[FederatedResult]:
        from tqdm import tqdm
        current_weights = self.server.initial_weights if initial_weights is None else initial_weights
        results: list[FederatedResult] = []
        rounds_iter = tqdm(range(num_rounds), desc="Rodadas Federadas", leave=False) if num_rounds > 1 else range(num_rounds)
        for round_index in rounds_iter:
            updates = [client.train(current_weights) for client in self.clients]
            result = self.server.aggregate(updates, round_index=round_index)
            current_weights = np.asarray(result.global_weights)
            self._attach_global_metrics(result, current_weights)
            results.append(result)
            if on_round_complete:
                on_round_complete(result)
        return results

    def _attach_global_metrics(self, result: FederatedResult, global_weights: np.ndarray) -> None:
        """Evaluate the aggregated global model on a capped pool of client data.

        Produces a genuine per-round learning curve (``global_accuracy`` /
        ``global_loss``) instead of only reporting the client count.
        """
        from qfl.quantum.model import QuantumClassifier

        if not self.clients:
            return
        try:
            x, y = collect_evaluation_data(self.clients, self.evaluation_split)
            if len(x) == 0:
                raise ValueError(f"Evaluation split {self.evaluation_split!r} is empty")
            if self.eval_cap and len(x) > self.eval_cap:
                rng = np.random.default_rng(0)
                idx = rng.choice(len(x), size=self.eval_cap, replace=False)
                x, y = x[idx], y[idx]
            ref = self.clients[0]
            model = QuantumClassifier(
                num_wires=ref.x_train.shape[1],
                num_layers=ref.num_layers,
                prefer_gpu=ref.prefer_gpu,
                encoding=ref.encoding,
                data_reuploads=ref.data_reuploads,
            )
            model.weights = np.asarray(global_weights, dtype=float).reshape(model.weights.shape)
            result.metrics["global_accuracy"] = evaluate_accuracy(model, x, y)
            result.metrics["global_loss"] = float(model.loss(x, y))
            from qfl.evaluation.predictive import evaluate_federated_predictions
            per_client = {}
            x_name, y_name = (("x_val", "y_val") if self.evaluation_split == "validation" else ("x_test", "y_test"))
            for client in self.clients:
                cx, cy = getattr(client, x_name), getattr(client, y_name)
                if cx is not None and len(cx):
                    per_client[client.client_id] = (cy, model.predict_proba(cx))
            metrics = evaluate_federated_predictions(per_client)
            result.metrics["micro_balanced_accuracy"] = metrics["micro"]["balanced_accuracy"]
            result.metrics["macro_balanced_accuracy"] = metrics["macro"]["balanced_accuracy"]
            result.metrics["micro_roc_auc"] = metrics["micro"]["roc_auc"]
            result.metrics["worst_client_balanced_accuracy"] = metrics["worst_client_balanced_accuracy"]
            result.metrics["metrics_valid"] = True
        except Exception:
            LOGGER.warning("Could not compute global round metrics", exc_info=True)
            result.metrics["metrics_valid"] = False
            if self.fail_on_metric_error:
                raise


def collect_evaluation_data(clients: list[FederatedClient], split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "validation":
        pairs = [(client.x_val, client.y_val) for client in clients]
    elif split == "test":
        pairs = [(client.x_test, client.y_test) for client in clients]
    else:
        raise ValueError("Evaluation split must be validation or test")
    xs = [x for x, _ in pairs if x is not None and len(x)]
    ys = [y for x, y in pairs if x is not None and y is not None and len(x)]
    if not xs:
        exemplar = clients[0].x_train if clients else np.empty((0, 0))
        return exemplar[:0], np.empty((0,), dtype=int)
    return np.concatenate(xs), np.concatenate(ys)
