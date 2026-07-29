"""Hybrid SHAP + QFI unlearning for quantum federated models.

Method summary (the paper's contribution)
------------------------------------------
1. **Shapley attribution.** Treat the variational parameter blocks (one per
   qubit wire) as cooperative players and estimate, by Monte-Carlo sampling of
   coalitions, how much each block contributes to *fitting the forget set*.
   These are genuine Shapley values, not a one-shot ablation.
2. **SHAP mask.** Select the highest-attributed blocks -- the parameters most
   responsible for memorising the client to be forgotten.
3. **QFI-preconditioned ascent.** Perform natural-gradient *ascent* on the
   forget-set loss, restricted to the masked parameters and pre-conditioned by
   the pure-state QFIM. Each candidate is compared to a retrain-without-client
   reference computed before unlearning; backtracking and rollback preserve the
   best observed checkpoint.

Evaluation reports forget/retain accuracy and loss, membership-inference AUC
(members = forget-set, non-members = held-out), and the QFI trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from qfl.federated.metrics import evaluate_accuracy
from qfl.federated.mia import membership_inference_auc
from qfl.quantum.model import QuantumClassifier


@dataclass
class UnlearningIterationLog:
    iteration: int
    current_objective: float
    candidate_objective: float | None
    forget_distance: float
    forget_accuracy: float
    retain_accuracy: float
    forget_loss: float
    retain_loss: float
    gradient_norm: float
    masked_gradient_norm: float
    direction_norm: float
    initial_step_size: float
    accepted_step_size: float | None
    backtracking_trials: int
    mask_density: float
    selected_parameters: int
    qfi_condition_number: float | None
    accepted: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class UnlearningReport:
    qfi_trace_before: float
    qfi_trace_after: float
    forget_accuracy_before: float
    forget_accuracy_after: float
    forget_loss_before: float
    forget_loss_after: float
    retain_accuracy_before: float
    retain_accuracy_after: float
    retain_loss_before: float
    retain_loss_after: float
    mia_auc_before: float
    mia_auc_after: float
    retrain_forget_accuracy: float
    retrain_retain_accuracy: float
    unlearning_steps: int
    shap_drop_mean: float
    qfi_condition_number: float | None
    accepted_step_sizes: tuple[float, ...]
    stop_reason: str = "completed"
    iteration_logs: tuple[dict[str, Any], ...] = ()
    qfi_diagnostics: dict[str, float] = field(default_factory=dict)
    shap_diagnostics: dict[str, float] = field(default_factory=dict)


def compute_unlearning_objective(
    forget_accuracy: float,
    retain_accuracy: float,
    retain_loss: float,
    retrain_forget_accuracy: float,
    retrain_retain_accuracy: float,
    retain_loss_before: float,
    forget_weight: float = 1.0,
    retain_accuracy_weight: float = 2.0,
    retain_loss_weight: float = 0.5,
    eps: float = 1e-12,
) -> tuple[float, dict[str, float]]:
    forget_distance = abs(forget_accuracy - retrain_forget_accuracy)
    retain_accuracy_drop = max(0.0, retrain_retain_accuracy - retain_accuracy)
    normalized_retain_loss_increase = max(
        0.0,
        (retain_loss - retain_loss_before) / (abs(retain_loss_before) + eps),
    )
    objective = (
        forget_weight * forget_distance
        + retain_accuracy_weight * retain_accuracy_drop
        + retain_loss_weight * normalized_retain_loss_increase
    )
    components = {
        "forget_distance": forget_distance,
        "retain_accuracy_drop": retain_accuracy_drop,
        "normalized_retain_loss_increase": normalized_retain_loss_increase,
    }
    return float(objective), components


def summarize_shap_mask(
    shap_values: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    if shap_values.size == 0:
        return {
            "shap_min": 0.0,
            "shap_max": 0.0,
            "shap_mean": 0.0,
            "shap_std": 0.0,
            "shap_threshold": 0.0,
            "mask_density": 0.0,
            "selected_parameters": 0,
            "total_parameters": 0,
        }
    return {
        "shap_min": float(np.min(shap_values)),
        "shap_max": float(np.max(shap_values)),
        "shap_mean": float(np.mean(shap_values)),
        "shap_std": float(np.std(shap_values)),
        "shap_threshold": float(threshold),
        "mask_density": float(np.mean(mask)),
        "selected_parameters": int(np.sum(mask)),
        "total_parameters": int(mask.size),
    }


class HybridSHAPQFIUnlearner:
    def __init__(self, model: QuantumClassifier):
        self.model = model

    # ------------------------------------------------------------------ utils
    def _flatten(self, weights=None) -> np.ndarray:
        values = self.model.weights if weights is None else weights
        return np.asarray(values, dtype=float).reshape(-1)

    def _assign_weights(self, flat_weights: np.ndarray) -> None:
        self.model.weights = pnp.array(flat_weights.reshape(self.model.weights.shape), requires_grad=True)

    def wire_parameter_groups(self) -> list[np.ndarray]:
        """Group flattened parameters by qubit wire."""
        num_layers, num_wires, rot = self.model.weights.shape
        groups: list[list[int]] = [[] for _ in range(num_wires)]
        for layer in range(num_layers):
            for wire in range(num_wires):
                base = layer * num_wires * rot + wire * rot
                groups[wire].extend(range(base, base + rot))
        return [np.array(g, dtype=int) for g in groups]

    # -------------------------------------------------------------- attribution
    def shapley_attribution(
        self,
        x_ref: np.ndarray,
        y_ref: np.ndarray,
        groups: list[np.ndarray] | None = None,
        num_permutations: int = 16,
        seed: int = 0,
    ) -> np.ndarray:
        base = self._flatten()
        if len(x_ref) == 0:
            return np.zeros(base.size, dtype=float)
        groups = groups or self.wire_parameter_groups()
        rng = np.random.default_rng(seed)

        def value(active: np.ndarray) -> float:
            self._assign_weights(base * active)
            return -float(self.model.loss(x_ref, y_ref))

        phi_group = np.zeros(len(groups), dtype=float)
        for _ in range(max(1, num_permutations)):
            active = np.zeros(base.size, dtype=float)
            prev_v = value(active)
            for g in rng.permutation(len(groups)):
                active[groups[g]] = 1.0
                v = value(active)
                phi_group[g] += v - prev_v
                prev_v = v
        phi_group /= max(1, num_permutations)

        self._assign_weights(base)
        attributions = np.zeros(base.size, dtype=float)
        for g, group in enumerate(groups):
            attributions[group] = phi_group[g]
        return attributions

    def shap_mask(self, shap_values: np.ndarray, threshold_quantile: float = 0.5) -> tuple[np.ndarray, float]:
        if shap_values.size == 0:
            return shap_values, 0.0
        threshold = float(np.quantile(shap_values, threshold_quantile))
        mask = (shap_values >= threshold).astype(float)
        return mask, threshold

    # --------------------------------------------------------------- unlearning
    def _qfi_inverse(
        self,
        x_forget: np.ndarray,
        damping: float = 1e-3,
    ) -> tuple[np.ndarray, dict[str, float]]:
        qfi = np.asarray(self.model.qfi_matrix(x_forget), dtype=float)
        symmetry_error = float(np.linalg.norm(qfi - qfi.T, ord="fro"))
        qfi = (qfi + qfi.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(qfi)

        if not np.isfinite(eigenvalues).all():
            raise ValueError("QFI contains non-finite eigenvalues")

        if len(eigenvalues) > 0 and eigenvalues[0] < -1e-8:
            raise ValueError("QFI is not positive semidefinite")

        clipped_mask = eigenvalues < damping
        clipped = np.maximum(eigenvalues, damping)
        inverse = (eigenvectors / clipped) @ eigenvectors.T

        sum_e = np.sum(eigenvalues)
        sum_sq = np.sum(np.square(eigenvalues))
        effective_rank = float(np.square(sum_e) / (sum_sq + 1e-12))

        diagnostics = {
            "qfi_trace": float(np.trace(qfi)),
            "qfi_symmetry_error": symmetry_error,
            "qfi_psd_tolerance": 1e-8,
            "qfi_damping": float(damping),
            "qfi_condition_number": float(clipped[-1] / clipped[0]) if len(clipped) else 1.0,
            "qfi_raw_condition_number": float(eigenvalues[-1] / eigenvalues[0]) if len(eigenvalues) and eigenvalues[0] > 0 else float("inf"),
            "qfi_min_eigenvalue": float(eigenvalues[0]) if len(eigenvalues) else 0.0,
            "qfi_max_eigenvalue": float(eigenvalues[-1]) if len(eigenvalues) else 0.0,
            "qfi_mean_eigenvalue": float(np.mean(eigenvalues)) if len(eigenvalues) else 0.0,
            "qfi_median_eigenvalue": float(np.median(eigenvalues)) if len(eigenvalues) else 0.0,
            "qfi_rank": int(np.linalg.matrix_rank(qfi)),
            "qfi_effective_rank": effective_rank,
            "clipped_eigenvalues": int(np.sum(clipped_mask)),
            "clipped_eigenvalue_fraction": float(np.mean(clipped_mask)) if len(clipped_mask) else 0.0,
            "negative_eigenvalue_fraction": float(np.mean(eigenvalues < -1e-8)) if len(eigenvalues) else 0.0,
        }

        return inverse, diagnostics

    def ascent(
        self,
        x_forget: np.ndarray,
        y_forget: np.ndarray,
        x_retain: np.ndarray,
        y_retain: np.ndarray,
        mask: np.ndarray,
        use_qfi: bool,
        retrain_forget_accuracy: float,
        retrain_retain_accuracy: float,
        retain_loss_before: float,
        retrain_model: QuantumClassifier | None = None,
        lr: float = 0.4,
        max_steps: int = 12,
        damping: float = 1e-3,
        target_tolerance: float = 0.02,
        max_retain_accuracy_drop: float = 0.02,
        forget_weight: float = 1.0,
        retain_accuracy_weight: float = 2.0,
        retain_loss_weight: float = 0.5,
        reduction_factor: float = 0.5,
        max_trials: int = 8,
        minimum_step_size: float = 1e-5,
        absolute_acceptance_tolerance: float = 1e-8,
        relative_acceptance_tolerance: float = 1e-4,
        plateau_tolerance: float = 1e-5,
    ) -> tuple[int, float | None, tuple[float, ...], tuple[UnlearningIterationLog, ...], str, dict[str, float]]:
        if len(x_forget) == 0 or len(y_forget) == 0:
            return 0, None, (), (), "no_gradient", {}

        def loss_fn(flat_weights):
            self.model.weights = flat_weights.reshape(self.model.weights.shape)
            return self.model.loss(x_forget, y_forget)

        qfi_inv = None
        qfi_diagnostics: dict[str, float] = {}
        if use_qfi:
            try:
                qfi_inv, qfi_diagnostics = self._qfi_inverse(x_forget, damping)
            except Exception as e:
                return 0, None, (), (), "invalid_qfi", {"error": str(e)}

        initial_flat = self._flatten().copy()
        def eval_objective() -> tuple[float, float, float, float, float, float]:
            cur_forget_acc = evaluate_accuracy(self.model, x_forget, y_forget)
            cur_retain_acc = evaluate_accuracy(self.model, x_retain, y_retain)
            cur_forget_loss = float(self.model.loss(x_forget, y_forget))
            cur_retain_loss = float(self.model.loss(x_retain, y_retain))
            if retrain_model is not None:
                from qfl.evaluation.unlearning import continuous_unlearning_objective, functional_prediction_distance
                audit_x = np.concatenate([x_forget, x_retain], axis=0)
                pred_distance = functional_prediction_distance(self.model, retrain_model, audit_x)
                retrain_forget_loss = float(retrain_model.loss(x_forget, y_forget))
                retrain_retain_loss = float(retrain_model.loss(x_retain, y_retain))
                obj = continuous_unlearning_objective(
                    forget_loss=cur_forget_loss, retrain_forget_loss=retrain_forget_loss,
                    retain_loss=cur_retain_loss, retrain_retain_loss=retrain_retain_loss,
                    prediction_distance=pred_distance,
                    parameter_step_norm=float(np.linalg.norm(self._flatten() - initial_flat)),
                    w_forget=forget_weight, w_retain=retain_accuracy_weight,
                    w_pred=1.0, w_reg=retain_loss_weight,
                )
                reference_distance = pred_distance
            else:
                obj, _ = compute_unlearning_objective(
                    cur_forget_acc, cur_retain_acc, cur_retain_loss,
                    retrain_forget_accuracy, retrain_retain_accuracy, retain_loss_before,
                    forget_weight=forget_weight, retain_accuracy_weight=retain_accuracy_weight,
                    retain_loss_weight=retain_loss_weight,
                )
                reference_distance = abs(cur_forget_acc - retrain_forget_accuracy)
            return obj, reference_distance, cur_forget_acc, cur_retain_acc, cur_forget_loss, cur_retain_loss

        weights = pnp.array(self._flatten(), requires_grad=True)
        best_weights = np.asarray(weights, dtype=float).copy()
        best_objective, forget_distance, cur_forget_acc, cur_retain_acc, cur_forget_loss, cur_retain_loss = eval_objective()
        retain_acc_before = cur_retain_acc
        minimum_retain_accuracy = retain_acc_before - max_retain_accuracy_drop

        steps = 0
        accepted_sizes: list[float] = []
        iteration_logs: list[UnlearningIterationLog] = []
        stop_reason = "max_steps_reached"

        mask_density = float(np.mean(mask))
        selected_parameters = int(np.sum(mask))

        for iteration in range(1, max_steps + 1):
            grad = np.asarray(qml.grad(loss_fn)(weights))
            grad_norm = float(np.linalg.norm(grad))
            masked_grad = grad * mask
            masked_grad_norm = float(np.linalg.norm(masked_grad))

            if not masked_grad.any() or masked_grad_norm < 1e-12:
                stop_reason = "no_gradient"
                break

            direction = qfi_inv @ masked_grad if qfi_inv is not None else masked_grad
            direction = direction * mask
            direction_norm = float(np.linalg.norm(direction))

            accepted = False
            step_size = lr
            accepted_step: float | None = None
            candidate_obj: float | None = None
            rejection_reason: str | None = None
            trials_count = 0

            for trial in range(max_trials):
                trials_count += 1
                if step_size < minimum_step_size:
                    rejection_reason = "minimum_step_size_reached"
                    break

                candidate = np.asarray(weights, dtype=float) + step_size * direction
                self._assign_weights(candidate)
                cand_obj, cand_dist, cand_f_acc, cand_r_acc, cand_f_loss, cand_r_loss = eval_objective()
                candidate_obj = cand_obj

                retain_safe = cand_r_acc >= minimum_retain_accuracy
                if not retain_safe:
                    rejection_reason = "retain_constraint_violated"
                    step_size *= reduction_factor
                    continue

                improvement = best_objective - cand_obj
                required_improvement = max(
                    absolute_acceptance_tolerance,
                    relative_acceptance_tolerance * abs(best_objective),
                )
                objective_improved = improvement >= required_improvement
                forget_improved = cand_dist < forget_distance
                objective_not_worse = cand_obj <= best_objective + plateau_tolerance

                if objective_improved or (forget_improved and objective_not_worse):
                    weights = pnp.array(candidate, requires_grad=True)
                    best_weights = candidate.copy()
                    best_objective = cand_obj
                    forget_distance = cand_dist
                    cur_forget_acc = cand_f_acc
                    cur_retain_acc = cand_r_acc
                    cur_forget_loss = cand_f_loss
                    cur_retain_loss = cand_r_loss
                    accepted_step = step_size
                    accepted_sizes.append(step_size)
                    steps += 1
                    accepted = True
                    rejection_reason = None
                    break

                rejection_reason = "objective_did_not_improve"
                step_size *= reduction_factor

            log_entry = UnlearningIterationLog(
                iteration=iteration,
                current_objective=best_objective,
                candidate_objective=candidate_obj,
                forget_distance=forget_distance,
                forget_accuracy=cur_forget_acc,
                retain_accuracy=cur_retain_acc,
                forget_loss=cur_forget_loss,
                retain_loss=cur_retain_loss,
                gradient_norm=grad_norm,
                masked_gradient_norm=masked_grad_norm,
                direction_norm=direction_norm,
                initial_step_size=lr,
                accepted_step_size=accepted_step,
                backtracking_trials=trials_count,
                mask_density=mask_density,
                selected_parameters=selected_parameters,
                qfi_condition_number=qfi_diagnostics.get("qfi_condition_number"),
                accepted=accepted,
                rejection_reason=rejection_reason if not accepted else None,
            )
            iteration_logs.append(log_entry)

            if not accepted:
                stop_reason = rejection_reason if rejection_reason else "no_acceptable_step"
                break

            if forget_distance <= target_tolerance:
                stop_reason = "target_tolerance_reached"
                break

        self._assign_weights(best_weights)
        qfi_cond = qfi_diagnostics.get("qfi_condition_number")
        return steps, qfi_cond, tuple(accepted_sizes), tuple(iteration_logs), stop_reason, qfi_diagnostics

    # --------------------------------------------------------------------- run
    def run(
        self,
        x_forget: np.ndarray,
        y_forget: np.ndarray,
        x_retain: np.ndarray,
        y_retain: np.ndarray,
        x_forget_eval: np.ndarray | None = None,
        y_forget_eval: np.ndarray | None = None,
        num_shap_permutations: int = 16,
        mask_quantile: float = 0.5,
        lr: float = 0.4,
        max_steps: int = 12,
        damping: float = 1e-3,
        mode: str = "shap_qfi",
        seed: int = 0,
        retrain_forget_accuracy: float | None = None,
        retrain_retain_accuracy: float | None = None,
        max_retain_accuracy_drop: float = 0.02,
        forget_weight: float = 1.0,
        retain_accuracy_weight: float = 2.0,
        retain_loss_weight: float = 0.5,
        retrain_model: QuantumClassifier | None = None,
    ) -> tuple[UnlearningReport, dict[str, np.ndarray]]:
        x_forget_eval = np.empty((0, self.model.num_wires)) if x_forget_eval is None else x_forget_eval
        y_forget_eval = np.empty((0,)) if y_forget_eval is None else y_forget_eval

        def _loss(x, y):
            return float(self.model.loss(x, y)) if len(x) else 0.0

        def _mia():
            return membership_inference_auc(self.model, x_forget, y_forget, x_forget_eval, y_forget_eval)

        qfi_trace_before = self.model.qfi_trace(x_forget if len(x_forget) else x_retain[:1])
        forget_accuracy_before = evaluate_accuracy(self.model, x_forget, y_forget)
        retain_accuracy_before = evaluate_accuracy(self.model, x_retain, y_retain)
        forget_loss_before = _loss(x_forget, y_forget)
        retain_loss_before = _loss(x_retain, y_retain)
        mia_before = _mia()

        shap_before = self.shapley_attribution(x_forget, y_forget, num_permutations=num_shap_permutations, seed=seed)

        if len(x_forget) == 0 or len(y_forget) == 0:
            mode = "no_unlearning"
        if mode != "no_unlearning" and (retrain_forget_accuracy is None or retrain_retain_accuracy is None):
            raise ValueError("Mutating unlearning requires retrain_forget_accuracy and retrain_retain_accuracy")
        reference_forget = forget_accuracy_before if retrain_forget_accuracy is None else retrain_forget_accuracy
        reference_retain = retain_accuracy_before if retrain_retain_accuracy is None else retrain_retain_accuracy

        steps = 0
        qfi_condition = None
        accepted_step_sizes: tuple[float, ...] = ()
        iteration_logs: tuple[UnlearningIterationLog, ...] = ()
        stop_reason = "completed"
        qfi_diag: dict[str, float] = {}
        shap_diag: dict[str, float] = {}

        if mode == "no_unlearning":
            mask = np.zeros_like(shap_before)
            threshold = 0.0
            shap_diag = summarize_shap_mask(shap_before, mask, threshold)
        elif mode == "qfi_only":
            mask = np.ones_like(shap_before)
            threshold = 0.0
            shap_diag = summarize_shap_mask(shap_before, mask, threshold)
            steps, qfi_condition, accepted_step_sizes, iteration_logs, stop_reason, qfi_diag = self.ascent(
                x_forget, y_forget, x_retain, y_retain, mask, True, reference_forget, reference_retain,
                retain_loss_before, retrain_model, lr, max_steps, damping=damping, max_retain_accuracy_drop=max_retain_accuracy_drop,
                forget_weight=forget_weight, retain_accuracy_weight=retain_accuracy_weight, retain_loss_weight=retain_loss_weight
            )
        elif mode == "shap_only":
            mask, threshold = self.shap_mask(shap_before, threshold_quantile=mask_quantile)
            shap_diag = summarize_shap_mask(shap_before, mask, threshold)
            steps, qfi_condition, accepted_step_sizes, iteration_logs, stop_reason, qfi_diag = self.ascent(
                x_forget, y_forget, x_retain, y_retain, mask, False, reference_forget, reference_retain,
                retain_loss_before, retrain_model, lr, max_steps, damping=damping, max_retain_accuracy_drop=max_retain_accuracy_drop,
                forget_weight=forget_weight, retain_accuracy_weight=retain_accuracy_weight, retain_loss_weight=retain_loss_weight
            )
        elif mode == "shap_qfi":
            mask, threshold = self.shap_mask(shap_before, threshold_quantile=mask_quantile)
            shap_diag = summarize_shap_mask(shap_before, mask, threshold)
            steps, qfi_condition, accepted_step_sizes, iteration_logs, stop_reason, qfi_diag = self.ascent(
                x_forget, y_forget, x_retain, y_retain, mask, True, reference_forget, reference_retain,
                retain_loss_before, retrain_model, lr, max_steps, damping=damping, max_retain_accuracy_drop=max_retain_accuracy_drop,
                forget_weight=forget_weight, retain_accuracy_weight=retain_accuracy_weight, retain_loss_weight=retain_loss_weight
            )
        else:
            raise ValueError(f"Unknown unlearning mode: {mode}")

        qfi_trace_after = self.model.qfi_trace(x_forget if len(x_forget) else x_retain[:1])
        forget_accuracy_after = evaluate_accuracy(self.model, x_forget, y_forget)
        retain_accuracy_after = evaluate_accuracy(self.model, x_retain, y_retain)
        forget_loss_after = _loss(x_forget, y_forget)
        retain_loss_after = _loss(x_retain, y_retain)
        mia_after = _mia()
        shap_after = self.shapley_attribution(x_forget, y_forget, num_permutations=num_shap_permutations, seed=seed)

        report = UnlearningReport(
            qfi_trace_before=qfi_trace_before,
            qfi_trace_after=qfi_trace_after,
            forget_accuracy_before=forget_accuracy_before,
            forget_accuracy_after=forget_accuracy_after,
            forget_loss_before=forget_loss_before,
            forget_loss_after=forget_loss_after,
            retain_accuracy_before=retain_accuracy_before,
            retain_accuracy_after=retain_accuracy_after,
            retain_loss_before=retain_loss_before,
            retain_loss_after=retain_loss_after,
            mia_auc_before=mia_before,
            mia_auc_after=mia_after,
            retrain_forget_accuracy=reference_forget,
            retrain_retain_accuracy=reference_retain,
            unlearning_steps=steps,
            shap_drop_mean=float(np.mean(np.abs(shap_before) - np.abs(shap_after))) if shap_before.size else 0.0,
            qfi_condition_number=qfi_condition,
            accepted_step_sizes=accepted_step_sizes,
            stop_reason=stop_reason,
            iteration_logs=tuple([dict(log.__dict__) for log in iteration_logs]),
            qfi_diagnostics=qfi_diag,
            shap_diagnostics=shap_diag,
        )
        return report, {"shap_before": shap_before, "shap_after": shap_after, "mask": mask}
