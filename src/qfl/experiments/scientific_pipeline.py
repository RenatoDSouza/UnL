"""Single-entry, resumable scientific pipeline for the QFL V3 protocol."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from qfl.evaluation.statistics import summarize_samples
from qfl.experiments.baselines import evaluate_classical_baselines
from qfl.experiments.grid_search import (
    aggregate_candidate, candidate_id_for, configuration_hash, expand_grid,
    rank_candidates, select_best_candidate, write_grid_outputs,
)
from qfl.experiments.pipeline import _build_clients, _build_model_from_weights, _run_unlearning_baselines, _split_clients
from qfl.experiments.schemas import CandidateConfig, TrialResult
from qfl.federated.strategy import FederatedTrainingRun
from qfl.quantum.model import QuantumClassifier
from qfl.utils.provenance import atomic_write_json, collect_provenance
from qfl.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


class ScientificPipeline:
    """Execute screening -> refinement -> confirmation -> unlearning."""

    def __init__(
        self, config: dict[str, Any], config_path: str | Path, *,
        output_root: str | Path = "resultados", run_id: str | None = None,
        resume: bool = True, dry_run: bool = False, smoke: bool = False,
        force_cpu: bool = False,
    ) -> None:
        self.config = config
        self.config_path = Path(config_path)
        self.config_hash = configuration_hash(config)
        self.run_id = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{self.config_hash[:8]}"
        self.root = Path(output_root) / self.run_id
        self.resume, self.dry_run, self.smoke = resume, dry_run, smoke
        self.prefer_gpu = False if force_cpu else bool(config.get("device", {}).get("prefer_gpu", True))
        self.data_seed = int(config["seeds"]["data_split"])
        self.root.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict[str, Any]:
        manifest = self._start_manifest()
        if self.dry_run:
            manifest.update(status="planned", plan=self._execution_plan(), test_accessed=False)
            atomic_write_json(self.root / "manifest.json", manifest)
            return manifest
        self._preflight()
        try:
            screening = self._run_search("screening", expand_grid(self.config["screening"]), self._seeds("screening"), "validation")
            refinement_candidates = self._refinement_candidates(screening["ranking"])
            refinement = self._run_search("refinement", refinement_candidates, self._seeds("refinement"), "validation")
            best = select_best_candidate(refinement["ranking"])
            atomic_write_json(self.root / "best_config.json", {
                "candidate": best, "config_hash": self.config_hash,
                "selected_on": "validation", "test_accessed_during_selection": False,
                "provenance": collect_provenance(config_path=self.config_path, seeds=self.config["seeds"], status="completed"),
            })
            confirmation = self._run_confirmation(self._candidate_from_row(best))
            summary = self._final_summary(screening, refinement, best, confirmation)
            manifest.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(), summary_file="summary.json")
            atomic_write_json(self.root / "summary.json", summary)
            atomic_write_json(self.root / "manifest.json", manifest)
            return summary
        except Exception as exc:
            manifest.update(status="failed", failure_reason=str(exc), traceback=traceback.format_exc(), completed_at_utc=datetime.now(timezone.utc).isoformat())
            atomic_write_json(self.root / "manifest.json", manifest)
            raise

    def _start_manifest(self) -> dict[str, Any]:
        existing = self.root / "manifest.json"
        if existing.exists():
            saved = json.loads(existing.read_text(encoding="utf-8"))
            if saved.get("config_hash") != self.config_hash:
                raise ValueError("run_id already exists with a different configuration hash")
        manifest = {
            "run_id": self.run_id, "status": "running", "config_hash": self.config_hash,
            "config_path": str(self.config_path), "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "resume": self.resume, "smoke": self.smoke, "device_requested": "gpu" if self.prefer_gpu else "cpu",
            "provenance": collect_provenance(config_path=self.config_path, seeds=self.config["seeds"], status="running"),
        }
        atomic_write_json(self.root / "manifest.json", manifest)
        atomic_write_json(self.root / "config_snapshot.json", self.config, refuse_mismatch=True)
        return manifest

    def _preflight(self) -> None:
        dataset = Path(self.config.get("dataset", {}).get("cache_path", "data/femnist_digits_0_1.npz"))
        if not dataset.exists():
            raise FileNotFoundError(f"Dataset cache not found: {dataset}")
        # Fail before a multi-hour run if the requested PennyLane device is unavailable.
        QuantumClassifier(num_wires=2, num_layers=1, prefer_gpu=self.prefer_gpu, encoding="angle")

    def _execution_plan(self) -> dict[str, Any]:
        screening = expand_grid(self.config["screening"])
        return {
            "screening_candidates": len(screening),
            "screening_trials": len(screening) * len(self._seeds("screening")),
            "refinement_top_k": int(self.config["refinement"].get("top_k", 3)),
            "confirmation_trials": len(self._seeds("confirmatory")),
            "unlearning_methods": self.config["unlearning"]["methods"],
        }

    def _seeds(self, phase: str) -> list[int]:
        values = list(self.config["seeds"][phase])
        return values[:1] if self.smoke else [int(value) for value in values]

    def _run_search(self, phase: str, candidates: list[CandidateConfig], seeds: list[int], split: str) -> dict[str, Any]:
        if self.smoke:
            candidates = candidates[: min(3, len(candidates))]
        phase_root = self.root / phase; trial_root = phase_root / "trials"; trial_root.mkdir(parents=True, exist_ok=True)
        trials: list[TrialResult] = []
        total = len(candidates) * len(seeds); completed = 0; durations = []
        for candidate in candidates:
            for seed in seeds:
                path = trial_root / f"{candidate.candidate_id}__seed={seed}.json"
                trial_hash = configuration_hash({"pipeline": self.config_hash, "candidate": asdict(candidate), "seed": seed, "split": split})
                trial = self._load_trial(path, trial_hash)
                if trial is None:
                    trial = self._training_trial(candidate, seed, split, trial_hash)
                    atomic_write_json(path, trial.as_dict())
                trials.append(trial); completed += 1; durations.append(trial.duration_seconds)
                self._write_progress(phase, completed, total, durations, trial)
        output = write_grid_outputs(
            phase_root, candidates, trials,
            primary_metric=self.config["selection"]["primary_metric"], rule=self.config["selection"]["rule"],
            num_wires=int(self.config["screening"].get("fixed", {}).get("n_features", 8)),
        )
        if not output["ranking"]:
            raise RuntimeError(f"No valid candidates in {phase}")
        return output

    def _load_trial(self, path: Path, expected_hash: str) -> TrialResult | None:
        if not self.resume or not path.exists(): return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("config_hash") != expected_hash or not payload.get("metrics_valid"): return None
            return TrialResult(**payload)
        except (OSError, ValueError, TypeError):
            return None

    def _training_trial(self, candidate: CandidateConfig, seed: int, split: str, trial_hash: str) -> TrialResult:
        start = time.perf_counter()
        try:
            _, clients, server = self._build(candidate, seed)
            executed_rounds = 1 if self.smoke else candidate.num_rounds
            rounds = FederatedTrainingRun(server, clients, evaluation_split=split, fail_on_metric_error=True).run(executed_rounds)
            metrics = dict(rounds[-1].metrics); metrics.pop("metrics_valid", None)
            status = "completed" if metrics and np.isfinite([v for v in metrics.values() if isinstance(v, (int, float))]).all() else "failed"
            per_client = self._per_client_metrics(clients, rounds[-1].global_weights, candidate, split)
            return TrialResult(
                candidate.candidate_id, seed, status, metrics, per_client,
                [{"round": result.round_index + 1, **result.metrics} for result in rounds],
                time.perf_counter() - start, self._estimated_circuit_evaluations(candidate, clients), self._peak_memory_mb(),
                status == "completed", None if status == "completed" else "non_finite_or_missing_metrics", trial_hash,
            )
        except Exception as exc:
            return TrialResult(candidate.candidate_id, seed, "failed", {}, {}, [], time.perf_counter() - start, None, self._peak_memory_mb(), False, f"{type(exc).__name__}: {exc}", trial_hash)

    def _build(self, candidate: CandidateConfig, initialization_seed: int):
        set_seed(initialization_seed)
        fixed = self.config["screening"].get("fixed", {})
        maximum = int(fixed.get("max_samples_per_client", 120))
        if self.smoke: maximum = min(maximum, int(self.config.get("smoke", {}).get("max_samples_per_client", 12)))
        return _build_clients(
            num_clients=int(fixed.get("num_clients", 5)), prefer_gpu=self.prefer_gpu,
            encoding=candidate.encoding, data_reuploads=candidate.data_reuploads,
            max_samples_per_client=maximum, feature_mode=str(fixed.get("feature_mode", "binary")),
            n_features=int(fixed.get("n_features", 8)), train_epochs=1 if self.smoke else candidate.local_epochs,
            train_lr=candidate.learning_rate, num_layers=candidate.num_layers, seed=self.data_seed,
        )

    def _per_client_metrics(self, clients, weights, candidate: CandidateConfig, split: str) -> dict[str, dict[str, float]]:
        from qfl.evaluation.predictive import evaluate_predictions
        model = _build_model_from_weights(clients[0].x_train.shape[1], np.asarray(weights), self.prefer_gpu, candidate.encoding, candidate.data_reuploads, candidate.num_layers)
        result = {}
        for client in clients:
            x, y = (client.x_val, client.y_val) if split == "validation" else (client.x_test, client.y_test)
            result[client.client_id] = evaluate_predictions(y, model.predict_proba(x))
        return result

    def _refinement_candidates(self, screening_ranking: list[dict[str, Any]]) -> list[CandidateConfig]:
        cfg = self.config["refinement"]; top = screening_ranking[:int(cfg.get("top_k", 3))]
        unique = {}
        for row in top:
            for multiplier in cfg.get("learning_rate_multiplier", [0.5, 1.0, 1.5]):
                for epochs in cfg.get("local_epochs", [4, 8]):
                    lr = float(row["learning_rate"]) * float(multiplier); rounds = int(cfg.get("num_rounds", 20))
                    cid = candidate_id_for(row["encoding"], int(row["num_layers"]), lr, int(epochs), int(row["data_reuploads"]), rounds)
                    unique[cid] = CandidateConfig(cid, row["encoding"], int(row["num_layers"]), lr, int(epochs), int(row["data_reuploads"]), rounds)
        return [unique[key] for key in sorted(unique)]

    def _candidate_from_row(self, row: dict[str, Any]) -> CandidateConfig:
        return CandidateConfig(row["candidate_id"], row["encoding"], int(row["num_layers"]), float(row["learning_rate"]), int(row["local_epochs"]), int(row["data_reuploads"]), int(row["num_rounds"]))

    def _run_confirmation(self, candidate: CandidateConfig) -> dict[str, Any]:
        root = self.root / "confirmatory"; trial_root = root / "trials"; trial_root.mkdir(parents=True, exist_ok=True)
        records = []
        for index, seed in enumerate(self._seeds("confirmatory"), 1):
            path = trial_root / f"seed={seed}.json"
            run_hash = configuration_hash({"pipeline": self.config_hash, "candidate": asdict(candidate), "seed": seed, "phase": "confirmatory"})
            if self.resume and path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved.get("config_hash") == run_hash and saved.get("status") == "completed":
                    records.append(saved); self._write_progress("confirmatory", index, len(self._seeds("confirmatory")), [r["duration_seconds"] for r in records], None); continue
            started = time.perf_counter(); _, clients, server = self._build(candidate, seed)
            executed_rounds = 1 if self.smoke else candidate.num_rounds
            rounds = FederatedTrainingRun(server, clients, evaluation_split="test", fail_on_metric_error=True).run(executed_rounds)
            model = _build_model_from_weights(clients[0].x_train.shape[1], np.asarray(rounds[-1].global_weights), self.prefer_gpu, candidate.encoding, candidate.data_reuploads, candidate.num_layers)
            split = _split_clients(clients, self.config["unlearning"]["excluded_client_id"])
            unlearning = _run_unlearning_baselines(
                model, split, executed_rounds, self.prefer_gpu, candidate.encoding,
                candidate.data_reuploads, candidate.num_layers,
                shap_permutations=1 if self.smoke else int(self.config["unlearning"].get("shap_permutations", 16)),
                unlearn_lr=float(self.config["unlearning"].get("learning_rate", 0.1)),
                unlearn_max_steps=1 if self.smoke else int(self.config["unlearning"].get("max_steps", 20)),
                mask_quantile=float(self.config["unlearning"].get("mask_quantile", 0.35)), seed=seed,
            )
            allowed = set(self.config["unlearning"]["methods"])
            unlearning = {key: value for key, value in unlearning.items() if key in allowed}
            record = {
                "status": "completed", "metrics_valid": True, "config_hash": run_hash, "seed": seed,
                "candidate": asdict(candidate), "test_metrics": rounds[-1].metrics,
                "learning_curve": [{"round": r.round_index + 1, **r.metrics} for r in rounds],
                "classical_baselines": evaluate_classical_baselines(clients, "test", seed),
                "unlearning": unlearning, "duration_seconds": time.perf_counter() - started,
            }
            atomic_write_json(path, record); records.append(record)
            self._write_progress("confirmatory", index, len(self._seeds("confirmatory")), [r["duration_seconds"] for r in records], None)
        atomic_write_json(root / "results.json", {"runs": records})
        return {"runs": records, "aggregate": self._aggregate_confirmation(records)}

    def _aggregate_confirmation(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = {}
        keys = sorted({key for record in records for key, value in record["test_metrics"].items() if isinstance(value, (int, float)) and key != "metrics_valid"})
        for key in keys: metrics[key] = summarize_samples([record["test_metrics"][key] for record in records])
        effects = {}
        for method in self.config["unlearning"]["methods"]:
            values = [record["unlearning"].get(method, {}) for record in records]
            effects[method] = {
                "effectiveness_counts": {label: sum(value.get("effectiveness") == label for value in values) for label in ("effective", "partially_effective", "no_effect", "harmful", "failed")},
                "functional_distance_after": summarize_samples([value["functional_distance_after"] for value in values if "functional_distance_after" in value]),
                "duration": summarize_samples([value["duration"] for value in values if "duration" in value]),
            }
        return {"test_metrics": metrics, "unlearning": effects}

    def _final_summary(self, screening, refinement, best, confirmation) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "status": "completed", "best_candidate": best,
            "screening": {"num_candidates": len(screening["summaries"]), "num_failures": len(screening["failures"])},
            "refinement": {"num_candidates": len(refinement["summaries"]), "num_failures": len(refinement["failures"])},
            "confirmatory": confirmation["aggregate"], "health": self._health(screening, refinement, confirmation),
        }

    def _health(self, screening, refinement, confirmation) -> dict[str, Any]:
        total = sum(row["num_trials"] for phase in (screening, refinement) for row in phase["summaries"])
        failures = len(screening["failures"]) + len(refinement["failures"])
        effective = sum(run["unlearning"].get("shap_qfi", {}).get("effectiveness") == "effective" for run in confirmation["runs"])
        return {
            "valid_trial_rate": (total - failures) / total if total else 0.0,
            "all_confirmatory_metrics_valid": all(run["metrics_valid"] for run in confirmation["runs"]),
            "shap_qfi_effective_rate": effective / len(confirmation["runs"]) if confirmation["runs"] else 0.0,
            "interpretation": "healthy" if failures == 0 and all(run["metrics_valid"] for run in confirmation["runs"]) else "attention_required",
        }

    def _write_progress(self, phase: str, completed: int, total: int, durations: list[float], trial: TrialResult | None) -> None:
        median = float(np.median(durations)) if durations else None
        payload = {
            "phase": phase, "completed": completed, "total": total, "fraction": completed / total if total else 1.0,
            "median_duration_seconds": median, "eta_seconds": median * (total - completed) if median is not None else None,
            "last_trial_status": trial.status if trial else "completed", "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(self.root / "progress.json", payload)
        LOGGER.info("%s: %d/%d (ETA %.1f min)", phase, completed, total, (payload["eta_seconds"] or 0) / 60)

    @staticmethod
    def _estimated_circuit_evaluations(candidate: CandidateConfig, clients) -> int:
        samples = sum(len(client.x_train) for client in clients)
        parameters = int(np.prod(QuantumClassifier.weight_shape(candidate.num_layers, clients[0].x_train.shape[1], candidate.encoding, candidate.data_reuploads)))
        return candidate.num_rounds * candidate.local_epochs * samples * max(1, 2 * parameters)

    @staticmethod
    def _peak_memory_mb() -> float:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    import yaml
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    required = {"seeds", "screening", "refinement", "selection", "unlearning"}
    missing = required - payload.keys()
    if missing: raise ValueError(f"Pipeline config missing keys: {sorted(missing)}")
    if len(payload["seeds"].get("confirmatory", [])) < 5:
        raise ValueError("At least five confirmatory seeds are required")
    if payload["selection"].get("split") != "validation":
        raise ValueError("Hyperparameter selection must use validation")
    return payload
