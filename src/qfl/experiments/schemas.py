"""Immutable contracts for the version 3 search protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    encoding: str
    num_layers: int
    learning_rate: float
    local_epochs: int
    data_reuploads: int
    num_rounds: int

    @property
    def complexity(self) -> tuple[int, int]:
        return (self.num_layers * self.data_reuploads, self.num_layers)


@dataclass(frozen=True)
class TrialConfig:
    candidate: CandidateConfig
    initialization_seed: int
    data_split_seed: int
    client_sampling_seed: int


@dataclass(frozen=True)
class TrialResult:
    candidate_id: str
    seed: int
    status: str
    validation_metrics: dict[str, float]
    per_client_metrics: dict[str, dict[str, float]]
    learning_curve: list[dict[str, float]]
    duration_seconds: float
    circuit_evaluations: int | None = None
    peak_memory_mb: float | None = None
    metrics_valid: bool = True
    failure_reason: str | None = None
    config_hash: str | None = None

    def is_valid(self) -> bool:
        return self.status in {"completed", "early_stopped"} and self.metrics_valid

    def as_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)
