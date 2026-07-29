"""Deterministic, auditable train/validation/test splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ClientDatasetSplit:
    client_id: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    writer_ids_train: np.ndarray | None = None
    writer_ids_val: np.ndarray | None = None
    writer_ids_test: np.ndarray | None = None
    indices_train: np.ndarray | None = None
    indices_val: np.ndarray | None = None
    indices_test: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("train", "val", "test"):
            x = getattr(self, f"x_{name}")
            y = getattr(self, f"y_{name}")
            if len(x) != len(y):
                raise ValueError(f"x_{name} and y_{name} have different lengths for {self.client_id}")
        validate_no_index_overlap(self)
        validate_no_writer_leakage(self)


def _as_set(values: np.ndarray | None) -> set[object]:
    return set() if values is None else set(np.asarray(values).tolist())


def validate_no_writer_leakage(split: ClientDatasetSplit) -> None:
    groups = [_as_set(split.writer_ids_train), _as_set(split.writer_ids_val), _as_set(split.writer_ids_test)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError(f"Writer leakage detected for {split.client_id}")


def validate_no_index_overlap(split: ClientDatasetSplit) -> None:
    groups = [_as_set(split.indices_train), _as_set(split.indices_val), _as_set(split.indices_test)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError(f"Index leakage detected for {split.client_id}")


def split_checksum(indices: Iterable[int]) -> str:
    canonical = np.sort(np.asarray(list(indices), dtype=np.int64))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def split_train_val_test(
    client_id: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 2026,
    writer_ids: np.ndarray | None = None,
) -> ClientDatasetSplit:
    """Split samples deterministically; keep writer groups disjoint when supplied."""
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be non-negative and sum to less than one")
    if len(x) != len(y):
        raise ValueError("x and y must have equal lengths")
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(x), dtype=np.int64)
    if writer_ids is not None:
        writers = np.asarray(writer_ids)
        if len(writers) != len(x):
            raise ValueError("writer_ids must have one entry per sample")
        unique = np.unique(writers)
        unique = unique[rng.permutation(len(unique))]
        n_val = int(round(val_fraction * len(unique)))
        n_test = int(round(test_fraction * len(unique)))
        val_w, test_w = unique[:n_val], unique[n_val:n_val + n_test]
        val_idx = all_indices[np.isin(writers, val_w)]
        test_idx = all_indices[np.isin(writers, test_w)]
        train_idx = all_indices[~np.isin(writers, np.concatenate([val_w, test_w]))]
    else:
        shuffled = rng.permutation(all_indices)
        n_val = int(round(val_fraction * len(x)))
        n_test = int(round(test_fraction * len(x)))
        val_idx, test_idx = shuffled[:n_val], shuffled[n_val:n_val + n_test]
        train_idx = shuffled[n_val + n_test:]
        writers = None
    return ClientDatasetSplit(
        client_id, x[train_idx], y[train_idx], x[val_idx], y[val_idx], x[test_idx], y[test_idx],
        None if writers is None else writers[train_idx],
        None if writers is None else writers[val_idx],
        None if writers is None else writers[test_idx],
        train_idx, val_idx, test_idx,
    )


def split_manifest(split: ClientDatasetSplit, seed: int) -> dict[str, object]:
    result: dict[str, object] = {"client_id": split.client_id, "data_split_seed": seed}
    for name in ("train", "val", "test"):
        y = np.asarray(getattr(split, f"y_{name}"))
        indices = getattr(split, f"indices_{name}")
        writers = getattr(split, f"writer_ids_{name}")
        result[f"n_{name}"] = len(y)
        result[f"positive_fraction_{name}"] = float(np.mean(y == 1)) if len(y) else None
        result[f"writers_{name}"] = len(np.unique(writers)) if writers is not None else None
        result[f"checksum_{name}"] = split_checksum(indices if indices is not None else [])
    return result


def fit_preprocessor_on_train(splits: list[ClientDatasetSplit], transformer) -> tuple[list[ClientDatasetSplit], object]:
    """Fit a scikit-learn style transformer on pooled training data only."""
    if not splits: raise ValueError("At least one split is required")
    transformer.fit(np.concatenate([split.x_train for split in splits], axis=0))
    transformed = [ClientDatasetSplit(
        split.client_id,
        transformer.transform(split.x_train), split.y_train,
        transformer.transform(split.x_val), split.y_val,
        transformer.transform(split.x_test), split.y_test,
        split.writer_ids_train, split.writer_ids_val, split.writer_ids_test,
        split.indices_train, split.indices_val, split.indices_test,
    ) for split in splits]
    return transformed, transformer
