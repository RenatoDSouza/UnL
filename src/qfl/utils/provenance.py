"""Reproducibility manifests with no silent result replacement."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_info(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def collect_provenance(
    *, config_path: str | Path | None = None, seeds: dict[str, Any] | None = None,
    split_hashes: dict[str, str] | None = None, status: str = "running", repository_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repository_root); commit, dirty = _git_info(root)
    versions = {}
    for package in ("numpy", "pennylane", "pennylane-lightning", "torch"):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12]
    return {
        "git_commit": commit, "git_dirty": dirty,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "split_hashes": split_hashes or {}, "seeds": seeds or {},
        "python_version": platform.python_version(), "dependency_versions": versions,
        "cuda_available": _cuda_available(), "gpu_model": _gpu_model(),
        "environment_id": host, "utc_timestamp": datetime.now(timezone.utc).isoformat(), "status": status,
    }


def _cuda_available() -> bool:
    # The scientific pipeline uses PennyLane/Lightning, not PyTorch. A PyTorch
    # wheel may target a newer CUDA runtime while the CUDA-12 Lightning backend
    # is fully functional, so the NVIDIA driver is the authoritative preflight.
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        if result.stdout.strip():
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _gpu_model() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        )
        model = result.stdout.strip().splitlines()
        if model:
            return model[0]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def atomic_write_json(path: str | Path, payload: dict[str, Any], *, refuse_mismatch: bool = False) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    if refuse_mismatch and destination.exists():
        current = json.loads(destination.read_text(encoding="utf-8"))
        if current != payload:
            raise FileExistsError(f"Refusing to overwrite different artifact: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
