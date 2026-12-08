"""Stateful sampling and atomic, resumable checkpoints for video training."""
from __future__ import annotations

import os
import random
import time
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler


class StatefulRandomSampler(Sampler[int]):
    """Random sampler whose exact permutation and consumed position can be restored."""

    def __init__(self, data_source, seed: int = 0, shuffle: bool = True):
        self.data_source = data_source
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self.generator = torch.Generator().manual_seed(self.seed)
        self.permutation: torch.Tensor | None = None
        self.position = 0

    def __len__(self):
        return len(self.data_source)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self.generator.manual_seed(self.seed + self.epoch)
        self.permutation = None
        self.position = 0

    def __iter__(self):
        size = len(self.data_source)
        if self.permutation is None:
            if self.shuffle:
                self.permutation = torch.randperm(size, generator=self.generator)
            else:
                self.permutation = torch.arange(size)
            self.position = 0
        while self.position < size:
            index = int(self.permutation[self.position])
            self.position += 1
            yield index
        self.permutation = None
        self.position = 0

    def state_dict(self):
        return {
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
            "dataset_size": len(self.data_source),
            "permutation": None if self.permutation is None else self.permutation.clone(),
            "position": self.position,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        expected = (self.seed, self.shuffle, len(self.data_source))
        actual = (int(state["seed"]), bool(state["shuffle"]), int(state["dataset_size"]))
        if actual != expected:
            raise ValueError(f"sampler configuration changed: expected {expected}, got {actual}")
        permutation = state["permutation"]
        if permutation is not None:
            permutation = torch.as_tensor(permutation, dtype=torch.int64).cpu()
            if permutation.numel() != len(self.data_source):
                raise ValueError("saved sampler permutation has the wrong length")
            position = int(state["position"])
            if not 0 <= position <= len(self.data_source):
                raise ValueError("saved sampler position is out of range")
            if sorted(permutation.tolist()) != list(range(len(self.data_source))):
                raise ValueError("saved sampler permutation is invalid")
        self.epoch = int(state["epoch"])
        self.permutation = permutation
        self.position = int(state["position"])
        self.generator.set_state(state["generator_state"])


class SubjectBalancedStatefulSampler(Sampler[int]):
    """Stateful round-robin sampler guaranteeing uniform subject representation."""

    def __init__(self, data_source, subject_ids, seed: int = 0, shuffle: bool = True,
                 samples_per_epoch: int | None = None):
        if len(subject_ids) != len(data_source):
            raise ValueError(
                f"subject_ids length ({len(subject_ids)}) must match dataset length ({len(data_source)})"
            )
        if not len(data_source):
            raise ValueError("dataset must be non-empty")
        self.data_source = data_source
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.total_samples = len(data_source) if samples_per_epoch is None else int(samples_per_epoch)
        if self.total_samples < 1:
            raise ValueError("samples_per_epoch must be positive")
        buckets: dict[str, list[int]] = {}
        for idx, sid in enumerate(subject_ids):
            buckets.setdefault(str(sid), []).append(idx)
        self.subject_keys = sorted(buckets)
        self.subject_buckets = {k: list(buckets[k]) for k in self.subject_keys}
        self.epoch = 0
        self.generator = torch.Generator().manual_seed(self.seed)
        self.permutation: torch.Tensor | None = None
        self.position = 0

    def __len__(self):
        return self.total_samples

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self.generator.manual_seed(self.seed + self.epoch)
        self.permutation = None
        self.position = 0

    def _build_balanced_order(self) -> torch.Tensor:
        queues: dict[str, list[int]] = {}
        cursors: dict[str, int] = {}
        for key in self.subject_keys:
            items = list(self.subject_buckets[key])
            if self.shuffle and len(items) > 1:
                perm = torch.randperm(len(items), generator=self.generator).tolist()
                items = [items[i] for i in perm]
            queues[key] = items
            cursors[key] = 0

        order: list[int] = []
        n_subj = len(self.subject_keys)
        while len(order) < self.total_samples:
            if self.shuffle and n_subj > 1:
                round_perm = torch.randperm(n_subj, generator=self.generator).tolist()
                round_keys = [self.subject_keys[i] for i in round_perm]
            else:
                round_keys = list(self.subject_keys)
            for key in round_keys:
                if cursors[key] >= len(queues[key]):
                    items = list(self.subject_buckets[key])
                    if self.shuffle and len(items) > 1:
                        perm = torch.randperm(len(items), generator=self.generator).tolist()
                        items = [items[i] for i in perm]
                    queues[key] = items
                    cursors[key] = 0
                order.append(queues[key][cursors[key]])
                cursors[key] += 1
                if len(order) >= self.total_samples:
                    break
        return torch.tensor(order, dtype=torch.int64)

    def __iter__(self):
        if self.permutation is None:
            self.permutation = self._build_balanced_order()
            self.position = 0
        while self.position < len(self.permutation):
            index = int(self.permutation[self.position])
            self.position += 1
            yield index
        self.permutation = None
        self.position = 0

    def state_dict(self):
        return {
            "sampler_type": "subject_balanced",
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
            "dataset_size": len(self.data_source),
            "subject_count": len(self.subject_keys),
            "total_samples": self.total_samples,
            "permutation": None if self.permutation is None else self.permutation.clone(),
            "position": self.position,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        expected = (self.seed, self.shuffle, len(self.data_source), len(self.subject_keys), self.total_samples)
        actual = (
            int(state["seed"]),
            bool(state["shuffle"]),
            int(state["dataset_size"]),
            int(state.get("subject_count", len(self.subject_keys))),
            int(state.get("total_samples", self.total_samples)),
        )
        if actual != expected:
            raise ValueError(f"subject-balanced sampler configuration changed: expected {expected}, got {actual}")
        permutation = state["permutation"]
        if permutation is not None:
            permutation = torch.as_tensor(permutation, dtype=torch.int64).cpu()
            if permutation.numel() != self.total_samples:
                raise ValueError("saved sampler permutation has the wrong length")
            position = int(state["position"])
            if not 0 <= position <= self.total_samples:
                raise ValueError("saved sampler position is out of range")
            if torch.any((permutation < 0) | (permutation >= len(self.data_source))):
                raise ValueError("saved sampler permutation has out-of-range dataset index")
        self.epoch = int(state["epoch"])
        self.permutation = permutation
        self.position = int(state["position"])
        self.generator.set_state(state["generator_state"])


def loader_state_dict(loaders):
    states = {}
    for name, loader in loaders.items():
        sampler = loader.sampler
        if not hasattr(sampler, "state_dict"):
            raise TypeError(f"loader {name!r} must use a stateful sampler for exact resume")
        states[name] = {
            "sampler": sampler.state_dict(),
            "loader_generator": None if loader.generator is None else loader.generator.get_state(),
            "dataset_state": _capture_dataset_state(loader.dataset),
        }
    return states


def _capture_dataset_state(dataset):
    children = getattr(dataset, "datasets", None)
    if children is not None:
        return {"kind": "children", "states": [_capture_dataset_state(child) for child in children]}
    state_fn = getattr(dataset, "training_state_dict", None)
    if state_fn is None:
        return None
    return {"kind": "stateful", "state": state_fn()}


def _restore_dataset_state(dataset, saved):
    if saved is None:
        return
    if saved["kind"] == "children":
        children = getattr(dataset, "datasets", None)
        if children is None or len(children) != len(saved["states"]):
            raise ValueError("checkpoint dataset child structure differs from the current loader")
        for child, child_state in zip(children, saved["states"]):
            _restore_dataset_state(child, child_state)
        return
    if saved["kind"] == "stateful":
        restore_fn = getattr(dataset, "load_training_state_dict", None)
        if restore_fn is None:
            raise ValueError("checkpoint contains dataset state but the current dataset cannot restore it")
        restore_fn(saved["state"])
        return
    raise ValueError(f"unknown checkpoint dataset state kind: {saved['kind']}")


def _dataset_has_training_state(dataset):
    children = getattr(dataset, "datasets", None)
    if children is not None:
        return any(_dataset_has_training_state(child) for child in children)
    return callable(getattr(dataset, "training_state_dict", None))


def restore_loader_states(loaders, states):
    if set(loaders) != set(states):
        raise ValueError("checkpoint loader names do not match the current training loaders")
    for name, loader in loaders.items():
        if not hasattr(loader.sampler, "load_state_dict"):
            raise TypeError(f"loader {name!r} must use a stateful sampler for exact resume")
        loader.sampler.load_state_dict(states[name]["sampler"])
        generator_state = states[name]["loader_generator"]
        if generator_state is not None:
            if loader.generator is None:
                raise ValueError(f"loader {name!r} no longer has a generator")
            loader.generator.set_state(generator_state)
        if "dataset_state" in states[name]:
            _restore_dataset_state(loader.dataset, states[name]["dataset_state"])
        elif (_dataset_has_training_state(loader.dataset) and
              int(states[name]["sampler"].get("position", 0)) > 0):
            raise ValueError(f"checkpoint lacks exact dataset RNG state for loader {name!r}")


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count differs from the saved training run")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def initialize_metrics_csv(path: str | Path, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(fieldnames)
            handle.flush()
            os.fsync(handle.fileno())
    return path


class TrainingCheckpointManager:
    """Save complete optimizer-boundary state every interval and at epoch ends."""

    def __init__(self, run_dir, model, optimizer, loaders, metadata, interval_seconds=300,
                 mutable_metadata_keys=()):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.optimizer = optimizer
        self.loaders = loaders
        self.metadata = metadata
        self.mutable_metadata_keys = frozenset(str(key) for key in mutable_metadata_keys)
        self.last_metadata_changes = {}
        self.interval_seconds = float(interval_seconds)
        if self.interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.last_saved_monotonic = time.monotonic()
        self.latest_path = self.run_dir / "latest_resume.pt"

    def _atomic_torch_save(self, payload, destination):
        destination = Path(destination)
        temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def save(self, progress, metrics_path, reason):
        metrics_path = Path(metrics_path)
        metrics_size = metrics_path.stat().st_size
        payload = {
            "format_version": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "loaders": loader_state_dict(self.loaders),
            "rng": capture_rng_state(),
            "metadata": self.metadata,
            "progress": dict(progress),
            "metrics_path": str(metrics_path.resolve()),
            "metrics_size": metrics_size,
            "reason": str(reason),
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot = self.run_dir / f"checkpoint_{stamp}_step{int(progress['global_step']):09d}.pt"
        self._atomic_torch_save(payload, snapshot)
        self._atomic_torch_save(payload, self.latest_path)
        if reason in ("initial", "wall_clock_interval"):
            self.last_saved_monotonic = time.monotonic()
        return snapshot

    def maybe_save(self, progress, metrics_path):
        elapsed = time.monotonic() - self.last_saved_monotonic
        if elapsed < self.interval_seconds:
            return None
        progress = dict(progress)
        progress["checkpoint_delay_seconds"] = max(0.0, elapsed - self.interval_seconds)
        return self.save(progress, metrics_path, reason="wall_clock_interval")

    def restore(self, path=None, metrics_path=None, map_location="cpu"):
        path = self.latest_path if path is None else Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location=map_location, weights_only=False)
        if payload.get("format_version") != 1:
            raise ValueError("unsupported resume checkpoint format")
        saved_metadata = payload.get("metadata")
        self.last_metadata_changes = {}
        if isinstance(saved_metadata, dict) and isinstance(self.metadata, dict):
            all_metadata_keys = set(saved_metadata) | set(self.metadata)
            changed_keys = {
                key for key in all_metadata_keys
                if saved_metadata.get(key) != self.metadata.get(key)
            }
            forbidden_changes = changed_keys - self.mutable_metadata_keys
            if forbidden_changes:
                raise ValueError(
                    "training metadata changed for immutable keys; refusing an unsafe resume: "
                    f"{sorted(forbidden_changes)}"
                )
            self.last_metadata_changes = {
                key: {"saved": saved_metadata.get(key), "current": self.metadata.get(key)}
                for key in sorted(changed_keys)
            }
        elif saved_metadata != self.metadata:
            raise ValueError("training metadata changed; refusing an unsafe resume")
        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        restore_loader_states(self.loaders, payload["loaders"])
        restore_rng_state(payload["rng"])
        target_metrics = Path(metrics_path or payload["metrics_path"])
        if str(target_metrics.resolve()) != payload["metrics_path"]:
            raise ValueError("metrics CSV path changed; refusing to append a resumed run elsewhere")
        saved_size = int(payload["metrics_size"])
        if not target_metrics.exists():
            if saved_size:
                raise FileNotFoundError(target_metrics)
            target_metrics.touch()
        with target_metrics.open("r+b") as handle:
            current_size = handle.seek(0, os.SEEK_END)
            if current_size < saved_size:
                raise ValueError("metrics CSV is shorter than its checkpoint offset")
            handle.truncate(saved_size)
            handle.flush()
            os.fsync(handle.fileno())
        saved_at = datetime.fromisoformat(payload["saved_at"])
        if saved_at.tzinfo is None:
            saved_at = saved_at.astimezone()
        elapsed_wall = max(
            0.0,
            (datetime.now().astimezone() - saved_at).total_seconds(),
        )
        self.last_saved_monotonic = time.monotonic() - elapsed_wall
        return payload["progress"]
