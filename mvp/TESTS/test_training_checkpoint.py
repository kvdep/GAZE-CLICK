import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.training_checkpoint import (
    StatefulRandomSampler,
    TrainingCheckpointManager,
    initialize_metrics_csv,
)
from gaze_pipeline.train_eve_peft import train_mixed_epoch


def test_stateful_sampler_restores_the_unconsumed_order():
    dataset = list(range(17))
    sampler = StatefulRandomSampler(dataset, seed=31)
    sampler.set_epoch(4)
    iterator = iter(sampler)
    consumed = [next(iterator) for _ in range(6)]
    state = sampler.state_dict()
    expected_remainder = list(iterator)

    restored = StatefulRandomSampler(dataset, seed=31)
    restored.load_state_dict(state)

    assert len(set(consumed + expected_remainder)) == len(dataset)
    assert list(restored) == expected_remainder


def test_checkpoint_restores_model_sampler_and_csv_offset(tmp_path):
    torch.manual_seed(12)
    dataset = TensorDataset(torch.arange(12, dtype=torch.float32))
    sampler = StatefulRandomSampler(dataset, seed=9)
    generator = torch.Generator().manual_seed(19)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, generator=generator, num_workers=0)
    iterator = iter(loader)
    next(iterator)
    next(iterator)

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model_before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    metadata = {"architecture": "test-linear", "seed": 12}
    metrics_path = initialize_metrics_csv(tmp_path / "train.csv", ["step", "loss"])
    with metrics_path.open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow([1, 0.25])
        handle.flush()

    manager = TrainingCheckpointManager(tmp_path, model, optimizer, {"train": loader}, metadata)
    saved_progress = {"epoch": 0, "next_update_index": 3, "global_step": 3}
    manager.save(saved_progress, metrics_path, reason="test")
    saved_metrics_size = metrics_path.stat().st_size

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(5.0)
    next(iterator)
    with metrics_path.open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow([4, 99.0])

    restored_progress = manager.restore(metrics_path=metrics_path)

    assert restored_progress == saved_progress
    assert metrics_path.stat().st_size == saved_metrics_size
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, model_before[key])
    assert loader.sampler.state_dict()["position"] == 2


def test_checkpoint_refuses_changed_metadata(tmp_path):
    dataset = list(range(4))
    sampler = StatefulRandomSampler(dataset, seed=2)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=0)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    metrics_path = initialize_metrics_csv(tmp_path / "train.csv", ["step"])
    manager = TrainingCheckpointManager(tmp_path, model, optimizer, {"train": loader}, {"tier": 1})
    manager.save({"epoch": 0, "next_update_index": 0, "global_step": 0}, metrics_path, "initial")

    incompatible = TrainingCheckpointManager(tmp_path, model, optimizer, {"train": loader}, {"tier": 2})
    with pytest.raises(ValueError, match="metadata changed"):
        incompatible.restore(metrics_path=metrics_path)


def test_checkpoint_allows_only_explicitly_mutable_resume_metadata(tmp_path):
    dataset = list(range(256))
    sampler = StatefulRandomSampler(dataset, seed=7)
    loader = DataLoader(dataset, sampler=sampler, batch_size=2, num_workers=0)
    iterator = iter(loader)
    for _ in range(32):
        next(iterator)
    expected_next_batch = sampler.permutation[64:72].tolist()
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    metrics_path = initialize_metrics_csv(tmp_path / "batch-change.csv", ["step"])
    saved_metadata = {
        "architecture": "test-linear",
        "micro_batch_size": 2,
        "gradient_accumulation": 32,
        "effective_batch_size": 64,
    }
    saved_manager = TrainingCheckpointManager(
        tmp_path / "batch-change-run", model, optimizer, {"train": loader}, saved_metadata,
    )
    progress = {"epoch": 0, "next_update_index": 4, "global_step": 4}
    saved_manager.save(progress, metrics_path, reason="test")

    resumed_metadata = {
        "architecture": "test-linear",
        "micro_batch_size": 8,
        "gradient_accumulation": 16,
        "effective_batch_size": 128,
    }
    resumed_sampler = StatefulRandomSampler(dataset, seed=7)
    resumed_loader = DataLoader(dataset, sampler=resumed_sampler, batch_size=8, num_workers=0)
    resumed_manager = TrainingCheckpointManager(
        tmp_path / "batch-change-run", model, optimizer, {"train": resumed_loader}, resumed_metadata,
        mutable_metadata_keys={
            "micro_batch_size", "gradient_accumulation", "effective_batch_size",
        },
    )

    assert resumed_manager.restore(metrics_path=metrics_path) == progress
    assert resumed_manager.last_metadata_changes == {
        "effective_batch_size": {"saved": 64, "current": 128},
        "gradient_accumulation": {"saved": 32, "current": 16},
        "micro_batch_size": {"saved": 2, "current": 8},
    }
    resumed_iterator = iter(resumed_loader)
    assert next(resumed_iterator).tolist() == expected_next_batch
    assert resumed_sampler.position == 72

    forbidden_loader = DataLoader(
        dataset, sampler=StatefulRandomSampler(dataset, seed=7), batch_size=8, num_workers=0,
    )
    forbidden = TrainingCheckpointManager(
        tmp_path / "batch-change-run", model, optimizer, {"train": forbidden_loader},
        {**resumed_metadata, "architecture": "different-model"},
        mutable_metadata_keys={
            "micro_batch_size", "gradient_accumulation", "effective_batch_size",
        },
    )
    with pytest.raises(ValueError, match="immutable keys"):
        forbidden.restore(metrics_path=metrics_path)


def test_checkpoint_restores_stateful_child_dataset_state(tmp_path):
    class StatefulDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.reads = 0
        def __len__(self):
            return 3
        def __getitem__(self, index):
            self.reads += 1
            return torch.tensor(index)
        def training_state_dict(self):
            return {"reads": self.reads}
        def load_training_state_dict(self, state):
            self.reads = int(state["reads"])

    left, right = StatefulDataset(), StatefulDataset()
    dataset = ConcatDataset([left, right])
    sampler = StatefulRandomSampler(dataset, seed=5, shuffle=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=0)
    iterator = iter(loader)
    next(iterator)
    next(iterator)
    saved_counts = (left.reads, right.reads)

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    metrics_path = initialize_metrics_csv(tmp_path / "stateful.csv", ["step"])
    manager = TrainingCheckpointManager(tmp_path / "run", model, optimizer, {"train": loader}, {})
    manager.save({"epoch": 0, "next_update_index": 1, "global_step": 1}, metrics_path, "test")
    left.reads = right.reads = 100

    manager.restore(metrics_path=metrics_path)

    assert (left.reads, right.reads) == saved_counts


class TinyGazeDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        images = torch.full((2, 1, 1), index / 10, dtype=torch.float32)
        return {
            "images": images,
            "head_angles": torch.zeros((2, 1, 2), dtype=torch.float32),
            "targets": torch.full((2, 1, 2), 0.2, dtype=torch.float32),
            "valid": torch.ones((2, 1), dtype=torch.bool),
            "source": "tiny",
            "recording": f"recording-{index}",
        }


class TinyGazeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor([0.05, -0.03]))

    def forward(self, images, head_angles):
        return head_angles + images[..., 0:1] * self.offset


def _make_tiny_loader():
    dataset = TinyGazeDataset()
    sampler = StatefulRandomSampler(dataset, seed=13)
    generator = torch.Generator().manual_seed(17)
    return DataLoader(dataset, batch_size=1, sampler=sampler, generator=generator, num_workers=0)


def _run_tiny_epoch(model, loader, output_path, optimizer, start=0, global_step=0, callback=None):
    return train_mixed_epoch(
        model=model,
        loaders={"tiny": loader},
        optimizer=optimizer,
        device=torch.device("cpu"),
        epoch=0,
        output_csv=output_path,
        source_mix={"tiny": 1.0},
        steps=4,
        accumulation_steps=1,
        seed=23,
        start_update_index=start,
        global_step_start=global_step,
        checkpoint_callback=callback,
    )


def test_training_resumes_at_the_next_optimizer_step(tmp_path):
    torch.manual_seed(29)
    baseline = TinyGazeModel()
    baseline_state = {key: value.detach().clone() for key, value in baseline.state_dict().items()}
    full_model = TinyGazeModel()
    full_model.load_state_dict(baseline_state)
    full_optimizer = torch.optim.AdamW(full_model.parameters(), lr=1e-2)
    full_loader = _make_tiny_loader()
    full_metrics = initialize_metrics_csv(tmp_path / "full.csv", [
        "epoch", "batch", "source", "loss", "valid_labels", "micro_batches",
        "augmentation_seeds", "augmentation_names", "recordings",
    ])
    _run_tiny_epoch(full_model, full_loader, full_metrics, full_optimizer)

    resumed_model = TinyGazeModel()
    resumed_model.load_state_dict(baseline_state)
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=1e-2)
    resumed_loader = _make_tiny_loader()
    resumed_metrics = initialize_metrics_csv(tmp_path / "resumed.csv", [
        "epoch", "batch", "source", "loss", "valid_labels", "micro_batches",
        "augmentation_seeds", "augmentation_names", "recordings",
    ])
    metadata = {"architecture": "tiny-gaze", "seed": 29}
    manager = TrainingCheckpointManager(
        tmp_path / "run", resumed_model, resumed_optimizer, {"tiny": resumed_loader}, metadata,
    )
    manager.save({"epoch": 0, "next_update_index": 0, "global_step": 0}, resumed_metrics, "initial")

    class StopAfterCheckpoint(Exception):
        pass

    def stop_after_second_step(progress):
        if progress["next_update_index"] == 2:
            manager.save(progress, resumed_metrics, "test-interruption")
            raise StopAfterCheckpoint

    with pytest.raises(StopAfterCheckpoint):
        _run_tiny_epoch(
            resumed_model, resumed_loader, resumed_metrics, resumed_optimizer,
            callback=stop_after_second_step,
        )

    progress = manager.restore(metrics_path=resumed_metrics)
    _run_tiny_epoch(
        resumed_model, resumed_loader, resumed_metrics, resumed_optimizer,
        start=progress["next_update_index"], global_step=progress["global_step"],
    )

    for key, value in full_model.state_dict().items():
        torch.testing.assert_close(value, resumed_model.state_dict()[key], rtol=0, atol=0)


def test_restore_preserves_elapsed_wall_clock_for_checkpoint_timer(tmp_path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    loader = _make_tiny_loader()
    metrics_path = initialize_metrics_csv(tmp_path / "timer.csv", ["step"])
    manager = TrainingCheckpointManager(
        tmp_path / "timer-run", model, optimizer, {"train": loader}, {}, interval_seconds=60,
    )
    manager.save({"epoch": 0, "next_update_index": 1, "global_step": 1}, metrics_path, "initial")

    payload = torch.load(manager.latest_path, map_location="cpu", weights_only=False)
    payload["saved_at"] = (datetime.now().astimezone() - timedelta(seconds=120)).isoformat(timespec="seconds")
    torch.save(payload, manager.latest_path)

    progress = manager.restore(metrics_path=metrics_path)
    refreshed = manager.maybe_save(progress, metrics_path)

    assert refreshed is not None
    updated = torch.load(manager.latest_path, map_location="cpu", weights_only=False)
    assert updated["reason"] == "wall_clock_interval"
    assert updated["progress"]["checkpoint_delay_seconds"] >= 59
