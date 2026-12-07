from pathlib import Path

import torch

from gaze_pipeline import training_logging


def test_log_event_records_current_and_peak_vram(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 200)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 300)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: type("DeviceProperties", (), {"total_memory": 400})(),
    )

    training_logging.log_event(tmp_path, "unit_test", "step=1")

    log_path = Path(tmp_path) / "logs" / "train.log"
    line = log_path.read_text(encoding="utf-8").strip()
    assert "[vram=100 bytes]" in line
    assert "[vram_peak_allocated=200 bytes]" in line
    assert "[vram_peak_reserved=300 bytes]" in line
    assert "[vram_total=400 bytes]" in line
    assert line.endswith("step=1")


def test_log_event_records_zero_vram_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    training_logging.log_event(tmp_path, "unit_test", "cpu_only")

    line = (Path(tmp_path) / "logs" / "train.log").read_text(encoding="utf-8")
    assert "[vram=0 bytes]" in line
    assert "[vram_peak_allocated=0 bytes]" in line
    assert "[vram_peak_reserved=0 bytes]" in line
    assert "[vram_total=0 bytes]" in line
