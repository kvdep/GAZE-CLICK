import json
from datetime import datetime

import pytest

from gaze_pipeline.checkpoint_watchdog import (
    create_wallclock_snapshot,
    latest_training_checkpoint,
)


def test_wallclock_snapshot_is_an_atomic_byte_identical_resume_copy(tmp_path):
    source = tmp_path / "checkpoint_20261206_120000_step000000017.pt"
    source.write_bytes(b"complete trainer checkpoint bytes")

    output, receipt = create_wallclock_snapshot(
        source,
        tmp_path,
        created_at=datetime.fromisoformat("2026-12-06T12:15:00+03:00"),
    )

    assert output.name == "wallclock_checkpoint_20261206_121500_step000000017.pt"
    assert output.read_bytes() == source.read_bytes()
    assert receipt["global_step"] == 17
    assert receipt["source_sha256"] == receipt["snapshot_sha256"]
    stored_receipt = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert stored_receipt == receipt
    with pytest.raises(FileExistsError):
        create_wallclock_snapshot(
            source,
            tmp_path,
            created_at=datetime.fromisoformat("2026-12-06T12:15:00+03:00"),
        )


def test_latest_training_checkpoint_ignores_wallclock_copies(tmp_path):
    old = tmp_path / "checkpoint_20261206_120000_step000000017.pt"
    new = tmp_path / "checkpoint_20261206_121000_step000000020.pt"
    watchdog = tmp_path / "wallclock_checkpoint_20261206_121500_step000000017.pt"
    for path in (old, new, watchdog):
        path.write_bytes(b"state")

    assert latest_training_checkpoint(tmp_path) == new


def test_rejects_nonpositive_wallclock_interval():
    from gaze_pipeline.checkpoint_watchdog import run_watchdog

    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        run_watchdog(
            ".",
            interval_seconds=0,
            stop_file="stop",
            log_file="watchdog.log",
        )


def test_watchdog_uses_elapsed_wall_clock_interval_and_stops(monkeypatch, tmp_path):
    import gaze_pipeline.checkpoint_watchdog as watchdog

    source = tmp_path / "checkpoint_20261206_120000_step000000004.pt"
    source.write_bytes(b"complete trainer checkpoint bytes")
    stop_file = tmp_path / "stop"
    clock = [1000.0]
    real_snapshot = watchdog.create_wallclock_snapshot
    scheduled_delays = []

    def fake_sleep(seconds):
        scheduled_delays.append(seconds)
        clock[0] += seconds

    def stop_after_snapshot(source_path, run_dir):
        result = real_snapshot(source_path, run_dir)
        stop_file.write_text("stop", encoding="utf-8")
        return result

    monkeypatch.setattr(watchdog.time, "time", lambda: clock[0])
    monkeypatch.setattr(watchdog.time, "sleep", fake_sleep)
    monkeypatch.setattr(watchdog, "_owner_is_running", lambda _pid: True)
    monkeypatch.setattr(watchdog, "_log_event", lambda *_args: None)
    monkeypatch.setattr(watchdog, "create_wallclock_snapshot", stop_after_snapshot)

    watchdog.run_watchdog(
        tmp_path,
        interval_seconds=900,
        stop_file=stop_file,
        log_file=tmp_path / "unused.log",
    )

    assert scheduled_delays
    assert sum(scheduled_delays) == 900
    assert len(list(tmp_path.glob("wallclock_checkpoint_*.pt"))) == 1
