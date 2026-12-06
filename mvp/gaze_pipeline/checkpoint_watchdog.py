"""Create wall-clock recovery snapshots from immutable training checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


TRAINING_CHECKPOINT = re.compile(r"^checkpoint_(\d{8}_\d{6})_step(\d{9})\.pt$")


def latest_training_checkpoint(run_dir: str | Path) -> Path:
    """Return the latest complete atomic checkpoint produced by the trainer."""
    run_dir = Path(run_dir)
    candidates = []
    for path in run_dir.glob("checkpoint_*.pt"):
        match = TRAINING_CHECKPOINT.match(path.name)
        if match and path.is_file():
            candidates.append((match.group(1), int(match.group(2)), path))
    if not candidates:
        raise FileNotFoundError(f"no complete training checkpoint in {run_dir}")
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_wallclock_snapshot(
    source: str | Path,
    run_dir: str | Path,
    *,
    created_at: datetime | None = None,
) -> tuple[Path, dict[str, object]]:
    """Atomically copy one immutable resumable checkpoint and write a receipt."""
    source = Path(source)
    run_dir = Path(run_dir)
    match = TRAINING_CHECKPOINT.match(source.name)
    if not match or not source.is_file():
        raise ValueError(f"source is not a complete trainer checkpoint: {source}")
    run_dir.mkdir(parents=True, exist_ok=True)
    created_at = created_at or datetime.now().astimezone()
    stamp = created_at.strftime("%Y%m%d_%H%M%S")
    step = int(match.group(2))
    destination = run_dir / f"wallclock_checkpoint_{stamp}_step{step:09d}.pt"
    receipt_path = destination.with_suffix(".json")
    if destination.exists() or receipt_path.exists():
        raise FileExistsError(destination)

    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    receipt_temporary = receipt_path.with_name(receipt_path.name + f".{os.getpid()}.tmp")
    try:
        with source.open("rb") as src, temporary.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
        source_hash = _sha256(source)
        snapshot_hash = _sha256(destination)
        if source_hash != snapshot_hash:
            raise OSError("wall-clock checkpoint copy does not match its source SHA-256")
        receipt: dict[str, object] = {
            "created_at": created_at.isoformat(timespec="seconds"),
            "source_checkpoint": str(source.resolve()),
            "snapshot_checkpoint": str(destination.resolve()),
            "global_step": step,
            "size_bytes": destination.stat().st_size,
            "source_sha256": source_hash,
            "snapshot_sha256": snapshot_hash,
        }
        with receipt_temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(receipt, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(receipt_temporary, receipt_path)
        return destination, receipt
    finally:
        for temporary_path in (temporary, receipt_temporary):
            if temporary_path.exists():
                temporary_path.unlink()


def _vram_used_gib() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        mib_values = [int(value.strip()) for value in result.stdout.splitlines() if value.strip()]
        return ",".join(f"{value / 1024:.3f} GiB" for value in mib_values) or "unavailable"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unavailable"


def _log_event(log_file: str | Path, message: str) -> None:
    process_ram_gib = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    stamp = datetime.now().strftime("%Y:%m:%d:%H:%M:%S")
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f"[{stamp}] [checkpoint_watchdog.py] [RAM process={process_ram_gib:.3f} GiB] "
            f"[VRAM used={_vram_used_gib()}] {message}\n"
        )


def _owner_is_running(owner_pid: int | None) -> bool:
    if owner_pid is None:
        return True
    return psutil.pid_exists(int(owner_pid))


def run_watchdog(
    run_dir: str | Path,
    *,
    interval_seconds: float,
    stop_file: str | Path,
    log_file: str | Path,
    owner_pid: int | None = None,
) -> None:
    """Copy the latest complete trainer snapshot every wall-clock interval."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    run_dir = Path(run_dir)
    stop_file = Path(stop_file)
    deadline = time.time() + float(interval_seconds)
    _log_event(log_file, f"started run_dir={run_dir} interval_seconds={interval_seconds:g}")
    while True:
        if stop_file.is_file():
            _log_event(log_file, "stopped by stop file")
            return
        if not _owner_is_running(owner_pid):
            _log_event(log_file, f"stopped because owner pid {owner_pid} exited")
            return
        delay = deadline - time.time()
        if delay > 0:
            time.sleep(min(delay, 1.0))
            continue
        scheduled_at = deadline
        try:
            source = latest_training_checkpoint(run_dir)
            snapshot, receipt = create_wallclock_snapshot(source, run_dir)
            lateness = max(0.0, time.time() - scheduled_at)
            _log_event(
                log_file,
                f"created={snapshot.name} source={source.name} global_step={receipt['global_step']} "
                f"lateness_seconds={lateness:.3f} sha256={receipt['snapshot_sha256']}",
            )
        except Exception as error:
            _log_event(log_file, f"snapshot failed error={type(error).__name__}: {error}")
        deadline = scheduled_at + float(interval_seconds)
        now = time.time()
        while deadline <= now:
            deadline += float(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--interval-seconds", type=float, default=900)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--owner-pid", type=int)
    args = parser.parse_args()
    run_watchdog(
        args.run_dir,
        interval_seconds=args.interval_seconds,
        stop_file=args.stop_file,
        log_file=args.log_file,
        owner_pid=args.owner_pid,
    )


if __name__ == "__main__":
    main()
