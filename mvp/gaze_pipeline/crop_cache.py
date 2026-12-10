"""Deterministic SQLite + zlib crop cache on D: drive for MediaPipe eye/face crops."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np


_HEADER_STRUCT = struct.Struct("<BHH")  # frame_valid (uint8), height (uint16), width (uint16)


class SQLiteCropCache:
    """Persistent compressed cache of pre-augmentation MediaPipe/W-normalized eye & face crops."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS crops (key TEXT PRIMARY KEY, payload BLOB NOT NULL)"
        )
        self._conn.commit()
        self._pending_writes = 0

    def get(self, key: str) -> dict[str, object] | None:
        row = self._conn.execute("SELECT payload FROM crops WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return _unpack_crop(row[0])

    def put(self, key: str, sample: dict[str, object], *, commit_every: int = 32) -> None:
        blob = _pack_crop(sample)
        self._conn.execute(
            "INSERT OR REPLACE INTO crops (key, payload) VALUES (?, ?)",
            (key, sqlite3.Binary(blob)),
        )
        self._pending_writes += 1
        if self._pending_writes >= commit_every:
            self._conn.commit()
            self._pending_writes = 0

    def flush(self) -> None:
        if self._pending_writes:
            self._conn.commit()
            self._pending_writes = 0

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM crops").fetchone()[0])

    def close(self) -> None:
        self.flush()
        self._conn.close()


def _pack_crop(sample: dict[str, object]) -> bytes:
    patches = np.ascontiguousarray(sample["patches"], dtype=np.uint8)
    face = np.ascontiguousarray(sample["face_patch"], dtype=np.uint8)
    masks = np.ascontiguousarray(sample["masks"], dtype=np.uint8)
    head = np.ascontiguousarray(sample["head_angles"], dtype=np.float32)
    r_norms = np.ascontiguousarray(sample["r_norms"], dtype=np.float32)
    valid = 1 if bool(sample["frame_valid"]) else 0

    if patches.ndim != 4 or patches.shape[0] != 2 or patches.shape[3] != 3:
        raise ValueError(f"Expected patches shape (2, H, W, 3), got {patches.shape}")
    height, width = int(patches.shape[1]), int(patches.shape[2])
    if face.shape != (height, width, 3) or masks.shape != (2, height, width):
        raise ValueError("Mismatched face/mask spatial dimensions in crop cache")
    if head.shape != (2, 2) or r_norms.shape != (2, 3, 3):
        raise ValueError(f"Unexpected head/r_norms shapes: {head.shape}, {r_norms.shape}")

    raw = (
        _HEADER_STRUCT.pack(valid, height, width)
        + head.tobytes()
        + r_norms.tobytes()
        + patches.tobytes()
        + face.tobytes()
        + masks.tobytes()
    )
    eye_centers = sample.get("eye_centers_cam_mm")
    if eye_centers is not None:
        centers_arr = np.ascontiguousarray(eye_centers, dtype=np.float32)
        if centers_arr.shape != (2, 3):
            raise ValueError(f"Expected eye_centers_cam_mm shape (2, 3), got {centers_arr.shape}")
        raw += centers_arr.tobytes()
    return zlib.compress(raw, level=1)


def _unpack_crop(blob: bytes) -> dict[str, object]:
    raw = memoryview(zlib.decompress(blob))
    valid, height, width = _HEADER_STRUCT.unpack_from(raw, 0)
    offset = _HEADER_STRUCT.size

    head = np.frombuffer(raw, dtype=np.float32, count=4, offset=offset).reshape(2, 2).copy()
    offset += 4 * 4
    r_norms = np.frombuffer(raw, dtype=np.float32, count=18, offset=offset).reshape(2, 3, 3).copy()
    offset += 18 * 4
    n_patches = 2 * height * width * 3
    patches = np.frombuffer(raw, dtype=np.uint8, count=n_patches, offset=offset).reshape(2, height, width, 3).copy()
    offset += n_patches
    n_face = height * width * 3
    face = np.frombuffer(raw, dtype=np.uint8, count=n_face, offset=offset).reshape(height, width, 3).copy()
    offset += n_face
    n_masks = 2 * height * width
    masks = np.frombuffer(raw, dtype=np.uint8, count=n_masks, offset=offset).reshape(2, height, width).copy()
    offset += n_masks

    out: dict[str, object] = {
        "frame_valid": bool(valid),
        "head_angles": head,
        "r_norms": r_norms,
        "patches": patches,
        "face_patch": face,
        "masks": masks,
    }
    if len(raw) - offset >= 6 * 4:
        out["eye_centers_cam_mm"] = (
            np.frombuffer(raw, dtype=np.float32, count=6, offset=offset).reshape(2, 3).copy()
        )
    return out
