"""Playable H.264 MP4 export and inline Jupyter HTML5 video rendering."""

from __future__ import annotations

import base64
import html
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DEFAULT_FFMPEG = Path(r"D:\Programs\ffmpeg\bin\ffmpeg.exe")


def resolve_ffmpeg_executable() -> Path:
    if DEFAULT_FFMPEG.is_file():
        return DEFAULT_FFMPEG
    located = shutil.which("ffmpeg")
    if located:
        return Path(located)
    raise FileNotFoundError("ffmpeg executable with libx264 not found")


def _pad_even_frame(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        frame_bgr = cv2.copyMakeBorder(
            frame_bgr, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REPLICATE
        )
    return frame_bgr


def write_h264_mp4(
    frames: Iterable[np.ndarray],
    output_path: str | Path,
    fps: float = 15.0,
    is_rgb: bool = True,
) -> Path:
    """Encode image frames to browser/VS Code playable H.264 YUV420p MP4 with faststart."""
    frame_list = [np.asarray(f) for f in frames]
    if not frame_list:
        raise ValueError("Cannot write video from empty frame sequence")
    if float(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_path.with_suffix(".raw.mp4")

    first = frame_list[0]
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 frames, got shape {first.shape}")

    prepared_bgr = []
    for frame in frame_list:
        arr = np.asarray(frame, dtype=np.uint8)
        if is_rgb:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        prepared_bgr.append(_pad_even_frame(arr))

    h, w = prepared_bgr[0].shape[:2]
    writer = cv2.VideoWriter(
        str(raw_tmp),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {raw_tmp}")
    try:
        for frame_bgr in prepared_bgr:
            if frame_bgr.shape[:2] != (h, w):
                frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame_bgr)
    finally:
        writer.release()

    ffmpeg_exe = resolve_ffmpeg_executable()
    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-i",
        str(raw_tmp),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if raw_tmp.exists():
        raw_tmp.unlink()
    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg H.264 transcode failed ({proc.returncode}): {proc.stderr[-500:]}")
    return out_path


def display_playable_video(
    video_path: str | Path,
    title: str = "",
    width: int = 720,
    autoplay: bool = False,
) -> None:
    """Display an inline clickable HTML5 H.264 video player plus file link inside Jupyter."""
    from IPython.display import HTML, display

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    caption = f"<div><b>{html.escape(title)}</b></div>" if title else ""
    autoplay_attr = "autoplay muted " if autoplay else ""
    uri = path.resolve().as_uri()
    markup = (
        f'<div style="margin:8px 0;">'
        f"{caption}"
        f'<video controls loop {autoplay_attr}playsinline preload="metadata" '
        f'style="max-width:{int(width)}px; width:100%; border:1px solid #555; border-radius:6px; background:#000;">'
        f'<source src="data:video/mp4;base64,{encoded}" type="video/mp4">'
        f"</video>"
        f'<div style="font-size:12px; margin-top:4px;">'
        f'<a href="{html.escape(uri)}" target="_blank">{html.escape(str(path))}</a>'
        f" ({path.stat().st_size // 1024} KB)"
        f"</div></div>"
    )
    display(HTML(markup))
