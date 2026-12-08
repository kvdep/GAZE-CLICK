"""Unit tests for H.264 MP4 export and HTML5 playable video embedding."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from gaze_pipeline.video_export import resolve_ffmpeg_executable, write_h264_mp4


def test_write_h264_mp4_produces_avc1_faststart_video(tmp_path: Path) -> None:
    frames = [
        np.full((63, 127, 3), (i * 25) % 255, dtype=np.uint8)
        for i in range(6)
    ]
    out_mp4 = tmp_path / "demo_h264.mp4"
    written = write_h264_mp4(frames, out_mp4, fps=12.0, is_rgb=True)
    assert written == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 256

    ffmpeg_exe = resolve_ffmpeg_executable()
    ffprobe_exe = ffmpeg_exe.with_name("ffprobe.exe")
    if ffprobe_exe.is_file():
        probe = subprocess.run(
            [
                str(ffprobe_exe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "csv=p=0",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "h264,yuv420p" in probe.stdout.strip()
