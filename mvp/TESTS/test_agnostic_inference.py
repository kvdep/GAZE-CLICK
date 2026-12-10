import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.agnostic_inference import AgnosticGazePipeline
from gaze_pipeline.inference_adapters.base import (
    AdapterBufferSpec,
    GazeInferenceAdapter,
    angles_to_vector_output,
    load_inference_adapter,
)
from gaze_pipeline.vision import CONTOURS, IRIS


class _DummyExtractor:
    """Deterministic lightweight extractor for unit-testing pipeline encapsulation without MediaPipe."""

    def __init__(self, size=(128, 128)):
        self.size = tuple(size)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        lm = np.zeros((478, 2), dtype=np.float64)
        lm[:, 0] = w * 0.5
        lm[:, 1] = h * 0.55
        theta = np.linspace(0.0, 2.0 * np.pi, len(CONTOURS["left"]), endpoint=False)
        for side, cx in (("left", w * 0.55), ("right", w * 0.45)):
            for idx, ang in zip(CONTOURS[side], theta):
                lm[idx] = [cx + 12.0 * np.cos(ang), h * 0.48 + 5.0 * np.sin(ang)]
        lm[IRIS["left"]] = [w * 0.55, h * 0.48]
        lm[IRIS["right"]] = [w * 0.45, h * 0.48]
        return {
            "patches": np.zeros((2, self.size[0], self.size[1], 4), dtype=np.uint8),
            "masks": np.zeros((2, self.size[0], self.size[1]), dtype=np.uint8),
            "face_patch": np.zeros((self.size[0], self.size[1], 3), dtype=np.uint8),
            "head_angles_rad": np.array([0.05, -0.03], dtype=np.float32),
            "head_rotation_cv": np.eye(3, dtype=np.float32),
            "landmarks_px": lm,
        }


def _write_temp_adapter(path: Path, *, window_length: int, requires_faces: bool, const_pitch: float, const_yaw: float):
    code = f'''
import torch
from gaze_pipeline.inference_adapters.base import AdapterBufferSpec, GazeInferenceAdapter, angles_to_vector_output

class _TempAdapter(GazeInferenceAdapter):
    def __init__(self, scale=1.0):
        self._scale = float(scale)
        self._spec = AdapterBufferSpec(
            window_length={window_length},
            num_streams=4,
            crop_size=(128, 128),
            requires_faces={requires_faces!r},
            model_label="temp_adapter",
        )

    @property
    def buffer_spec(self):
        return self._spec

    def predict_buffer(self, buffer_tensors):
        images = buffer_tensors["images"]
        if {requires_faces!r}:
            assert "faces" in buffer_tensors and buffer_tensors["faces"].shape[2] == 2
        else:
            assert "faces" not in buffer_tensors
        b, t, s = images.shape[:3]
        pred = torch.zeros((b, t, s, 2), dtype=torch.float32)
        pred[..., 0] = {const_pitch} * self._scale
        pred[..., 1] = {const_yaw} * self._scale
        return angles_to_vector_output(pred, buffer_tensors.get("norm_rotations"))

def create_adapter(**kwargs):
    return _TempAdapter(**kwargs)
'''
    path.write_text(code, encoding="utf-8")


def test_agnostic_pipeline_has_zero_hardcoded_model_imports():
    source = (MVP / "gaze_pipeline/agnostic_inference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = ("eyenet", "st_gaze", "video_model_zoo", "video_backbones", "ultralytics", "dgagaze", "eyetag", "stage")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            names = [a.name for a in node.names]
            joined = (mod + " " + " ".join(names)).lower()
            for bad in forbidden:
                assert bad not in joined, f"agnostic_inference.py must not import model-specific module {bad!r}"


def test_dynamic_adapter_loading_and_swapping_by_path_kwarg(tmp_path):
    adapter_a = tmp_path / "adapter_no_face.py"
    adapter_b = tmp_path / "adapter_with_face.py"
    _write_temp_adapter(adapter_a, window_length=3, requires_faces=False, const_pitch=0.10, const_yaw=-0.20)
    _write_temp_adapter(adapter_b, window_length=2, requires_faces=True, const_pitch=-0.15, const_yaw=0.25)

    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    ext = _DummyExtractor()

    pipe_a = AgnosticGazePipeline(extractor=ext, adapter_path=adapter_a, adapter_kwargs={"scale": 1.0})
    assert pipe_a.ring_buffer.capacity == 3
    assert pipe_a.ring_buffer.include_faces is False
    for step_idx in range(3):
        out_a = pipe_a.step([frame, frame], timestamp_sec=step_idx * 0.033)
        if step_idx < 2:
            assert out_a["prediction"] is None
        else:
            pred = out_a["prediction"]
            assert pred["gaze_vectors_cam"].shape == (4, 3)
            assert pred["sequence_vectors_cam"].shape == (3, 4, 3)
            norms = np.linalg.norm(pred["gaze_vectors_cam"], axis=-1)
            np.testing.assert_allclose(norms, np.ones(4), atol=1e-5)

    # Swap model purely via adapter_path kwarg — pipeline automatically switches capacity=2 & include_faces=True.
    pipe_b = AgnosticGazePipeline(extractor=ext, adapter_path=adapter_b, adapter_kwargs={"scale": 2.0})
    assert pipe_b.ring_buffer.capacity == 2
    assert pipe_b.ring_buffer.include_faces is True
    pipe_b.step([frame, frame], timestamp_sec=0.0)
    out_b = pipe_b.step([frame, frame], timestamp_sec=0.033)
    assert out_b["prediction"] is not None
    np.testing.assert_allclose(out_b["prediction"]["gaze_angles_norm_rad"][0], [-0.30, 0.50], atol=1e-5)


def test_angles_to_vector_output_applies_inverse_rotation_R_norm_T():
    theta = 0.3
    R = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]], dtype=np.float32)
    pred = torch.zeros((1, 2, 4, 2), dtype=torch.float32)  # (0, 0) -> unit +z in normalized frame
    rots = torch.from_numpy(np.broadcast_to(R, (1, 2, 4, 3, 3)).copy())
    out = angles_to_vector_output(pred, rots)
    # R^T @ [0, 0, 1] = [-sin(theta), 0, cos(theta)]
    expected = np.array([-np.sin(theta), 0.0, np.cos(theta)], dtype=np.float32)
    np.testing.assert_allclose(out["gaze_vectors_cam"][0], expected, atol=1e-5)
