import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from gaze_pipeline.multisource_video_data import PhotoGazeDataset
from gaze_pipeline.train_eve_peft import train_mixed_epoch
from gaze_pipeline.vision import FaceFrameUnavailableError


class MissingFaceExtractor:
    size = (24, 32)

    def __call__(self, _image):
        raise FaceFrameUnavailableError("test image has no detectable face")


class OneFaceMissExtractor:
    size = (24, 32)

    def __call__(self, image):
        if int(image.mean()) == 0:
            raise FaceFrameUnavailableError("test image has no detectable face")
        return {
            "patches": np.full((2, 24, 32, 3), 200, dtype=np.uint8),
            "masks": np.ones((2, 24, 32), dtype=np.uint8),
            "head_angles_rad": np.zeros(2, dtype=np.float32),
            "face_patch": np.full((24, 32, 3), 200, dtype=np.uint8),
        }


class TinyGazeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2))

    def forward(self, images, head_angles):
        return self.bias.expand(*images.shape[:3], 2)


def test_photo_face_miss_masks_gaze_target_and_preserves_sample_metadata(tmp_path):
    image_path = tmp_path / "sample.jpg"
    assert cv2.imwrite(str(image_path), np.full((48, 64, 3), 127, dtype=np.uint8))
    metadata = pd.DataFrame([{
        "image": image_path.name,
        "subject": "participant-01",
        "pitch": 0.1,
        "yaw": -0.2,
    }])
    dataset = PhotoGazeDataset(
        name="test-photo",
        metadata_path=metadata,
        image_root=tmp_path,
        image_path_column="image",
        subject_column="subject",
        pitch_column="pitch",
        yaw_column="yaw",
        extractor=MissingFaceExtractor(),
        split="train",
        subject_split={"train": ["participant-01"]},
    )

    sample = dataset[0]

    assert sample["images"].shape == (1, 2, 3, 24, 32)
    assert sample["faces"].shape == (1, 1, 3, 24, 32)
    assert sample["masks"].shape == (1, 2, 24, 32)
    assert not sample["valid"].any()
    assert not sample["face_detection_valid"].item()
    assert not sample["masks"].any()
    assert sample["head_angles"].shape == (1, 2, 2)
    assert not sample["head_angles"].any()
    np.testing.assert_allclose(sample["targets"].numpy()[0, 0], [0.1, -0.2], atol=1e-7)
    assert sample["recording"] == "test-photo:participant-01:0"
    assert sample["image_path"] == str(image_path)


def test_photo_face_miss_is_skipped_and_logged_by_mixed_trainer(tmp_path):
    missing_path = tmp_path / "missing.jpg"
    valid_path = tmp_path / "valid.jpg"
    assert cv2.imwrite(str(missing_path), np.zeros((48, 64, 3), dtype=np.uint8))
    assert cv2.imwrite(str(valid_path), np.full((48, 64, 3), 255, dtype=np.uint8))
    metadata = pd.DataFrame([
        {"image": missing_path.name, "subject": "participant-01", "pitch": 0.1, "yaw": -0.2},
        {"image": valid_path.name, "subject": "participant-02", "pitch": -0.1, "yaw": 0.2},
    ])
    dataset = PhotoGazeDataset(
        name="test-photo",
        metadata_path=metadata,
        image_root=tmp_path,
        image_path_column="image",
        subject_column="subject",
        pitch_column="pitch",
        yaw_column="yaw",
        extractor=OneFaceMissExtractor(),
        split="train",
        subject_split={"train": ["participant-01", "participant-02"]},
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    model = TinyGazeModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    metrics_path = tmp_path / "train_metrics.csv"

    result = train_mixed_epoch(
        model=model,
        loaders={"test-photo": loader},
        optimizer=optimizer,
        device=torch.device("cpu"),
        epoch=0,
        output_csv=metrics_path,
        source_mix={"test-photo": 1.0},
        steps=1,
        accumulation_steps=1,
        seed=11,
    )

    assert result["optimizer_steps"] == 1
    events = (tmp_path / "logs" / "train.log").read_text(encoding="utf-8")
    assert "MediaPipe_face_miss_recordings" in events
    assert "test-photo:participant-01:0" in events


def test_photo_gaze_augmentations_apply_to_both_eyes_and_face(tmp_path):
    valid_path = tmp_path / "valid.jpg"
    assert cv2.imwrite(str(valid_path), np.full((48, 64, 3), 200, dtype=np.uint8))
    metadata = pd.DataFrame([
        {"image": valid_path.name, "subject": "participant-01", "pitch": 0.1, "yaw": -0.2},
    ])
    aug_cfg = [{"name": "InvertImg", "params": {}, "enabled": True, "p": 1.0}]
    dataset = PhotoGazeDataset(
        name="test-photo",
        metadata_path=metadata,
        image_root=tmp_path,
        image_path_column="image",
        subject_column="subject",
        pitch_column="pitch",
        yaw_column="yaw",
        extractor=OneFaceMissExtractor(),
        split="train",
        subject_split={"train": ["participant-01"]},
        augmentation_configs=aug_cfg,
        max_augmentations=1,
    )
    sample = dataset[0]
    expected_val = (255 - 200) * (2.0 / 255.0) - 1.0
    assert sample["augmentation_names"] == "InvertImg"
    torch.testing.assert_close(sample["images"], torch.full_like(sample["images"], expected_val), atol=1e-4, rtol=0)
    torch.testing.assert_close(sample["faces"], torch.full_like(sample["faces"], expected_val), atol=1e-4, rtol=0)

