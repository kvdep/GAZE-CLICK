import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.multisource_video_data import extract_dataset_subject_ids
from gaze_pipeline.training_checkpoint import SubjectBalancedStatefulSampler


class _DummyConcat:
    def __init__(self, datasets):
        self.datasets = datasets


class _DummyEveRec:
    def __init__(self, subject_dir: Path, n: int):
        self.folder = subject_dir / "rec01"
        self.windows = list(range(n))

    def __len__(self):
        return len(self.windows)


def test_subject_balanced_sampler_equalizes_skewed_subjects():
    # Subject A has 90 items, Subject B has 6 items, Subject C has 4 items.
    subjects = ["A"] * 90 + ["B"] * 6 + ["C"] * 4
    sampler = SubjectBalancedStatefulSampler(list(range(100)), subjects, seed=42, shuffle=True)

    order = list(sampler)
    assert len(order) == 100
    counts = Counter(subjects[i] for i in order)
    # In 100 draws across 3 subjects, counts must be within 1 (33 or 34 each).
    assert max(counts.values()) - min(counts.values()) <= 1
    # First 9 draws (3 rounds of 3 subjects) must contain each subject exactly 3 times.
    first_nine = Counter(subjects[i] for i in order[:9])
    assert first_nine == {"A": 3, "B": 3, "C": 3}


def test_subject_balanced_sampler_checkpoint_restore_continues_exact_order():
    subjects = ["s1"] * 10 + ["s2"] * 4 + ["s3"] * 6
    data = list(range(20))
    full_sampler = SubjectBalancedStatefulSampler(data, subjects, seed=7, shuffle=True)
    expected = list(full_sampler)

    resumed_sampler = SubjectBalancedStatefulSampler(data, subjects, seed=7, shuffle=True)
    it = iter(resumed_sampler)
    prefix = [next(it) for _ in range(7)]
    saved_state = resumed_sampler.state_dict()

    restored = SubjectBalancedStatefulSampler(data, subjects, seed=7, shuffle=True)
    restored.load_state_dict(saved_state)
    suffix = list(restored)
    assert prefix + suffix == expected


def test_extract_dataset_subject_ids_supports_eve_concat(tmp_path):
    rec_a = _DummyEveRec(tmp_path / "train01", 3)
    rec_b = _DummyEveRec(tmp_path / "train02", 2)
    ids = extract_dataset_subject_ids(_DummyConcat([rec_a, rec_b]))
    assert ids == ["train01", "train01", "train01", "train02", "train02"]
