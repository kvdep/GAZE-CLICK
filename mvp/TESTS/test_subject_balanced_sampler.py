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


def test_default_source_mix_is_equal_four_way_without_still():
    from gaze_pipeline.train_eve_peft import DEFAULT_SOURCE_MIX, EXCLUDED_SOURCES, build_source_schedule

    assert set(DEFAULT_SOURCE_MIX) == {"EVE", "SYNTHETIC_OWN_VIDEO", "MPIIFACEGAZE", "COLUMBIAGAZE"}
    assert "SYNTHETIC_OWN_STILL" not in DEFAULT_SOURCE_MIX
    assert "SYNTHETIC_OWN_STILL" in EXCLUDED_SOURCES
    assert all(abs(weight - 0.25) < 1e-9 for weight in DEFAULT_SOURCE_MIX.values())
    _, quotas = build_source_schedule(DEFAULT_SOURCE_MIX, steps=400, seed=42)
    assert quotas == {"EVE": 100, "SYNTHETIC_OWN_VIDEO": 100, "MPIIFACEGAZE": 100, "COLUMBIAGAZE": 100}


def test_select_subject_balanced_indices_covers_all_subjects_in_every_prefix(tmp_path):
    from gaze_pipeline.train_eve_peft import _select_subject_balanced_indices

    class _LenConcat(_DummyConcat):
        def __len__(self):
            return sum(len(d) for d in self.datasets)

    # 3 subjects with heavily skewed sizes (100, 100, 100) like EVE val01/val02/val03
    ds = _LenConcat([
        _DummyEveRec(tmp_path / "val01", 100),
        _DummyEveRec(tmp_path / "val02", 100),
        _DummyEveRec(tmp_path / "val03", 100),
    ])
    subj_ids = extract_dataset_subject_ids(ds)
    selected = _select_subject_balanced_indices(ds, 30)
    assert len(selected) == 30
    assert len(set(selected)) == 30
    total_counts = Counter(subj_ids[i] for i in selected)
    assert total_counts == {"val01": 10, "val02": 10, "val03": 10}
    # Even a small prefix (first 9 items) must cover all 3 subjects equally!
    prefix_counts = Counter(subj_ids[i] for i in selected[:9])
    assert prefix_counts == {"val01": 3, "val02": 3, "val03": 3}

