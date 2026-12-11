"""Unit tests for temperature-scaled dataset mixing formula in train_eve_peft."""
from __future__ import annotations

import math
import pytest

from gaze_pipeline.train_eve_peft import compute_source_mix


def test_uniform_when_temperature_zero():
    sizes = {"EVE": 80939, "MPIIFACEGAZE": 30498, "COLUMBIAGAZE": 4620}
    mix = compute_source_mix(sizes, temperature=0.0)
    assert math.isclose(sum(mix.values()), 1.0, rel_tol=1e-12)
    for k in sizes:
        assert math.isclose(mix[k], 1.0 / 3.0, rel_tol=1e-12)


def test_temperature_two_matches_arivazhagan_formula():
    sizes = {"EVE": 80939, "MPIIFACEGAZE": 30498, "COLUMBIAGAZE": 4620}
    mix = compute_source_mix(sizes, temperature=2.0)
    assert math.isclose(sum(mix.values()), 1.0, rel_tol=1e-12)
    # Exact sqrt ratios
    s_eve = math.sqrt(80939)
    s_mpii = math.sqrt(30498)
    s_col = math.sqrt(4620)
    tot = s_eve + s_mpii + s_col
    assert math.isclose(mix["EVE"], s_eve / tot, rel_tol=1e-12)
    assert math.isclose(mix["MPIIFACEGAZE"], s_mpii / tot, rel_tol=1e-12)
    assert math.isclose(mix["COLUMBIAGAZE"], s_col / tot, rel_tol=1e-12)
    assert mix["EVE"] > mix["MPIIFACEGAZE"] > mix["COLUMBIAGAZE"]


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        compute_source_mix({}, temperature=0.0)
    with pytest.raises(ValueError):
        compute_source_mix({"EVE": 10}, temperature=-1.0)
    with pytest.raises(ValueError):
        compute_source_mix({"EVE": 0}, temperature=2.0)
