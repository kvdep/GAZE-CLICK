import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'docs/augmentation/scripts'))
from eye_measurements import relative_iris


def test_relative_position_and_similarity_invariance():
    points = np.array([[4., 3.], [0., 0.], [10., 0.]])
    np.testing.assert_allclose(relative_iris(points), [-.1, .3])
    rotation = np.array([[0., -1.], [1., 0.]])
    moved = 3 * (points @ rotation.T) + [17., -9.]
    np.testing.assert_allclose(relative_iris(moved), relative_iris(points), atol=1e-12)


def test_degenerate_and_malformed_points():
    assert np.isnan(relative_iris([[0, 0], [1, 1], [1, 1]])).all()
    with pytest.raises(ValueError):
        relative_iris([[0, 0], [1, 1]])
