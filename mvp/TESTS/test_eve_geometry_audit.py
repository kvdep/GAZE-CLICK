import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.eve_geometry_audit import pair_nearest, project, triangulate

def test_pair_nearest():
    assert pair_nearest(np.array([1, 9, 21]), np.array([0, 10, 20])).tolist() == [0, 1, 2]

def test_stereo_projection_round_trip():
    P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = np.hstack((np.eye(3), np.array([[-1.0], [0.0], [0.0]])))
    point = np.array([0.2, 0.3, 5.0])
    np.testing.assert_allclose(triangulate(P1, P2, project(P1, point), project(P2, point)), point, atol=1e-10)
