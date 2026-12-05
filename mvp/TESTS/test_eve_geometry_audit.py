import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.eve_geometry_audit import audit_timestamp_pairs, pair_nearest, project, triangulate

def test_pair_nearest():
    assert pair_nearest(np.array([1, 9, 21]), np.array([0, 10, 20])).tolist() == [0, 1, 2]


def test_audit_timestamp_pairs_reports_tolerance_and_duplicate_rejections():
    missed = audit_timestamp_pairs(
        np.array([0, 100, 200, 300, 400]),
        np.array([0, 200, 300, 400]),
    )
    assert missed.loc[1, "reason"] == "timestamp_delta_exceeds_tolerance"
    assert missed.loc[1, "absolute_delta"] == 100
    assert missed.loc[1, "tolerance"] == 50

    reused = audit_timestamp_pairs(
        np.array([0, 100, 200]),
        np.array([50, 150, 250]),
    )
    assert reused["reason"].tolist() == ["accepted", "right_frame_reused", "accepted"]


def test_audit_timestamp_pairs_reports_invalid_head_pose():
    result = audit_timestamp_pairs(
        np.array([0, 100, 200]),
        np.array([0, 100, 200]),
        left_head_valid=np.array([True, False, True]),
    )
    assert result["reason"].tolist() == ["accepted", "invalid_head_pose", "accepted"]

def test_stereo_projection_round_trip():
    P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = np.hstack((np.eye(3), np.array([[-1.0], [0.0], [0.0]])))
    point = np.array([0.2, 0.3, 5.0])
    np.testing.assert_allclose(triangulate(P1, P2, project(P1, point), project(P2, point)), point, atol=1e-10)
