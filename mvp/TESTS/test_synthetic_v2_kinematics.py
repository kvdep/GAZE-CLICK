"""Unit tests for UE5 MetaHuman v2 kinematics, fixed M_cranial.T math, ballistic saccades, and asymmetric blinks."""
import math
import sys
from pathlib import Path

import numpy as np

V2_DIR = Path(__file__).resolve().parents[2] / "DATA" / "SYNTHETIC_OWN" / "v2_generator"
sys.path.insert(0, str(V2_DIR))

from kinematics_v2 import (
    MH_NEUTRAL_ANCHORS,
    build_v2_take_payload,
    camera_intrinsics_from_filmback,
    generate_asymmetric_blinks,
    generate_ballistic_gaze_trajectory,
    load_v2_config,
    ue_rotator_to_matrix,
)


def test_ue_rotator_inverse_transform_compensates_head_turn_correctly():
    # MetaHuman stands facing +Y; viewer-right is +X.
    # Head rotates by UE yaw = +25 deg -> nose (0, 1, 0) @ M points toward -X (viewer-left by -25 deg).
    M = ue_rotator_to_matrix(0.0, 25.0, 0.0)
    nose_world = np.array([0.0, 1.0, 0.0]) @ M
    assert nose_world[0] < -0.40  # -sin(25 deg) = -0.4226

    # Target straight ahead in world space along +Y: v_world = (0, 75, 0)
    # To keep looking at straight-ahead target while head turned viewer-left (-25 deg),
    # eyes MUST rotate +25 deg toward viewer-right (+X in head local frame)!
    v_world = np.array([0.0, 75.0, 0.0])
    v_local_fixed = v_world @ M.T
    eye_yaw_fixed = math.degrees(math.atan2(v_local_fixed[0], v_local_fixed[1]))
    assert abs(eye_yaw_fixed - 25.0) < 1e-6

    # Verify round-trip identity: (v_local @ M) @ M.T == v_local
    v_roundtrip = (v_local_fixed @ M) @ M.T
    assert np.allclose(v_roundtrip, v_local_fixed, atol=1e-9)


def test_ballistic_saccades_and_asymmetric_blinks_from_config():
    cfg = load_v2_config()
    rng = np.random.default_rng(123)

    gaze = generate_ballistic_gaze_trajectory(720, 60.0, cfg, rng, mode_override="ballistic_saccade_fixation")
    assert gaze["mode"] == "ballistic_saccade_fixation"
    assert float(np.max(gaze["velocity_deg_s"])) >= 220.0
    assert int(np.sum(gaze["is_saccade"])) >= 10
    # Fixations must dominate (> 70% of frames) with sharp saccadic jumps between them
    assert float(np.mean(gaze["is_saccade"] == 0)) > 0.70

    bl, br = generate_asymmetric_blinks(720, 60.0, cfg, rng)
    assert bl.shape == (720,) and br.shape == (720,)
    assert float(np.max(bl)) >= 0.45
    assert float(np.min(bl)) >= 0.0 and float(np.max(bl)) <= 1.0


def test_all_eight_metahumans_build_valid_v2_payloads_with_synced_optics():
    cfg = load_v2_config()
    K = camera_intrinsics_from_filmback(28.0, 36.0, 20.25, 1280, 720)
    assert abs(K[0, 0] - (28.0 / 36.0) * 1280.0) < 1e-6
    assert abs(K[1, 1] - (28.0 / 20.25) * 720.0) < 1e-6

    for idx, subject in enumerate(sorted(MH_NEUTRAL_ANCHORS)):
        payload = build_v2_take_payload(subject, cfg, seed=100 + idx, duration_sec=4.0)
        assert payload["subject"] == subject
        assert payload["num_frames_active"] == 240
        assert payload["num_frames_total"] == 250
        assert len(payload["channels"]["CTRL_C_eye.X"]) == 250
        assert len(payload["target_world_ue_active"]) == 240
        assert payload["diagnostics"]["max_saccade_vel_deg_s"] > 50.0
