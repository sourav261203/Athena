# backend/metrics.py
from typing import List, Dict, Any, Tuple
import numpy as np

from .pose_estimator import get_landmark_xy

# Mediapipe pose indices (these are standard, but verify with docs)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_WRIST = 15
RIGHT_WRIST = 16


def angle_of_vector(v: np.ndarray) -> float:
    """
    Returns angle (in degrees) of vector v relative to horizontal axis.
    """
    if np.linalg.norm(v) == 0:
        return 0.0
    return float(np.degrees(np.arctan2(v[1], v[0])))


def compute_swing_plane_and_rotations(
    keypoints_per_frame: List[Dict[str, Any]],
    start_idx: int,
    end_idx: int,
) -> Tuple[float, float, float, float, float]:
    """
    Returns:
        backswing_plane_deviation
        downswing_plane_deviation
        rotational_stability
        shoulder_turn_deg
        hip_turn_deg
    """

    # Use setup frame (start_idx) as reference
    setup = keypoints_per_frame[start_idx]
    setup_lms = setup["pose_landmarks"]

    if setup_lms is None:
        # default safe values
        return 20.0, 20.0, 50.0, 60.0, 40.0

    # Ideal swing plane: line from approximate ball position to hands.
    # We'll simplify: use shoulder midpoint -> wrist midpoint at setup.
    shoulder_mid = (
        get_landmark_xy(setup_lms, LEFT_SHOULDER)
        + get_landmark_xy(setup_lms, RIGHT_SHOULDER)
    ) / 2.0
    wrist_mid = (
        get_landmark_xy(setup_lms, LEFT_WRIST)
        + get_landmark_xy(setup_lms, RIGHT_WRIST)
    ) / 2.0

    plane_vec = wrist_mid - shoulder_mid
    ideal_plane_angle = angle_of_vector(plane_vec)

    # Now for all frames, track club/hand direction vs ideal plane.
    backswing_angles = []
    downswing_angles = []

    # Define "top of backswing" as midpoint between start and end
    mid_idx = (start_idx + end_idx) // 2

    for i in range(start_idx, end_idx + 1):
        frame = keypoints_per_frame[i]
        lms = frame["pose_landmarks"]
        if lms is None:
            continue
        wrist_mid_i = (
            get_landmark_xy(lms, LEFT_WRIST) + get_landmark_xy(lms, RIGHT_WRIST)
        ) / 2.0
        vec = wrist_mid_i - shoulder_mid
        angle = angle_of_vector(vec)
        deviation = abs(angle - ideal_plane_angle)

        if i <= mid_idx:
            backswing_angles.append(deviation)
        else:
            downswing_angles.append(deviation)

    backswing_plane_deviation = float(np.mean(backswing_angles)) if backswing_angles else 20.0
    downswing_plane_deviation = float(np.mean(downswing_angles)) if downswing_angles else 20.0

    # Shoulder/hip rotation between setup and top of backswing
    top_frame = keypoints_per_frame[mid_idx]
    top_lms = top_frame["pose_landmarks"] or setup_lms

    def rotation_angle(lms, left_idx, right_idx):
        p_left = get_landmark_xy(lms, left_idx)
        p_right = get_landmark_xy(lms, right_idx)
        vec = p_right - p_left
        return angle_of_vector(vec)

    setup_shoulder_angle = rotation_angle(setup_lms, LEFT_SHOULDER, RIGHT_SHOULDER)
    top_shoulder_angle = rotation_angle(top_lms, LEFT_SHOULDER, RIGHT_SHOULDER)
    shoulder_turn_deg = abs(top_shoulder_angle - setup_shoulder_angle)

    setup_hip_angle = rotation_angle(setup_lms, LEFT_HIP, RIGHT_HIP)
    top_hip_angle = rotation_angle(top_lms, LEFT_HIP, RIGHT_HIP)
    hip_turn_deg = abs(top_hip_angle - setup_hip_angle)

    # Rotational stability: simple heuristic based on consistency of hip/shoulder relationship
    # throughout the swing.
    x_factor_values = []
    for i in range(start_idx, end_idx + 1):
        frame = keypoints_per_frame[i]
        lms = frame["pose_landmarks"]
        if lms is None:
            continue
        sh_angle = rotation_angle(lms, LEFT_SHOULDER, RIGHT_SHOULDER)
        hip_angle = rotation_angle(lms, LEFT_HIP, RIGHT_HIP)
        x_factor_values.append(abs(sh_angle - hip_angle))

    if x_factor_values:
        x_factor_variation = np.std(x_factor_values)
    else:
        x_factor_variation = 10.0

    # Lower variation = more stable
    rotational_stability = float(max(0.0, 100.0 - x_factor_variation * 5.0))

    return (
        backswing_plane_deviation,
        downswing_plane_deviation,
        rotational_stability,
        shoulder_turn_deg,
        hip_turn_deg,
    )
