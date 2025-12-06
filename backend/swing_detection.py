# backend/swing_detection.py
from typing import Tuple, List, Dict, Any
import numpy as np

HAND_LM_INDEXES = [15, 16]  # Mediapipe Pose: left/right wrist indices


def detect_swing_start_end(
    keypoints_per_frame: List[Dict[str, Any]],
    motion_threshold: float = 0.01,
    min_swing_frames: int = 10,
) -> Tuple[int, int]:
    """
    Detect rough start and end frame indexes of the swing.
    Approach:
    - Look at wrist movement across frames.
    - Start: first frame where motion rises above threshold after stillness.
    - End: last frame where motion drops below threshold after activity.
    """

    if len(keypoints_per_frame) < 3:
        return 0, max(0, len(keypoints_per_frame) - 1)

    # Compute per-frame "hand speed"
    speeds = []
    prev_positions = None

    for frame in keypoints_per_frame:
        lms = frame["pose_landmarks"]
        if lms is None:
            speeds.append(0.0)
            continue

        # Average of both wrists (if available)
        pts = []
        for idx in HAND_LM_INDEXES:
            if idx < len(lms):
                pts.append(np.array([lms[idx]["x"], lms[idx]["y"]], dtype=float))
        if not pts:
            speeds.append(0.0)
            continue
        current_pos = np.mean(pts, axis=0)

        if prev_positions is None:
            speeds.append(0.0)
            prev_positions = current_pos
            continue

        speed = float(np.linalg.norm(current_pos - prev_positions))
        speeds.append(speed)
        prev_positions = current_pos

    speeds = np.array(speeds)

    # Normalize
    if speeds.max() > 0:
        speeds = speeds / speeds.max()

    # Detect frames where motion is "high"
    active = speeds > motion_threshold

    # Find first continuous active zone
    start_idx = 0
    end_idx = len(speeds) - 1

    # Find start
    for i in range(1, len(active)):
        if active[i] and not active[i - 1]:
            start_idx = i
            break

    # Find end
    for i in range(len(active) - 2, -1, -1):
        if active[i] and not active[i + 1]:
            end_idx = i + 1
            break

    if end_idx - start_idx < min_swing_frames:
        # Fallback: full sequence
        start_idx, end_idx = 0, len(speeds) - 1

    return start_idx, end_idx
