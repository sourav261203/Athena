# backend/pose_estimator.py
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple

import mediapipe as mp

mp_pose = mp.solutions.pose


class PoseEstimator:
    def __init__(self):
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract_keypoints_from_video(self, video_path: str) -> Tuple[List[Dict[str, Any]], float]:
        """
        Returns:
            keypoints_per_frame: list of dicts containing landmarks per frame
            fps: frames per second of video
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        keypoints_per_frame = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.pose.process(image_rgb)

            frame_dict = {
                "pose_landmarks": None,
            }

            if result.pose_landmarks:
                landmarks = result.pose_landmarks.landmark
                frame_dict["pose_landmarks"] = [
                    {
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility,
                    }
                    for lm in landmarks
                ]

            keypoints_per_frame.append(frame_dict)

        cap.release()
        return keypoints_per_frame, fps


def get_landmark_xy(landmarks, index, frame_width=1.0, frame_height=1.0):
    """
    Convert normalized mediapipe coords to pixel-ish coords (or keep normalized).
    For simplicity in metrics we usually treat them as normalized [0,1].
    """
    if landmarks is None:
        return None
    lm = landmarks[index]
    return np.array([lm["x"], lm["y"]], dtype=float)
