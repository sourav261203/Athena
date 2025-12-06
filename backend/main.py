# backend/main.py
import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import List

import cv2

from .pose_estimator import PoseEstimator
from .swing_detection import detect_swing_start_end
from .metrics import compute_swing_plane_and_rotations
from .scoring import compute_swing_score
from .fault_detection import detect_faults
from .models import SwingAnalysisResponse, SessionSummary, SessionDetail, SwingMetrics
from .storage import save_session, list_sessions, get_session

app = FastAPI(title="SmartSwing API")

# Create tmp dir for uploads and overlays
os.makedirs("uploads", exist_ok=True)
os.makedirs("overlays", exist_ok=True)

pose_estimator = PoseEstimator()


@app.post("/analyze", response_model=SwingAnalysisResponse)
async def analyze_swing(video: UploadFile = File(...)):
    # 1. Save uploaded video
    ext = os.path.splitext(video.filename)[1] or ".mp4"
    video_id = str(uuid.uuid4())
    video_path = os.path.join("uploads", video_id + ext)

    with open(video_path, "wb") as f:
        f.write(await video.read())

    # 2. Extract keypoints
    keypoints_per_frame, fps = pose_estimator.extract_keypoints_from_video(video_path)

    if not keypoints_per_frame:
        raise HTTPException(status_code=400, detail="Could not read video frames")

    # 3. Detect swing start/end
    start_idx, end_idx = detect_swing_start_end(keypoints_per_frame)

    # 4. Compute metrics
    (
        backswing_plane_deviation,
        downswing_plane_deviation,
        rotational_stability,
        shoulder_turn_deg,
        hip_turn_deg,
    ) = compute_swing_plane_and_rotations(
        keypoints_per_frame, start_idx, end_idx
    )

    metrics = SwingMetrics(
        backswing_plane_deviation=backswing_plane_deviation,
        downswing_plane_deviation=downswing_plane_deviation,
        rotational_stability=rotational_stability,
        shoulder_turn_deg=shoulder_turn_deg,
        hip_turn_deg=hip_turn_deg,
    )

    # 5. Compute score
    swing_score = compute_swing_score(metrics)

    # 6. Detect faults
    faults = detect_faults(metrics)

    # 7. Optional: Create simple overlay video with swing plane line
    overlay_path = _create_overlay_video(video_path, start_idx, end_idx)

    # 8. Save session
    session_id = save_session(swing_score, metrics, faults)

    return SwingAnalysisResponse(
        session_id=session_id,
        swing_score=swing_score,
        metrics=metrics,
        faults=faults,
        overlay_video_path=overlay_path,
    )


def _create_overlay_video(video_path: str, start_idx: int, end_idx: int) -> str:
    """
    Very simple overlay: draws a line on each frame in swing segment.
    For real use, you’d use the actual plane and path.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join("overlays", os.path.basename(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if start_idx <= frame_idx <= end_idx:
            # Draw a placeholder swing plane line (diagonal)
            pt1 = (int(width * 0.2), int(height * 0.8))
            pt2 = (int(width * 0.8), int(height * 0.2))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return out_path


@app.get("/sessions", response_model=List[SessionSummary])
async def list_swing_sessions():
    return list_sessions()


@app.get("/sessions/{session_id}", response_model=SessionDetail)
async def get_swing_session(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session
