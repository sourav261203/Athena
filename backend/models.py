# backend/models.py
from pydantic import BaseModel
from typing import List, Optional


class SwingMetrics(BaseModel):
    backswing_plane_deviation: float
    downswing_plane_deviation: float
    rotational_stability: float
    shoulder_turn_deg: float
    hip_turn_deg: float


class SwingFault(BaseModel):
    code: str               # e.g. "EARLY_EXTENSION"
    title: str              # e.g. "Early Extension"
    description: str
    severity: int           # 1-5


class SwingAnalysisResponse(BaseModel):
    session_id: str
    swing_score: float
    metrics: SwingMetrics
    faults: List[SwingFault]
    overlay_video_path: Optional[str] = None


class SessionSummary(BaseModel):
    session_id: str
    timestamp: str
    swing_score: float


class SessionDetail(BaseModel):
    session: SessionSummary
    metrics: SwingMetrics
    faults: List[SwingFault]
