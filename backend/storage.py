# backend/storage.py
from typing import Dict
import uuid
from datetime import datetime

from .models import SwingMetrics, SwingFault, SessionSummary, SessionDetail

_sessions: Dict[str, SessionDetail] = {}


def save_session(
    swing_score: float,
    metrics: SwingMetrics,
    faults: list[SwingFault],
) -> str:
    session_id = str(uuid.uuid4())
    summary = SessionSummary(
        session_id=session_id,
        timestamp=datetime.utcnow().isoformat(),
        swing_score=swing_score,
    )
    detail = SessionDetail(
        session=summary,
        metrics=metrics,
        faults=faults,
    )
    _sessions[session_id] = detail
    return session_id


def list_sessions() -> list[SessionSummary]:
    return [d.session for d in _sessions.values()]


def get_session(session_id: str) -> SessionDetail | None:
    return _sessions.get(session_id)
