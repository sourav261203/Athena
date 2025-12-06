# backend/scoring.py
from .models import SwingMetrics


def _map_deviation_to_score(deg: float, good: float = 5.0, bad: float = 20.0) -> float:
    """
    Maps deviation in degrees to 0-100.
    <= good -> 100
    >= bad -> 0
    linear in between
    """
    if deg <= good:
        return 100.0
    if deg >= bad:
        return 0.0
    # linear interpolation
    return 100.0 * (bad - deg) / (bad - good)


def _map_rotation_to_score(deg: float, ideal: float = 80.0, tol: float = 20.0) -> float:
    """
    Ideal rotation ~80 degrees, tolerance +-20.
    """
    diff = abs(deg - ideal)
    if diff <= tol:
        return 100.0 * (tol - diff) / tol
    return 0.0


def compute_swing_score(metrics: SwingMetrics) -> float:
    backswing_score = _map_deviation_to_score(metrics.backswing_plane_deviation)
    downswing_score = _map_deviation_to_score(metrics.downswing_plane_deviation)
    stability_score = metrics.rotational_stability  # Already 0-100-ish

    rot_score = (
        _map_rotation_to_score(metrics.shoulder_turn_deg) * 0.6
        + _map_rotation_to_score(metrics.hip_turn_deg, ideal=45.0, tol=20.0) * 0.4
    )

    # Weighted final
    final_score = (
        0.4 * backswing_score
        + 0.4 * downswing_score
        + 0.1 * stability_score
        + 0.1 * rot_score
    )

    return round(final_score, 1)
