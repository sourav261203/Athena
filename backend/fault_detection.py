# backend/fault_detection.py
from typing import List
from .models import SwingMetrics, SwingFault


def detect_faults(metrics: SwingMetrics) -> List[SwingFault]:
    faults: List[SwingFault] = []

    # Early Extension - we don't explicitly compute hip distance here,
    # but we can proxy: low rotational stability often correlates.
    if metrics.rotational_stability < 60:
        faults.append(
            SwingFault(
                code="EARLY_EXTENSION",
                title="Possible Early Extension",
                description=(
                    "Your hip and spine angles are not very stable during the swing. "
                    "This often indicates early extension (hips moving toward the ball). "
                    "Try keeping your backside against an imaginary wall through impact."
                ),
                severity=3,
            )
        )

    # Over-the-top – large downswing deviation
    if metrics.downswing_plane_deviation > 12:
        faults.append(
            SwingFault(
                code="OVER_THE_TOP",
                title="Over-the-top Downswing",
                description=(
                    "Your downswing club path deviates significantly from the setup plane. "
                    "This is a common 'over-the-top' move causing slices or pulls. "
                    "Try feeling the club drop more from the inside on the downswing."
                ),
                severity=4,
            )
        )

    # Lack of shoulder turn
    if metrics.shoulder_turn_deg < 60:
        faults.append(
            SwingFault(
                code="LACK_OF_SHOULDER_TURN",
                title="Limited Shoulder Turn",
                description=(
                    "Your backswing shoulder turn appears limited. "
                    "More rotation can help generate power and consistency."
                ),
                severity=2,
            )
        )

    # Hip turn too small/tight
    if metrics.hip_turn_deg < 30:
        faults.append(
            SwingFault(
                code="LACK_OF_HIP_ROTATION",
                title="Limited Hip Rotation",
                description=(
                    "Your hips may not be rotating enough. "
                    "Focus on turning your belt buckle away from the target in the backswing."
                ),
                severity=2,
            )
        )

    return faults
