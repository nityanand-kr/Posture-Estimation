"""Rule-based posture classification from COCO-17 pose keypoints."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import acos, degrees, hypot
from typing import Deque, Iterable, Optional, Sequence

STANDING = "Standing"
SITTING = "Sitting"
LYING = "Lying down"
BENDING = "Bending"
SQUATTING = "Squatting / Crouching"
UNKNOWN = "Unknown"

# COCO-17 keypoint indices.
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = range(5)
LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW = 5, 6, 7, 8
LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP = 9, 10, 11, 12
LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE = 13, 14, 15, 16


@dataclass(frozen=True)
class PostureResult:
    label: str
    confidence: float
    torso_angle: Optional[float]
    knee_angle: Optional[float]
    reason: str


def _point(keypoints: Sequence[Sequence[float]], index: int, threshold: float):
    point = keypoints[index]
    if len(point) < 3 or float(point[2]) < threshold:
        return None
    return float(point[0]), float(point[1])


def _midpoint(a, b):
    if a is None or b is None:
        return a or b
    return (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0


def _angle(a, vertex, c):
    if a is None or vertex is None or c is None:
        return None
    first = (a[0] - vertex[0], a[1] - vertex[1])
    second = (c[0] - vertex[0], c[1] - vertex[1])
    lengths = hypot(*first) * hypot(*second)
    if lengths == 0:
        return None
    cosine = max(-1.0, min(1.0, (first[0] * second[0] + first[1] * second[1]) / lengths))
    return degrees(acos(cosine))


def classify_posture(
    keypoints: Sequence[Sequence[float]],
    box: Sequence[float],
    *,
    keypoint_threshold: float = 0.25,
    min_person_height: int = 80,
    occluded_fraction: float = 0.0,
) -> PostureResult:
    """Classify one person. Angles use image geometry; camera tilt can bias them.

    ``occluded_fraction`` is an external estimate in [0, 1]; pose keypoints alone
    cannot reliably determine whether an unseen chair or floor supports the hips.
    """
    if len(box) != 4 or len(keypoints) < 17:
        return PostureResult(UNKNOWN, 0.0, None, None, "invalid_detection")
    x1, y1, x2, y2 = map(float, box)
    height = y2 - y1
    if height < min_person_height:
        return PostureResult(UNKNOWN, 0.0, None, None, "person_shorter_than_80px")
    if occluded_fraction > 0.5:
        return PostureResult(UNKNOWN, 0.0, None, None, "more_than_half_occluded")

    pts = [_point(keypoints, i, keypoint_threshold) for i in range(17)]
    shoulder = _midpoint(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER])
    hip = _midpoint(pts[LEFT_HIP], pts[RIGHT_HIP])
    knee = _midpoint(pts[LEFT_KNEE], pts[RIGHT_KNEE])
    ankle = _midpoint(pts[LEFT_ANKLE], pts[RIGHT_ANKLE])

    # 0 degrees is upright; 90 degrees is horizontal in image coordinates.
    torso_angle = None
    if shoulder is not None and hip is not None:
        torso_angle = degrees(acos(max(-1.0, min(1.0, abs(shoulder[1] - hip[1]) / max(hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]), 1e-6)))))
    knee_angles = [
        _angle(pts[LEFT_HIP], pts[LEFT_KNEE], pts[LEFT_ANKLE]),
        _angle(pts[RIGHT_HIP], pts[RIGHT_KNEE], pts[RIGHT_ANKLE]),
    ]
    visible_knees = [angle for angle in knee_angles if angle is not None]
    knee_angle = sum(visible_knees) / len(visible_knees) if visible_knees else None

    visible_count = sum(point is not None for point in pts)
    pose_quality = min(1.0, visible_count / 10.0)
    if torso_angle is None:
        return PostureResult(UNKNOWN, round(pose_quality * 0.25, 3), None, knee_angle, "torso_keypoints_missing")

    if torso_angle >= 55:
        label, margin, reason = LYING, min(1.0, (torso_angle - 45) / 45), "torso_near_horizontal"
    elif knee_angle is not None and knee_angle < 115:
        # Hip-to-knee vertical position distinguishes deep crouch from ordinary sitting
        # imperfectly; seat/support is not inferable from keypoints alone.
        hips_low = hip is not None and knee is not None and hip[1] >= knee[1]
        label = SQUATTING if hips_low else SITTING
        margin = min(1.0, (115 - knee_angle) / 55)
        reason = "deep_knee_flexion" if hips_low else "bent_knees"
    elif torso_angle >= 45 and (knee_angle is None or knee_angle >= 135):
        label, margin, reason = BENDING, min(1.0, (torso_angle - 35) / 45), "forward_torso_tilt_with_straighter_legs"
    elif torso_angle <= 35:
        label, margin, reason = STANDING, min(1.0, (40 - torso_angle) / 35), "upright_torso"
    else:
        label, margin, reason = (SITTING, 0.25, "ambiguous_torso_and_knee_angles")

    confidence = max(0.0, min(1.0, pose_quality * margin))
    return PostureResult(label, round(confidence, 3), torso_angle, knee_angle, reason)


class TemporalSmoother:
    """Majority-vote smoother that preserves Unknown when no usable label exists."""

    def __init__(self, window_size: int = 7):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self._labels: Deque[str] = deque(maxlen=window_size)

    def update(self, label: str) -> str:
        if label == UNKNOWN:
            return UNKNOWN
        self._labels.append(label)
        if not self._labels:
            return UNKNOWN
        counts = Counter(self._labels)
        return max(counts, key=lambda value: (counts[value], value))


def keypoint_angle(a, vertex, c):
    """Public helper used by unit tests and diagnostics."""
    return _angle(a, vertex, c)
