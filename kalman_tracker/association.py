import numpy as np

from scipy.optimize import linear_sum_assignment

from .detection import Detection
from .track import Track

def iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Intersection coordinates
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    # Intersection dimensions
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    intersection = width * height

    # Individual bounding-box areas
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    # Combined area
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union

def associate(
    tracks: list[Track],
    detections: list[Detection],
    *,
    iou_threshold: float = 0.3,
) -> tuple[dict[int, int], list[int], list[int]]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(
            "iou_threshold must be greater than 0 and at most 1."
        )

    num_tracks = len(tracks)
    num_detections = len(detections)

    scores = np.zeros(
        (num_tracks, num_detections),
        dtype=np.float64,
    )

    # Prioritize the number of eligible matches.
    match_bonus = min(num_tracks, num_detections) + 1

    for track_index, track in enumerate(tracks):
        predicted_box = track.bounding_box

        for detection_index, detection in enumerate(detections):
            # Only associate objects of the same class
            if track.class_id != detection.class_id:
                continue

            overlap = iou(
                predicted_box,
                detection.bounding_box,
            )

            if overlap >= iou_threshold:
                scores[track_index, detection_index] = (
                    match_bonus + overlap
                )

    # Solve the one-to-one assignment problem
    rows, columns = linear_sum_assignment(
        scores,
        maximize=True,
    )

    # Discard assignments that failed our eligibility checks.
    matches = {
        int(row): int(column)
        for row, column in zip(rows, columns)
        if scores[row, column] > 0
    }

    unmatched_tracks = sorted(
        set(range(num_tracks)) - matches.keys()
    )

    unmatched_detections = sorted(
        set(range(num_detections)) - set(matches.values())
    )

    return matches, unmatched_tracks, unmatched_detections
