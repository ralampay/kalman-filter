from collections.abc import Sequence

import numpy as np

from mlx.modes.object_detection.tracking.models import (
    BoundingBox,
    TrackingDetection,
    TrackingFrameResult,
    TrackResult,
    TrackStatus,
)

from .config import KalmanFilterConfig
from .detection import Detection
from .track import Track
from .tracker import KalmanTracker

def to_detection(
    detection: TrackingDetection,
) -> Detection:
    return Detection(
        bounding_box=detection.bounding_box.as_xyxy(),
        class_id=detection.class_id,
        confidence=detection.confidence,
        label=detection.label,
    )

def to_result(track: Track) -> TrackResult:
    return TrackResult(
        track_id=track.track_id,
        bounding_box=BoundingBox(*track.bounding_box),
        confidence=track.confidence,
        class_id=track.class_id,
        label=track.label,
        status=TrackStatus(track.status.value),
        hits=track.hits,
        missing_frames=track.missing_frames,
        last_seen_frame=track.last_seen_frame,
    )

class MLXKalmanTracker:
    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        min_hits: int = 3,
        max_age: int = 30,
        kalman: dict | None = None,
    ):
        if kalman is None:
            kalman = {}

        if not isinstance(kalman, dict):
            raise ValueError(
                "kalman must be a JSON object."
            )

        kalman_config = KalmanFilterConfig(**kalman)

        self._tracker = KalmanTracker(
            iou_threshold=iou_threshold,
            min_hits=min_hits,
            max_age=max_age,
            kalman_config=kalman_config,
        )

    def update(
        self,
        *,
        frame_index: int,
        detections: Sequence[TrackingDetection],
        frame: np.ndarray | None = None,
    ) -> TrackingFrameResult:
        # Translate MLX detections
        observations = [
            to_detection(detection)
            for detection in detections
        ]

        # Execute our tracking algorithm
        tracks = self._tracker.update(
            frame_index=frame_index,
            detections=observations,
        )

        # Return immutable MLX snapshots
        return TrackingFrameResult(
            frame_index=frame_index,
            tracks=tuple(
                to_result(track)
                for track in tracks
            )
        )

    def reset(self) -> None:
        self._tracker.reset()
