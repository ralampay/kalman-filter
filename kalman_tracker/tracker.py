from .association import associate
from .config import KalmanFilterConfig, TrackConfig
from .detection import Detection
from .track import Track

class KalmanTracker:
    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        min_hits: int = 3,
        max_age: int = 30,
        kalman_config: KalmanFilterConfig | None = None,
    ):
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError(
                "iou_threshold must be greater than 0 and at most 1."
            )

        self.iou_threshold = iou_threshold

        self.config = TrackConfig(
            min_hits=min_hits,
            max_age=max_age,
        )

        self.kalman_config = (
            kalman_config or KalmanFilterConfig()
        )

        self.reset()

    def reset(self):
        self._tracks: list[Track] = []
        self._next_id = 1
        self._last_frame = 0

    def _create_track(
        self,
        detection: Detection,
        frame_index: int,
    ):
        track = Track(
            track_id=self._next_id,
            bounding_box=detection.bounding_box,
            class_id=detection.class_id,
            confidence=detection.confidence,
            label=detection.label,
            frame_index=frame_index,
            config=self.config,
            kalman_config=self.kalman_config,
        )

        self._tracks.append(track)

        self._next_id += 1

    def update(
        self,
        *,
        frame_index: int,
        detections: list[Detection],
    ) -> tuple[Track, ...]:

        expected_frame = self._last_frame + 1

        if frame_index != expected_frame:
            raise ValueError(
                f"Expected frame {expected_frame}, "
                f"got {frame_index}."
            )

        # Predict existing tracks
        for track in self._tracks:
            track.predict()

        # Associate detections with predicted tracks
        matches, unmatched_tracks, unmatched_detections = associate(
            self._tracks,
            detections,
            iou_threshold=self.iou_threshold,
        )

        # Correct matched tracks
        for track_index, detection_index in matches.items():
            track = self._tracks[track_index]
            detection = detections[detection_index]

            track.update(
                bounding_box=detection.bounding_box,
                confidence=detection.confidence,
                frame_index=frame_index,
            )

        # Handle temporarily missing objects
        for track_index in unmatched_tracks:
            self._tracks[track_index].mark_missed()

        # Remove expired identities
        self._tracks = [
            track
            for track in self._tracks
            if not track.is_deleted
        ]

        # Create identities for new objects
        for detection_index in unmatched_detections:
            self._create_track(
                detections[detection_index],
                frame_index,
            )

        self._last_frame = frame_index

        return tuple(self._tracks)
