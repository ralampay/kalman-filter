from enum import Enum

from .config import KalmanFilterConfig, TrackConfig
from .kalman import KalmanFilter

class TrackStatus(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"

class Track:
    def __init__(
        self,
        *,
        track_id: int,
        bounding_box: tuple[float, float, float, float],
        class_id: int,
        confidence: float,
        frame_index: int,
        label: str | None = None,
        config: TrackConfig | None = None,
        kalman_config: KalmanFilterConfig | None = None,
    ):
        self.config = config or TrackConfig()

        # Identity
        self.track_id = track_id
        self.class_id = class_id
        self.label = label
        self.confidence = confidence

        # Motion estimation
        self.kalman = KalmanFilter(
            bounding_box,
            config=kalman_config,
        )

        # Observation history
        self.created_at_frame = frame_index
        self.last_seen_frame = frame_index

        self.hits = 1
        self.consecutive_hits = 1
        self.missing_frames = 0

        # Initial lifecycle status
        self.status = (
            TrackStatus.CONFIRMED
            if self.config.min_hits == 1
            else TrackStatus.TENTATIVE
        )

    @property
    def bounding_box(self) -> tuple[float, float, float, float]:
        return self.kalman.bounding_box()

    def predict(self):
        self.kalman.predict()

        return self.bounding_box

    def update(
        self,
        *,
        bounding_box: tuple[float, float, float, float],
        confidence: float,
        frame_index: int,
    ):
        if self.status is TrackStatus.DELETED:
            raise ValueError(
                "Cannot update a deleted track."
            )

        # Correct the motion estimate
        self.kalman.update(bounding_box)

        # Update detection information
        self.confidence = confidence
        self.last_seen_frame = frame_index

        # Update observation counters
        self.hits += 1
        self.consecutive_hits += 1
        self.missing_frames = 0

        # Confirm new tracks or recover lost tracks
        if (
            self.status is TrackStatus.LOST
            or self.consecutive_hits >= self.config.min_hits
        ):
            self.status = TrackStatus.CONFIRMED

        return self.bounding_box

    def mark_missed(self):
        if self.status is TrackStatus.DELETED:
            return

        self.missing_frames += 1
        self.consecutive_hits = 0

        if self.missing_frames > self.config.max_age:
            self.status = TrackStatus.DELETED

        elif self.status is TrackStatus.CONFIRMED:
            self.status = TrackStatus.LOST


    ### 
    ### Lifecycle properties
    ###

    @property
    def is_confirmed(self) -> bool:
        return self.status is TrackStatus.CONFIRMED

    @property
    def is_lost(self) -> bool:
        return self.status is TrackStatus.LOST

    @property
    def is_deleted(self) -> bool:
        return self.status is TrackStatus.DELETED

    ### END ###
