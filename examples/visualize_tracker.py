from collections import defaultdict, deque

import cv2
import numpy as np

from kalman_tracker.detection import Detection
from kalman_tracker.tracker import KalmanTracker

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 360

FRAME_COUNT = 120
TRAIL_LENGTH = 30

BACKGROUND = (25, 25, 25)
WHITE = (230, 230, 230)
RED = (50, 50, 255)

COLORS = (
    (60, 220, 60),
    (255, 160, 50),
    (0, 200, 255),
    (220, 80, 220),
)

def person(x, y):
    return Detection(
        bounding_box=(x, y, x + 60, y + 80),
        class_id=0,
        confidence=0.95,
        label="person",
    )

def generate_detections(frame_index):
    detections = []

    # Person A moves to the right
    x_a = 30 + frame_index * 5

    # Person B moves to the left
    x_b = 700 - frame_index * 5

    # Simulate an occlusion of Person A
    if not 45 <= frame_index <= 65:
        detections.append(
            person(x_a, 80)
        )

    detections.append(
        person(x_b, 220)
    )

    # Change detection ordering every other frame
    if frame_index % 2 == 0:
        detections.reverse()

    return detections


def draw_track(image, track, trails):
    x1, y1, x2, y2 = map(
        round,
        track.bounding_box,
    )

    color = COLORS[
        (track.track_id - 1) % len(COLORS)
    ]

    if track.is_lost:
        color = RED

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    label = (
        f"ID {track.track_id} "
        f"{track.status.value}"
    )

    cv2.putText(
        image,
        label,
        (max(0, x1), max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
    )

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    trail = trails[track.track_id]

    trail.append((cx, cy))

    if len(trail) > 1:
        points = np.array(
            trail,
            dtype=np.int32,
        )

        cv2.polylines(
            image,
            [points],
            False,
            color,
            2,
        )

def main():
    tracker = KalmanTracker(
        iou_threshold=0.3,
        min_hits=3,
        max_age=30,
    )

    trails = defaultdict(
        lambda: deque(maxlen=TRAIL_LENGTH)
    )

    try:
        for frame_index in range(1, FRAME_COUNT + 1):
            image = np.full(
                (WINDOW_HEIGHT, WINDOW_WIDTH, 3),
                BACKGROUND,
                dtype=np.uint8,
            )

            detections = generate_detections(frame_index)

            tracks = tracker.update(
                frame_index=frame_index,
                detections=detections,
            )

            active_ids = {
                track.track_id for track in tracks
            }

            for track_id in list(trails):
                if track_id not in active_ids:
                    del trails[track_id]

            for track in tracks:
                draw_track(image, track, trails)

            summary = (
                f"Frame: {frame_index} | "
                f"Detections: {len(detections)} | "
                f"Tracks: {len(tracks)}"
            )

            cv2.putText(
                image,
                summary,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                WHITE,
                2,
            )

            cv2.imshow(
                "Multi-Object Kalman Tracker",
                image,
            )

            key = cv2.waitKey(80) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        tracker.reset()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
