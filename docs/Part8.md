# Part 8 · A complete multi-object tracker

**Learning goals.** Coordinate one prediction per active identity, preserve IDs through gaps, and distinguish a live estimate from a recorded trajectory.

## 8.1 Establish the session invariants

The tracker owns a list of active tracks, a counter for the next identity and the last processed frame. IDs start at 1 and increase even after deletion. Suppose IDs 1 and 3 remain after ID 2 expires. Allocating `len(tracks) + 1` would create a second ID 3.

Create [kalman_tracker/tracker.py](../kalman_tracker/tracker.py) with the following. The next listing continues the same class.

```python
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
```

`reset` discards session state while preserving configuration. A new object gets the current measurement as its initial state. Predicting it again in the same frame would move its clock one step ahead of the other objects.

## 8.2 Process a frame exactly once

Append the following method inside `KalmanTracker`.

```python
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

        for track in self._tracks:
            track.predict()

        matches, unmatched_tracks, unmatched_detections = associate(
            self._tracks,
            detections,
            iou_threshold=self.iou_threshold,
        )

        for track_index, detection_index in matches.items():
            track = self._tracks[track_index]
            detection = detections[detection_index]

            track.update(
                bounding_box=detection.bounding_box,
                confidence=detection.confidence,
                frame_index=frame_index,
            )

        for track_index in unmatched_tracks:
            self._tracks[track_index].mark_missed()

        self._tracks = [
            track
            for track in self._tracks
            if not track.is_deleted
        ]

        for detection_index in unmatched_detections:
            self._create_track(
                detections[detection_index],
                frame_index,
            )

        self._last_frame = frame_index

        return tuple(self._tracks)
```

Trace the method against this ordering diagram.

```text
             surviving tracks
                    |
                 predict
                    |
detections ---- associate
                 /  |  \
           matches  |   new detections
              |   misses       |
           update   |          |
              |  mark_missed   |
              +-----+          |
                    |          |
             prune expired     |
                    +----------+
                 allocate IDs
                    |
             current tracks
```

Every existing track gets exactly one prediction and exactly one outcome, a match or a miss. List indexes remain valid until all outcomes are applied. A new detection is used once to initialize a track. An empty detection list still consumes one frame.

The returned tuple protects the collection structure. Its elements are live, mutable objects. To keep history, record values such as `(frame_index, track.track_id, track.bounding_box)` immediately. Retaining a reference to a track lets later updates change what an earlier record appears to contain.

## 8.3 Checkpoint · Identity through disappearance

```python
from kalman_tracker.detection import Detection
from kalman_tracker.tracker import KalmanTracker

def person(x):
    return Detection((x, 50, x + 100, 250), 0, 0.95, "person")

tracker = KalmanTracker(min_hits=2, max_age=2)
frames = [[0, 200], [210, 10], [220], [30, 230], [], [], [], [70]]
history = []
for i, edges in enumerate(frames, start=1):
    tracks = tracker.update(frame_index=i, detections=[person(x) for x in edges])
    row = [(t.track_id, t.status.value, round(t.bounding_box[0])) for t in tracks]
    history.append(row)
    print(i, row)
assert history[2] == [(1, "lost", 20), (2, "confirmed", 220)]
assert history[3][0] == (1, "confirmed", 30)
assert history[6] == []
assert history[7] == [(3, "tentative", 70)]
tracker.reset()
fresh = tracker.update(frame_index=1, detections=[person(70)])
assert fresh[0].track_id == 1
```

| Frame | ID 1 | ID 2 | ID 3 |
|---:|---|---|---|
| 1 | tentative | tentative | |
| 2 | confirmed | confirmed | |
| 3 | lost | confirmed | |
| 4 | recovered | confirmed | |
| 5–6 | lost | lost | |
| 7 | removed | removed | |
| 8 | | | tentative |

A message such as `Expected frame 5, got 1` means the object remembers four previous updates. For a new experiment reset the tracker before enumerating from 1. To continue the same session, provide frame 5 next. Never restart IDs midway through a continuous sequence.

### From counters to clocks

A budget expressed in frames has different physical meaning at different processing rates. If the tracker processes 15 images per second, 30 tolerated misses span two seconds. The display delay controls playback speed. It does not appear in the motion equations. For recorded footage, use the source sampling interval when interpreting velocities.

## 8.4 Laboratory · Two moving people

Create [examples/visualize_tracker.py](../examples/visualize_tracker.py) by joining these three listings. Person A moves right by five pixels per step and disappears for 21 frames. Person B moves left. Reversing the list every second frame tests dependence on detector ordering. The two lanes deliberately avoid ambiguous spatial overlap.

```python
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

    x_a = 30 + frame_index * 5

    x_b = 700 - frame_index * 5

    if not 45 <= frame_index <= 65:
        detections.append(
            person(x_a, 80)
        )

    detections.append(
        person(x_b, 220)
    )

    if frame_index % 2 == 0:
        detections.reverse()

    return detections
```

### Record and draw a short trail

```python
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
```

`trails[track.track_id]` selects a separate queue for each identity. Append the center once per drawn frame. The polyline connects successive centers and stays open because its third argument is `False`. The entire line takes the *current* color. To tell which historical points were predictions, save an observed flag with each point and color individual segments.

### Run the session

```python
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
```

The renderer retains at most 30 centers per surviving ID. It drops the queue when the identity expires. The filter itself only needs current state and covariance. Trails disappear when the example exits. A permanent trajectory record would also need the session, frame, ID and evidence status.

```bash
python -m examples.visualize_tracker
```

On a desktop, watch the top lane around frame 45. One detection supports two surviving estimates. The red rectangle represents predicted motion. With a 30-frame budget, the box should return to its original color and ID on frame 66.

### Checkpoint · Repeat without a display

```python
from examples.visualize_tracker import generate_detections
from kalman_tracker.tracker import KalmanTracker

for age in (30, 5):
    tracker = KalmanTracker(max_age=age)
    for frame in range(1, 121):
        tracks = tracker.update(frame_index=frame,
                                detections=generate_detections(frame))
        states = {t.track_id: t.status.value for t in tracks}
        if frame in (44, 45, 50, 65, 66, 68):
            print(age, frame, states)
        if frame == 66:
            expected = {1: "confirmed"} if age == 30 else {3: "tentative"}
            assert states == {2: "confirmed", **expected}
```

With the shorter budget the sixth miss at frame 50 deletes ID 1. Frame 66 creates ID 3. Person B remains ID 2. This is fragmentation of a real path into two predicted identities.

## Exercises

1. **Boundary.** Determine the smallest `max_age` that preserves ID 1 across this exact gap. Test one value below and above it.
2. **Recorder.** Store a list of `(frame, track_id, center, observed)` records independently of drawing. Verify that ID 1 has 21 predicted records with the default budget.
3. **Capstone.** Create a harder sequence by placing both objects in one lane and changing one velocity during the gap. Compare two IoU thresholds and two age budgets. Count fragments, identity switches and predicted-only frames separately. Preserve the true identity of each synthetic observation in the evaluation harness only.

<details>
<summary>Check your reasoning and capstone criteria</summary>

1. A budget of 21 permits the 21 misses if the new observation matches. A budget of 20 removes the track on frame 65.
2. Use `t.last_seen_frame == frame` as the evidence flag. Copy coordinates before calling the tracker again.
3. Include the ground-truth paths, parameter table and a frame-by-frame explanation of one failure. A longer budget keeps more candidates alive but cannot repair a wrong prediction that fails the overlap gate. Distinguish observed tracking accuracy from the visual smoothness of the line.

</details>

You now have a standalone tracker. The two example programs and the numerical checkpoints can be used independently of any detector backend.

[← Part 7](Part7.md) · [Contents](README.md) · [Continue to Volume II →](mlx_integration/README.md)
