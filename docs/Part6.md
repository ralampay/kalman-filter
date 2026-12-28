# Part 6 · When does an identity survive?

**Learning goals.** Distinguish a detection from a persistent identity, implement a finite-state lifecycle and verify its boundary conditions.

A detector can report two people with the same category. A track must distinguish them across time. Give each a unique integer `track_id` and a separate filter. Their `class_id` may be identical. A filter remembers motion and uncertainty, while the track remembers evidence for the identity.

## 6.1 Choose a confirmation and expiration policy

A single spurious box can create a false identity. Requiring several observations reduces the number of such identities that become confirmed, at the cost of delayed reporting. A missed observation can mean either temporary occlusion or departure. Retaining an unmatched prediction permits recovery but also risks capturing the wrong object.

Append this class to [kalman_tracker/config.py](../kalman_tracker/config.py), below `KalmanFilterConfig`. The existing import of `dataclass` serves both.

```python
@dataclass(frozen=True)
class TrackConfig:
    min_hits: int = 3
    max_age: int = 30

    def __post_init__(self):
        if self.min_hits < 1:
            raise ValueError(
                "min_hits must be at least 1."
            )

        if self.max_age < 0:
            raise ValueError(
                "max_age must be zero or greater."
            )
```

`min_hits` counts consecutive observations needed for initial confirmation. `max_age` counts tolerated consecutive misses. These are counts in processed frames. Use integers. The range checks run after the dataclass initializer.

| Starting condition | Event | New state |
|---|---|---|
| New | First observation | Tentative, or confirmed if `min_hits == 1` |
| Tentative | Enough consecutive hits | Confirmed |
| Tentative | Miss within budget | Tentative with streak zero |
| Confirmed | Miss within budget | Lost |
| Lost | Successful match | Confirmed immediately |
| Any surviving state | Miss count exceeds budget | Deleted |

## 6.2 Give one identity its own filter

Create [kalman_tracker/track.py](../kalman_tracker/track.py) with this first listing. Append the following listings inside the same class.

```python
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

        self.track_id = track_id
        self.class_id = class_id
        self.label = label
        self.confidence = confidence

        self.kalman = KalmanFilter(
            bounding_box,
            config=kalman_config,
        )

        self.created_at_frame = frame_index
        self.last_seen_frame = frame_index

        self.hits = 1
        self.consecutive_hits = 1
        self.missing_frames = 0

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
```

The initiating detection is already one observation. We initialize both hit counters to one and store the creation frame separately from the most recent observation. The bounding-box property delegates to the filter. A second cached copy would need synchronization every time the state changes.

`predict` advances the filter. Only after comparing the prediction with current detections can we decide if this is a miss. That distinction is particularly important when two objects compete for the same box.

## 6.3 Record a match

```python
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

        self.kalman.update(bounding_box)

        self.confidence = confidence
        self.last_seen_frame = frame_index

        self.hits += 1
        self.consecutive_hits += 1
        self.missing_frames = 0

        if (
            self.status is TrackStatus.LOST
            or self.consecutive_hits >= self.config.min_hits
        ):
            self.status = TrackStatus.CONFIRMED

        return self.bounding_box
```

An accepted measurement updates the filter and replaces the detector confidence. The class remains stable because the association step in Part 7 will only consider matching classes. A recovered track has already paid the initial confirmation cost. It can return to confirmed with a streak of just one.

## 6.4 Record a miss

```python
    def mark_missed(self):
        if self.status is TrackStatus.DELETED:
            return

        self.missing_frames += 1
        self.consecutive_hits = 0

        if self.missing_frames > self.config.max_age:
            self.status = TrackStatus.DELETED

        elif self.status is TrackStatus.CONFIRMED:
            self.status = TrackStatus.LOST

    @property
    def is_confirmed(self) -> bool:
        return self.status is TrackStatus.CONFIRMED

    @property
    def is_lost(self) -> bool:
        return self.status is TrackStatus.LOST

    @property
    def is_deleted(self) -> bool:
        return self.status is TrackStatus.DELETED
```

The strict `>` in the deletion check allows exactly `max_age` misses. Keep `last_seen_frame` unchanged. The current geometry can advance through predictions even though the last measured evidence is several frames old. The stored confidence still belongs to that earlier observation.

The owner should retire a deleted track. `update` guards against resurrection. `predict` itself has no deletion guard, so Part 8 will remove expired tracks before the next frame.

## 6.5 Checkpoint · Nine frames of evidence

We supply the correct match by hand for one more chapter. This isolates the lifecycle from assignment errors.

```python
from kalman_tracker.config import TrackConfig
from kalman_tracker.track import Track

t = Track(track_id=7, bounding_box=(100, 50, 200, 250),
          class_id=0, confidence=0.95, frame_index=1,
          config=TrackConfig(min_hits=3, max_age=2))
for frame in range(1, 10):
    if frame > 1:
        t.predict()
        if frame in (2, 3, 6):
            left = 100 + 10*(frame - 1)
            t.update(bounding_box=(left, 50, left+100, 250),
                     confidence=0.9, frame_index=frame)
        else:
            t.mark_missed()
    print(frame, t.status.value, t.hits, t.consecutive_hits,
          t.missing_frames, t.last_seen_frame)
assert t.is_deleted and t.hits == 4 and t.last_seen_frame == 6
```

| Frame | Status | Hits | Streak | Misses | Last seen |
|---:|---|---:|---:|---:|---:|
| 1 | tentative | 1 | 1 | 0 | 1 |
| 2 | tentative | 2 | 2 | 0 | 2 |
| 3 | confirmed | 3 | 3 | 0 | 3 |
| 4 | lost | 3 | 0 | 1 | 3 |
| 5 | lost | 3 | 0 | 2 | 3 |
| 6 | confirmed | 4 | 1 | 0 | 6 |
| 7 | lost | 4 | 0 | 1 | 6 |
| 8 | lost | 4 | 0 | 2 | 6 |
| 9 | deleted | 4 | 0 | 3 | 6 |

The observation history consists of counters and timestamps. To plot the previous locations you must record positions separately. Part 8 does this in the renderer.

## Exercises

1. **Trace.** With `min_hits=3` and `max_age=2`, consider hits on frames 1, 2, 4, 5 and 6. Which frame first confirms the track?
2. **Boundary test.** Use `min_hits=1` and `max_age=0`. Predict once and record a miss. Try a subsequent update and inspect the exception.
3. **Design.** Two objects share the same frozen filter configuration. What must be independent? Test your claim by correcting only one filter and inspecting the other.

<details>
<summary>Check your reasoning</summary>

1. Frame 6. Frame 3 breaks the initial streak even though the total hits reach three on frame 4.
2. The initial observation confirms immediately. The first miss deletes the track. A subsequent update raises `ValueError`.
3. State, covariance, identity and counters must be separate. Compare the second filter's arrays with copies saved before the first correction. No entry should have changed.

</details>

[← Part 5](Part5.md) · [Contents](README.md) · [Part 7 · Association →](Part7.md)
