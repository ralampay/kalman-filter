# Part 7 · Which observation belongs to which track?

**Learning goals.** Compute geometric overlap, formulate a one-to-one assignment and explain why thresholding after assignment can discard useful matches.

Detector order can change between images. Imagine the two detections come back sorted by confidence. A small change in confidence could swap their order while the people remain still. We need correspondence based on evidence about the objects.

## 7.1 Separate observations from identities

Create [kalman_tracker/detection.py](../kalman_tracker/detection.py).

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Detection:
    bounding_box: tuple[float, float, float, float]
    class_id: int
    confidence: float
    label: str | None = None
```

A detection carries a measured box, category and confidence. It has no persistent ID. The tracker will infer that correspondence. The association policy below uses class and geometry. Confidence remains available for reporting.

## 7.2 Measure overlap

For two axis-aligned rectangles the intersection starts at the larger left and top coordinates and ends at the smaller right and bottom coordinates. Clamp the lengths at zero when the intervals are disjoint. Then

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}.
$$

Two 100 × 100 boxes offset horizontally by 20 have an 80 × 100 intersection. Their union is 12,000 square pixels. The score is $8000/12000=2/3$.

Create [kalman_tracker/association.py](../kalman_tracker/association.py) with these imports and function.

```python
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

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    intersection = width * height

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union
```

Assume finite, ordered edges as in Part 1. Boxes touching at an edge have zero intersection area. The guard defines zero IoU when both boxes have zero area. This choice prevents a degenerate prediction from becoming a perfect match.

### Checkpoint · Symmetry and scale

```python
from math import isclose
from kalman_tracker.association import iou

a = (100, 100, 200, 200)
b = (120, 100, 220, 200)
assert isclose(iou(a, b), 2/3)
assert iou(a, b) == iou(b, a)
assert iou(a, a) == 1
assert iou(a, (200, 100, 300, 200)) == 0
assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0
```

## 7.3 Solve the assignment problem

Form a matrix with one row per predicted track and one column per detection. We want at most one selected entry in each row and each column. The classical Hungarian algorithm solves linear assignment. We use SciPy's `linear_sum_assignment` solver through its public interface.

| Raw IoU | Detection A | Detection B |
|---|---:|---:|
| Track 1 | 0.90 | 0.80 |
| Track 2 | 0.85 | 0.10 |

Selecting each row's maximum gives detection A to both tracks. Greedily taking 0.90 leaves only 0.10 for Track 2. A global solution takes 0.80 and 0.85 for a total of 1.65.

### Checkpoint · Competing rows

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

scores = np.array([[0.90, 0.80], [0.85, 0.10]])
rows, cols = linear_sum_assignment(scores, maximize=True)
assert cols.tolist() == [1, 0]
assert np.isclose(scores[rows, cols].sum(), 1.65)
```

## 7.4 Define eligibility before optimizing

A **gate** rules out incompatible pairs. Require equal class IDs and overlap at least the threshold. Consider this numerical assignment example with a threshold of 0.30.

| Raw score | A | B |
|---|---:|---:|
| 1 | 0.95 | 0.40 |
| 2 | 0.40 | 0.01 |

Maximizing raw score selects the diagonal (0.96). Removing the ineligible 0.01 afterward leaves one match. The other assignment would have kept two eligible pairs.

Our objective prioritizes the **number of eligible matches**, then their total IoU. If there are $n$ tracks and $m$ detections, any assignment has at most $k=\min(n,m)$ entries. Its sum of raw IoUs is at most $k$. Giving each eligible pair a bonus $k+1$ makes one additional eligible match more valuable than any possible difference in total IoU. The example scores become $[[3.95,0],[3.40,0]]$, so the off-diagonal wins.

This policy can prefer two marginal overlaps over one very strong match. Threshold choice matters. IoU alone cannot distinguish two visually similar targets that share the same geometry.

## 7.5 Implement association

Append this function at module level in `association.py`.

```python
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

    match_bonus = min(num_tracks, num_detections) + 1

    for track_index, track in enumerate(tracks):
        predicted_box = track.bounding_box

        for detection_index, detection in enumerate(detections):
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

    rows, columns = linear_sum_assignment(
        scores,
        maximize=True,
    )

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
```

Zero scores allow the rectangular solver to fill otherwise impossible slots. Discard them before identifying unmatched rows and columns. The dictionary maps **list indexes** to list indexes. The integers 0 and 1 can refer to tracks whose persistent IDs are 7 and 42. Apply the result before removing or reordering any track.

## 7.6 Checkpoint · Reverse the order and introduce a newcomer

```python
from kalman_tracker.association import associate
from kalman_tracker.detection import Detection
from kalman_tracker.track import Track

def person(x):
    return Detection((x, 0, x + 100, 100), 0, 0.9, "person")

tracks = [
    Track(track_id=identity, bounding_box=person(x).bounding_box,
          class_id=0, confidence=0.9, frame_index=1)
    for identity, x in [(7, 0), (42, 200)]
]
for track in tracks:
    track.predict()
ds = [person(210), person(10), person(500)]
assert associate(tracks, ds) == ({0: 1, 1: 0}, [], [2])
assert associate(tracks, []) == ({}, [0, 1], [])
assert associate([], ds) == ({}, [], [0, 1, 2])
assert associate([], []) == ({}, [], [])
car = Detection(tracks[0].bounding_box, 2, 0.99, "car")
assert associate(tracks, [car]) == ({}, [0, 1], [0])
```

The new detection in column 2 has no eligible row. It will create a track in the next chapter. No correction or allocation happens inside `associate`.

## Exercises

1. **Derivation.** For equal widths $w$, equal vertical extent and horizontal displacement $0\le d<w$, derive the maximum displacement accepted by threshold $\tau$.
2. **Experiment.** Use the checkpoint's `person` helper. Put tracks at left edges 50 and 100 and detections at 50 and 0. Predict the assignment at thresholds 0.30 and 0.40.
3. **Critique.** Explain why increasing the covariance of a lost track does not automatically enlarge its search area here. Propose one observation that could break a geometric tie.

<details>
<summary>Check your reasoning</summary>

1. IoU is $(w-d)/(w+d)$. Rearranging gives $d\le w(1-\tau)/(1+\tau)$. The same pixel displacement is more severe for a small box.
2. The raw rows are $[1,1/3]$ and $[1/3,0]$. At 0.30 the bonus favors both off-diagonal pairs. At 0.40 only the first pair survives.
3. The matcher receives box geometry and class. It never reads $P$. An appearance descriptor could distinguish two people if their appearance differs. A covariance-aware distance would require an explicit change in scoring or gating.

</details>

[← Part 6](Part6.md) · [Contents](README.md) · [Part 8 · Multiple objects →](Part8.md)
