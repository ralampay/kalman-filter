# Part 5 · Seeing prediction and correction

**Learning goals.** Reconstruct a rectangle, separate predicted and corrected states in time, and measure the effect of observation noise during a controlled occlusion.

## 5.1 Return to image coordinates

An estimated center is useful for motion. Drawing a rectangle and computing overlap require edges. Invert Part 1 by adding or subtracting half the size. Add this method to `KalmanFilter` in [kalman.py](../kalman_tracker/kalman.py).

```python
    def bounding_box(self) -> tuple[float, float, float, float]:
        cx, cy, width, height = map(float, self.x[:4, 0])

        width = max(width, 0.0)
        height = max(height, 0.0)

        x1 = cx - width / 2.0
        y1 = cy - height / 2.0

        x2 = cx + width / 2.0
        y2 = cy + height / 2.0

        return x1, y1, x2, y2
```

`map(float, ...)` returns ordinary Python floats. Keep fractional edges through association. A negative extrapolated size is clamped to zero **in this output**. The method leaves the internal state untouched. A zero-width output may be impossible to match by overlap, which is one reason long predictions can fail.

### Checkpoint · Round trip and a missed frame

```python
import numpy as np
from kalman_tracker.kalman import KalmanFilter

box = (100, 50, 200, 250)
kf = KalmanFilter(box)
np.testing.assert_allclose(kf.bounding_box(), box)
kf.predict()
kf.update((110, 50, 210, 250))
assert np.isclose(kf.bounding_box()[0], 109.990119)
kf.predict()
assert np.isclose(kf.bounding_box()[0], 119.871542)
```

## 5.2 Design the experiment

Create [examples/visualize_kalman.py](../examples/visualize_kalman.py) by joining the next three listings in order. The experiment knows the true path. The filter only sees the noisy measurements. The left edge starts at 50 and advances six pixels per frame. The true center is $90+6t$. We omit observations from frames 45 through 65 inclusive.

```python
import cv2
import numpy as np

from kalman_tracker.kalman import KalmanFilter

def generate_detection(frame_index, rng):
    if 45 <= frame_index <= 65:
        return None

    x = 50 + frame_index * 6
    y = 60

    width = 80
    height = 100

    noise_x = rng.normal(0, 8)
    noise_y = rng.normal(0, 3)

    x1 = x + noise_x
    y1 = y + noise_y

    x2 = x1 + width
    y2 = y1 + height

    return x1, y1, x2, y2
```

A single draw of `noise_x` shifts both horizontal edges. Consequently width stays exact even though the center jitters. The generator takes standard deviations, so horizontal variance is $8^2=64$ and vertical variance is $3^2=9$. Our filter uses one shared variance across all four components. This mismatch gives us a useful experiment.

## 5.3 Draw three independent views

Append the drawing functions and constants. OpenCV expects blue, green and red channel order. Its image shape is height × width × channels. We round only at the drawing boundary.

```python
def draw_box(image, box, color, offset_y=0):
    if box is None:
        return

    x1, y1, x2, y2 = map(round, box)

    y1 += offset_y
    y2 += offset_y

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    cv2.circle(
        image,
        (cx, cy),
        4,
        color,
        -1,
    )

WINDOW_WIDTH = 1000
SECTION_HEIGHT = 200
FRAME_COUNT = 120

BACKGROUND = (25, 25, 25)
WHITE = (230, 230, 230)
ORANGE = (0, 165, 255)
BLUE = (255, 160, 50)
GREEN = (60, 220, 60)
RED = (50, 50, 255)

def create_canvas(frame_index):
    image = np.full(
        (SECTION_HEIGHT * 3, WINDOW_WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8,
    )

    sections = [
        ("OBSERVATION", ORANGE),
        ("PREDICTION", BLUE),
        ("ESTIMATE", GREEN),
    ]

    for index, (label, color) in enumerate(sections):
        y = index * SECTION_HEIGHT

        cv2.putText(
            image,
            label,
            (20, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

        if index > 0:
            cv2.line(
                image,
                (0, y),
                (WINDOW_WIDTH - 1, y),
                (70, 70, 70),
                1,
            )

    cv2.putText(
        image,
        f"Frame {frame_index}",
        (WINDOW_WIDTH - 150, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1,
    )

    return image
```

Each panel uses identical tracking coordinates. `offset_y` moves a drawing into its panel. Adding this offset to the filter state would introduce a fictitious vertical movement.

## 5.4 Preserve the order of events

Append the loop. Frame zero initializes the filter. Frames 1 through 119 each advance it once.

```python
def main():
    rng = np.random.default_rng(42)

    initial_detection = generate_detection(0, rng)

    kf = KalmanFilter(initial_detection)

    try:
        for frame_index in range(1, FRAME_COUNT):
            image = create_canvas(frame_index)

            detection = generate_detection(frame_index, rng)

            kf.predict()

            predicted_box = kf.bounding_box()

            if detection is not None:
                kf.update(detection)

            estimated_box = kf.bounding_box()

            draw_box(
                image,
                detection,
                ORANGE,
                offset_y=0,
            )

            draw_box(
                image,
                predicted_box,
                BLUE,
                offset_y=SECTION_HEIGHT,
            )

            draw_box(
                image,
                estimated_box,
                GREEN,
                offset_y=SECTION_HEIGHT * 2,
            )

            if detection is None:
                cv2.putText(
                    image,
                    "DETECTION MISSING",
                    (350, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    RED,
                    2,
                )

            cv2.imshow("Kalman Filter", image)

            key = cv2.waitKey(80) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
```

Run from the study root on a desktop. Press **q** or **Esc** to stop. Change `waitKey(80)` to `waitKey(0)` in a study copy for single stepping.

```bash
python -m examples.visualize_kalman
```

| Panel | What is drawn | During frames 45–65 |
|---|---|---|
| Orange | Noisy measurement | Missing |
| Blue | Estimate immediately after prediction | Continues moving |
| Green | Estimate after the optional correction | Matches the blue geometry |

The upper and lower panels may appear almost identical after rounding. Compare their floating-point centers to see small corrections. The two calls to `bounding_box()` straddle `update()`. If both calls follow the correction, you erase the visual distinction. An empty green panel outside the gap often means the estimate was computed but never passed to `draw_box`.

## 5.5 Numerical laboratory · Is a smoother path more accurate?

No desktop is needed for this checkpoint. Use the known truth to calculate horizontal root mean squared error in pixels, $\mathrm{RMSE}=\sqrt{\sum_{t=1}^N(\hat c_{x,t}-c_{x,t})^2/N}$. Restart the generator with seed 42 for every setting. The same noisy boxes reach every filter.

```python
import numpy as np
from examples.visualize_kalman import generate_detection
from kalman_tracker.config import KalmanFilterConfig
from kalman_tracker.kalman import KalmanFilter

for r in (1.0, 64.0, 400.0):
    rng = np.random.default_rng(42)
    config = KalmanFilterConfig(measurement_variance=r)
    kf = KalmanFilter(generate_detection(0, rng), config=config)
    errors = []
    for t in range(1, 120):
        detection = generate_detection(t, rng)
        kf.predict()
        if detection is not None:
            kf.update(detection)
        errors.append(kf.x[0, 0] - (90 + 6*t))
    groups = (errors[:44], errors[44:65], errors[65:])
    print(r, [round(float(np.sqrt(np.mean(np.square(g)))), 2) for g in groups])
```

| Measurement variance | Before gap | During gap | After gap |
|---:|---:|---:|---:|
| 1 | 4.98 | 3.32 | 5.35 |
| 64 | 3.47 | 2.75 | 2.43 |
| 400 | 3.11 | 3.66 | 2.11 |

For this seed, the setting with the lowest error before the gap has the largest error inside it. Even a small error in estimated speed accumulates over 21 steps. The table describes one trajectory and one noise realization.

## Exercises

1. **Geometry.** Reconstruct a box with center $(10.5,12)$ and size $(5,8)$. Test a round trip with `np.allclose`.
2. **Instrumentation.** Add a display of `kf.x[4, 0]` and `np.sqrt(kf.P[0, 0])`. Record both quantities at frames 44, 65 and 66. Which one can change inside the gap?
3. **Experimental design.** Repeat the RMSE table for at least 20 seeds. Report the mean and spread of gap error for each setting. Explain why you paired the seeds.

<details>
<summary>Check your reasoning</summary>

1. The edges are $(8,8,13,16)$.
2. Velocity stays constant during prediction. Position uncertainty grows through the gap. At frame 66 the new measurement can correct both.
3. Use the same seed list for all settings. Compare within-seed differences so that changing the measurement noise sample does not masquerade as a parameter effect. Include units and distinguish uncertainty across trials from the filter's own variance estimate.

</details>

[← Part 4](Part4.md) · [Contents](README.md) · [Part 6 · Identity →](Part6.md)
