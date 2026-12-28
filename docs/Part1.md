# Part 1 · What can one image tell us?

**Learning goals.** Convert corners into a measurement, distinguish observed quantities from inferred ones, and choose a state representation that preserves subpixel precision.

A detector finds a rectangle with corners $(100,50)$ and $(200,250)$. The image contains no timestamped displacement. A pedestrian standing still and one walking quickly can produce exactly the same rectangle. We need a place to store a velocity estimate even before we have much evidence for it.

## 1.1 Set up the laboratory

Use Python 3.10 or newer. In a fresh study directory, use the following Bash commands. If you already have the checkout, use its root and an environment with these dependencies. The OpenCV windows in Parts 5 and 8 need a desktop.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy "scipy>=1.10" opencv-python
mkdir -p kalman_tracker examples
touch kalman_tracker/__init__.py
```

Run all commands from the directory containing `kalman_tracker/`. Start `python` there for each checkpoint. The empty `__init__.py` marks the directory as a package.

## 1.2 Choose coordinates

The origin is the top-left corner of the image. Positive $x$ points right and positive $y$ points down. A box is a tuple $(x_1,y_1,x_2,y_2)$ in left, top, right, bottom order. Use finite coordinates with ordered edges. We measure the distance between edges, so a box from 100 to 200 is 100 pixels wide.

```text
(100, 50)  +----------------+
           |                |
           |       •        |  center (150, 150)
           |                |
           +----------------+  (200, 250)
```

The midpoint gives position and the edge difference gives size.

$$
c_x=\frac{x_1+x_2}{2},\quad c_y=\frac{y_1+y_2}{2},\quad
w=x_2-x_1,\quad h=y_2-y_1.
$$

These four numbers form our **measurement** $z$. The **state** $x$ contains them and their four rates of change.

$$
z=[c_x,c_y,w,h]^T,\qquad x=[c_x,c_y,w,h,v_x,v_y,v_w,v_h]^T.
$$

| Rows | Interpretation | Units |
|---|---|---|
| 0, 1 | Horizontal and vertical center | pixels |
| 2, 3 | Width and height | pixels |
| 4, 5 | Center velocity | pixels per frame |
| 6, 7 | Growth or shrinkage of the box | pixels per frame |

An approaching car can stay near the center while its image grows. The final two entries let us describe this apparent motion without knowing the car's physical dimensions or depth.

## 1.3 Build the state

Create `kalman_tracker/kalman.py` with this first version. Its [completed implementation](../kalman_tracker/kalman.py) includes the later chapters.

```python
import numpy as np


class KalmanFilter:
    def __init__(self, bounding_box):
        self.x = np.zeros((8, 1), dtype=np.float64)
        self.x[:4] = self.measurement(bounding_box)

    @staticmethod
    def measurement(bounding_box):
        x1, y1, x2, y2 = bounding_box
        return np.array([
            [(x1 + x2) / 2],
            [(y1 + y2) / 2],
            [x2 - x1],
            [y2 - y1],
        ], dtype=np.float64)
```

`measurement` is static because it only needs the supplied corners. Each inner list contributes one row to a column vector. In NumPy, mixing shape `(4,)` with `(4, 1)` in subtraction would broadcast the result to `(4, 4)`. Keeping column vectors throughout prevents that subtle error in Part 4.

`self.x[:4]` selects rows 0 through 3. The four zero rates are initial guesses. In Part 3 we will represent our limited confidence in them explicitly.

## 1.4 Checkpoint · Recover the geometry

```python
import numpy as np
from kalman_tracker.kalman import KalmanFilter

box = (100, 50, 200, 250)
kf = KalmanFilter(box)
assert kf.measurement(box).shape == (4, 1)
assert kf.x.shape == (8, 1)
np.testing.assert_allclose(kf.x[:, 0], [150, 150, 100, 200, 0, 0, 0, 0])
print(kf.x.T)
```

The output is one row because `.T` transposes the column for display. The stored state remains a column.

## Exercises

1. **Calculation.** Convert $(4,7,15,20)$ by hand. Which quantities would change if you rounded the center immediately?
2. **Experiment.** Translate both horizontal edges by 12. Assert that exactly one measurement component changes.
3. **Modeling.** A box expands by four pixels at each horizontal edge while its center stays fixed. Which velocity explains this if one frame has elapsed? Can you infer the object's physical speed?

<details>
<summary>Check your reasoning</summary>

1. The measurement is $(9.5,13.5,11,13)$. Rounding the center shifts the reconstructed edges by half a pixel along each axis.
2. Subtract the two measurement columns. The difference is $[12,0,0,0]^T$.
3. $v_w=8$ pixels per frame and $v_x=0$. Converting apparent growth to physical speed requires additional information about scale, depth and camera geometry.

</details>

[Contents](README.md) · [Part 2 · Motion prediction →](Part2.md)
