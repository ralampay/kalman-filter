# Part 3 · How uncertain is the prediction?

**Learning goals.** Read a covariance matrix, derive the prediction equation and separate initial uncertainty from ongoing process noise.

A new track and a carefully observed stationary object can both have estimated velocity zero. The new track could plausibly be moving quickly. To distinguish these cases the filter keeps an estimate of its own error.

## 3.1 From variance to covariance

Let $e$ be true state minus estimated state. For zero-mean errors, the covariance matrix is $P=E[ee^T]$. Each diagonal entry is a variance. Taking its square root gives a standard deviation in the original units. Each off-diagonal entry measures how two errors tend to vary together.

For just horizontal position and velocity, start with

$$
P_0=\begin{bmatrix}10&0\\0&1000\end{bmatrix}.
$$

Position uncertainty is about 3.16 pixels and velocity uncertainty about 31.62 pixels per frame. The zero cross terms encode an initial assumption of uncorrelated errors. The eight-variable model puts these entries at indices `[0,0]` and `[4,4]` because the velocities occupy the last four rows.

## 3.2 Propagate errors through motion

Let the next prediction error be $Fe+w$, with zero-mean process disturbance $w$ independent of the previous error. Its covariance is $Q$. Expanding the outer product gives

$$
P^- = E[(Fe+w)(Fe+w)^T] = F P^+ F^T + Q.
$$

The cross terms vanish under the independence assumption. The transpose appears because *both* factors of the outer product transform. For a one-frame step in one dimension,

$$
\begin{bmatrix}1&1\\0&1\end{bmatrix}
\begin{bmatrix}10&0\\0&1000\end{bmatrix}
\begin{bmatrix}1&0\\1&1\end{bmatrix}
+
\begin{bmatrix}1&0\\0&0.01\end{bmatrix}
=
\begin{bmatrix}1011&1000\\1000&1000.01\end{bmatrix}.
$$

Why does position variance jump so much? A poorly known velocity directly influences the next position. An underestimated velocity also tends to produce an underestimated position. The new cross term of 1000 lets a future position residual inform the velocity correction.

## 3.3 Configure the filter

Create [kalman_tracker/config.py](../kalman_tracker/config.py). The four parameters let us vary the initial assumptions independently from the uncertainty introduced by each step.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class KalmanFilterConfig:
    initial_geometry_variance: float = 10.0
    initial_velocity_variance: float = 1000.0

    geometry_process_variance: float = 1.0
    velocity_process_variance: float = 0.01
```

The decorator generates an initializer. `frozen=True` prevents later field reassignment. A shared configuration is safe because each filter creates separate mutable matrices. The numerical defaults are experimental assumptions. Use finite, nonnegative variances. The dataclass does not enforce these bounds.

## 3.4 Assemble the matrices

In [kalman.py](../kalman_tracker/kalman.py), replace the imports and the beginning of the class through the end of `__init__` with the listing below. It includes a new helper. Keep `measurement` and replace `predict` as shown afterward.

```python
import numpy as np

from .config import KalmanFilterConfig

class KalmanFilter:
    def __init__(self, bounding_box, *, config: KalmanFilterConfig | None = None):
        self.config = config or KalmanFilterConfig()

        self.x = np.zeros((8, 1), dtype=np.float64)

        self.x[:4] = self.measurement(bounding_box)

        self.F = np.eye(8, dtype=np.float64)

        self.F[:4, 4:] = np.eye(4, dtype=np.float64)

        self.P = self._covariance_matrix(
            self.config.initial_geometry_variance,
            self.config.initial_velocity_variance,
        )

        self.Q = self._covariance_matrix(
            self.config.geometry_process_variance,
            self.config.velocity_process_variance,
        )
```

```python
    @staticmethod
    def _covariance_matrix(
        geometry_variance: float,
        velocity_variance: float,
    ) -> np.ndarray:
        diagonal = (
            [geometry_variance] * 4
            + [velocity_variance] * 4
        )

        return np.diag(
            np.asarray(diagonal, dtype=np.float64)
        )
```

The helper puts the geometry variance in the first four diagonal entries and the velocity variance in the last four. A useful debugging lesson follows from Part 2. Multiplying the upper-right block of an initial diagonal matrix by 100 would merely multiply zeros. `np.diag` expresses the intended values directly.

$P$ changes every time the filter predicts or corrects. $Q$ stays fixed in this implementation. The diagonal $Q$ models uncorrelated disturbances for geometry and rates. More elaborate models can correlate them.

Replace the existing `predict` method.

```python
    def predict(self):
        self.x = self.F @ self.x

        self.P = (
            self.F @ self.P @ self.F.T + self.Q
        )

        return self.x.copy()
```

## 3.5 Checkpoint · Hold the mean fixed

```python
import numpy as np
from kalman_tracker.config import KalmanFilterConfig
from kalman_tracker.kalman import KalmanFilter

box = (100, 50, 200, 250)
a = KalmanFilter(box)
b = KalmanFilter(box, config=KalmanFilterConfig(initial_velocity_variance=1.0))
for step in range(4):
    print(step, a.x[0, 0], a.P[0, 0], a.P[0, 4], b.P[0, 0])
    if step < 3:
        a.predict()
        b.predict()
np.testing.assert_allclose(a.P, a.P.T)
np.testing.assert_allclose([a.P[0, 0], b.P[0, 0]], [9013.05, 22.05])
```

| Step | Both centers X | A position variance | A cross term | B position variance |
|---|---:|---:|---:|---:|
| 0 | 150 | 10 | 0 | 10 |
| 1 | 150 | 1011 | 1000 | 12 |
| 2 | 150 | 4012.01 | 2000.01 | 16.01 |
| 3 | 150 | 9013.05 | 3000.03 | 22.05 |

The two means are identical. A drawing of the boxes alone would conceal the difference. In Part 4, present both filters with the same observation and compare their responses.

## Exercises

1. **Units.** Find the units of `P[0,4]`. Why is interpreting 1011 as a distance misleading?
2. **Calculation.** Use starting variances 20 and 500 and process variances 2 and 0.1. Predict the horizontal $2\times2$ covariance after one frame.
3. **Derivation.** Set $Q=0$ and assume independent initial errors. Show that after $n$ steps the position variance grows quadratically if velocity has positive variance. Verify numerically.

<details>
<summary>Check your reasoning</summary>

1. The cross term is in pixels squared per frame. Position variance 1011 pixels squared corresponds to a standard deviation near 31.80 pixels.
2. The rows are $[522,500]$ and $[500,500.1]$. Use `kf.P[np.ix_([0, 4], [0, 4])]` to inspect just those entries.
3. The position error is $e_p+n e_v$. Its variance is $P_{pp}+n^2 P_{vv}$ since the initial cross term vanishes. Zero process noise does not remove initial velocity uncertainty.

</details>

[← Part 2](Part2.md) · [Contents](README.md) · [Part 4 · Correction →](Part4.md)
