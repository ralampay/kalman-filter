# Part 2 · Predicting motion one frame at a time

**Learning goals.** Derive a constant-velocity transition, implement it with NumPy slices and test its assumptions with controlled motion.

## 2.1 Start with one coordinate

At frame $t$ the center is at pixel 150, moving right at 10 pixels per frame. The displacement over one frame is 10 pixels. In general, for an interval $\Delta t$,

$$
p_{t+1}=p_t+\Delta t\,v_t,\qquad v_{t+1}=v_t.
$$

Each right-hand side is a weighted sum of two variables. Place the weights in rows to compute both outputs at once.

$$
\begin{bmatrix}p_{t+1}\\v_{t+1}\end{bmatrix}
=
\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}
\begin{bmatrix}p_t\\v_t\end{bmatrix}.
$$

The second row preserves velocity during prediction. A later observation can still change the velocity estimate.

## 2.2 Extend the same operation to four coordinates

Let $g$ collect center and size and $v$ collect the four rates in matching order. The transition matrix $F$ maps the previous estimate into the next prediction.

$$
x_{t+1}^- = F x_t^+,\qquad
F=\begin{bmatrix}I_4&\Delta t\,I_4\\0&I_4\end{bmatrix}.
$$

$I_4$ is a four-dimensional identity matrix. With $\Delta t=1$, the upper block computes $g+v$ and the lower block returns $v$. The row for width reads only width and its rate. It has no direct dependence on horizontal position.

## 2.3 Implement prediction

In [kalman.py](../kalman_tracker/kalman.py), add these lines at the end of `KalmanFilter.__init__`. Keep the existing state initialization.

```python
        self.F = np.eye(8, dtype=np.float64)

        self.F[:4, 4:] = np.eye(4, dtype=np.float64)
```

The first line copies all eight components by default. The slice `[:4, 4:]` selects the top-right block. This connects each geometry row to its corresponding rate. Reversing the slice to `[4:, :4]` would add positions to velocities, with the wrong units.

Add this method inside the same class at the level of `measurement`.

```python
    def predict(self):
        self.x = self.F @ self.x
        return self.x.copy()
```

`@` performs matrix multiplication. An $8\times8$ matrix acting on an $8\times1$ vector produces another $8\times1$ vector. `*` performs elementwise multiplication and can silently produce the wrong shape. The returned copy lets a caller inspect or edit the result without writing into the filter.

## 2.4 Checkpoint · Controlled motion

We will supply the rates manually for this experiment. The usual initialization still uses zeros.

```python
import numpy as np
from kalman_tracker.kalman import KalmanFilter

kf = KalmanFilter((100, 50, 200, 250))
kf.x[4:, 0] = [10, 5, 2, -4]
first = kf.predict()
np.testing.assert_allclose(first[:, 0], [160, 155, 102, 196, 10, 5, 2, -4])
first[0, 0] = -1
assert kf.x[0, 0] == 160
second = kf.predict()
np.testing.assert_allclose(second[:4, 0], [170, 160, 104, 192])
```

| Time | Center | Size |
|---|---|---|
| Initial | (150, 150) | 100 × 200 |
| One step | (160, 155) | 102 × 196 |
| Two steps | (170, 160) | 104 × 192 |

Calling `predict()` advances time. Save its return value if you need to inspect the same prediction twice. In tracking, call it once per existing track per frame, even when the detector returns nothing.

## 2.5 Model limits

A constant rate is a short-term approximation. Turning, acceleration and camera motion can all make the next box depart from this prediction. Linear extrapolation can even produce negative widths during long gaps. Part 5 will guard the output coordinates. Part 6 will place a limit on how long an unmatched estimate survives.

## Exercises

1. **Derivation.** Multiply the two-dimensional transition matrix by itself for $\Delta t=1$. Interpret the top-right entry.
2. **Experiment.** Set only `kf.x[6, 0] = 4` on a fresh filter. After five predictions, find both horizontal edges.
3. **Diagnosis.** A video reader delivers every third source frame. Your rates are in pixels per source frame. What happens if you keep the one-step matrix? Explain two ways to fix the time convention.

<details>
<summary>Check your reasoning</summary>

1. The new rows are $[1,2]$ and $[0,1]$. Two steps accumulate twice the displacement.
2. The center stays at 150, width reaches 120, and the edges are 90 and 210.
3. The displacement is a third of what the units imply. Either define rates per processed frame and learn them in that unit, or use the elapsed source interval in the transition and adjust the noise model for that interval. Repeated one-frame predictions also propagate uncertainty over the intervening frames.

</details>

[← Part 1](Part1.md) · [Contents](README.md) · [Part 3 · Uncertainty →](Part3.md)
