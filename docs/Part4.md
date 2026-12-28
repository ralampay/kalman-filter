# Part 4 · Learning velocity from two boxes

**Learning goals.** Derive a correction from the prediction error, explain the role of cross-covariance and implement a numerically stable update.

Frame 1 gives $(100,50,200,250)$. Frame 2 gives $(110,50,210,250)$. The filter predicts a horizontal center of 150 and observes 160. We want to use that ten-pixel disagreement to correct both center and speed. For this chapter we assume the two boxes belong to the same object. Part 7 examines that assumption.

## 4.1 Project the state into measurement space

A measurement model describes how the sensor sees a state. Here $z=Hx+\epsilon$, where $\epsilon$ has mean zero and covariance $R$ and is independent of the prediction error. Only the geometry is observed, so $H=[I_4\;0]$. The product $Hx^-$ has the same four rows as the observed $z$.

Add a field inside `KalmanFilterConfig` in [config.py](../kalman_tracker/config.py).

```python
    measurement_variance: float = 1.0
```

At the end of `KalmanFilter.__init__` in [kalman.py](../kalman_tracker/kalman.py), add the following.

```python
        self.H = np.eye(4, 8, dtype=np.float64)
        self.R = np.eye(4, dtype=np.float64) * self.config.measurement_variance
```

The model assigns equal variance to all four components and assumes uncorrelated errors. Use a finite positive measurement variance. The diagonal represents squared pixel errors. A detector's class confidence is a separate quantity and never enters this equation in our implementation.

## 4.2 Derive the gain

Call the difference between an observation and its prediction the **innovation**. Independent errors add in covariance, giving

$$
y=z-Hx^-,\qquad S=HP^-H^T+R.
$$

In the example $y=[10,0,0,0]^T$ and $S=1012I_4$. A ten-pixel error carries different information when the expected error is one pixel versus thirty. The gain accounts for this scale.

To see why, consider a scalar prediction with variance $p$ and an independent measurement error with variance $r$. Move a fraction $k$ of the way from prediction to measurement. The error variance becomes

$$
V(k)=(1-k)^2p+k^2r.
$$

Setting its derivative to zero gives $k=p/(p+r)$. The matrix version weights all state components by their covariance with the observed quantities.

$$
K=P^-H^TS^{-1},\qquad x^+=x^-+Ky.
$$

| State component | Numerator | Gain | Corrected estimate |
|---|---:|---:|---:|
| Center X | 1011 | 0.999012 | 159.9901 pixels |
| Velocity X | 1000 | 0.988142 | 9.8814 pixels/frame |

The second numerator is the cross-covariance from Part 3. Without it, this observation would leave velocity unchanged. The velocity gain has units of inverse frames. The scalar interpretation of a fraction between zero and one does not apply to every matrix entry.

### Why the matrix gain has this form

Write the prior estimation error as $e^-=x_{\mathrm{true}}-x^-$. Then $y=He^-+\epsilon$ and the corrected error is $e^+=e^--Ky$. For the minimum mean-square linear correction, the remaining error must be uncorrelated with the innovation. Otherwise a linear function of the innovation could still reduce the error. Substitution gives

$$
0=E[e^+y^T]=E[e^-y^T]-K E[yy^T]=P^-H^T-KS.
$$

Solving for $K$ produces the matrix gain above. Under the linear model with Gaussian initial errors and independent Gaussian disturbances, this update gives the conditional mean and covariance. With only the stated second-moment assumptions, the argument justifies a linear minimum mean-square estimate. In a real tracker, incorrect assignments and abrupt movement can violate the assumptions.

## 4.3 Implement correction

Add this method to `KalmanFilter`.

```python
    def update(self, bounding_box):
        z = self.measurement(bounding_box)

        innovation = z - self.H @ self.x

        S = (
            self.H @ self.P @ self.H.T + self.R
        )

        K = np.linalg.solve(
            S.T,
            (self.P @ self.H.T).T,
        ).T

        self.x = self.x + K @ innovation

        I = np.eye(8, dtype=np.float64)

        A = I - K @ self.H

        self.P = (
            A @ self.P @ A.T + K @ self.R @ K.T
        )

        return self.x.copy()
```

Three details are worth checking against the derivation.

1. `S` is 4 × 4. The right side of `solve` is 4 × 8. Solving $S^TK^T=(P^-H^T)^T$ and transposing gives an 8 × 4 gain without explicitly forming an inverse.
2. The state and covariance updates use the same predicted covariance. With $A=I-KH$, the **Joseph form** $P^+=AP^-A^T+KRK^T$ accounts for the remaining prediction error and the measurement noise admitted by the gain. The sum of these two covariance terms helps preserve numerical stability.
3. Call `predict` once before a possible correction. On a miss, skip `update`. Feeding a prediction back as an observation gives a zero innovation yet still reduces the covariance. That would manufacture certainty.

## 4.4 Checkpoint · The missing third frame

```python
import numpy as np
from kalman_tracker.kalman import KalmanFilter

kf = KalmanFilter((100, 50, 200, 250))
prior = kf.predict()
posterior = kf.update((110, 50, 210, 250))
np.testing.assert_allclose(prior[[0, 4], 0], [150, 0])
np.testing.assert_allclose(posterior[[0, 4], 0], [159.990119, 9.881423], atol=1e-6)
np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-12)
assert np.linalg.eigvalsh(kf.P).min() >= -1e-10
print(kf.P[0, 0], kf.P[4, 4])
third = kf.predict()
assert np.isclose(third[0, 0], 169.871542)
```

The printed variances are approximately 0.999 and 11.868. The third center follows from adding the learned velocity to the corrected position. It is a prediction. There was no third observation.

## Exercises

1. **Derivation.** Differentiate $V(k)$ and show that its stationary point is a minimum when $p+r>0$.
2. **Sensitivity.** Repeat the checkpoint with `measurement_variance=100`. Calculate the horizontal gains before inspecting the state.
3. **A controlled counterexample.** Give two identical filters the same first box. Predict both. Supply only one with a fabricated measurement equal to its own predicted geometry. Compare their means and variances.
4. **Debugging.** Suppose `update` receives the second frame before a call to `predict`. Why does the first velocity correction vanish?

<details>
<summary>Check your reasoning</summary>

1. $V'(k)=-2p+2k(p+r)$ and $V''(k)=2(p+r)>0$.
2. The gains are $1011/1111$ and $1000/1111$. The estimates are about 159.100 and 9.001. Increasing measurement variance gives a smaller correction.
3. Both means agree. The fabricated observation reduces the first position variance from 1011 to about 0.999. This is why a missed detection must remain a miss.
4. The starting cross-covariance is zero. The transition creates the relationship used to update velocity.

</details>

[← Part 3](Part3.md) · [Contents](README.md) · [Part 5 · Seeing the estimate →](Part5.md)
