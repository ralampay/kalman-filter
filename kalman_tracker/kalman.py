import numpy as np

from .config import KalmanFilterConfig

class KalmanFilter:
    # * config is keyword only argument
    def __init__(self, bounding_box, *, config: KalmanFilterConfig | None = None):
        # Kalman hyperparameters
        self.config = config or KalmanFilterConfig()

        # State vector
        # - cx: Center X
        # - cy: Center Y
        # - w: width
        # - h: height
        # - vx: horizontal velocity
        # - vy: vertical velocity
        # - vw: width velocity
        # - vh: height velocity
        self.x = np.zeros((8, 1), dtype=np.float64)

        # select the first 4 rows of our state vector
        self.x[:4] = self.measurement(bounding_box)

        # state transition matrix
        self.F = np.eye(8, dtype=np.float64)

        # add velocity to center coordinates and dimensions
        self.F[:4, 4:] = np.eye(4, dtype=np.float64)

        # state covariance matrix
        # initial velocity estimates are highly uncertain
        self.P = self._covariance_matrix(
            self.config.initial_geometry_variance,
            self.config.initial_velocity_variance,
        )

        # process noise covariance matrix
        # assume relatively small changes in velocity
        self.Q = self._covariance_matrix(
            self.config.geometry_process_variance,
            self.config.velocity_process_variance,
        )

        # Measurement matrix
        # The detector observes geometry but not velocity
        self.H = np.eye(
            4, 8, dtype=np.float64
        )

        # Measurement noise covariance
        self.R = (
            np.eye(4, dtype=np.float64) * self.config.measurement_variance
        )

    # utility method to build covariance matrix with assumed
    # - geometry
    # - velocity
    # used for P (state covariance matrix) and Q (noise covariance matrix)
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

    # In kalman filter terminology, a measurement represents what our sensor observed
    @staticmethod
    def measurement(bounding_box):
        x1, y1, x2, y2 = bounding_box

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        width = x2 - x1
        height = y2 - y1

        return np.array(
            [
                [cx],
                [cy],
                [width],
                [height],
            ],
            dtype=np.float64,
        )

    # convert center based coordinates to edge based coordinates
    def bounding_box(self) -> tuple[float, float, float, float]:
        cx, cy, width, height = map(float, self.x[:4, 0])

        width = max(width, 0.0)
        height = max(height, 0.0)

        x1 = cx - width / 2.0
        y1 = cy - height / 2.0

        x2 = cx + width / 2.0
        y2 = cy + height / 2.0

        return x1, y1, x2, y2

    def predict(self):
        # Predict the next state
        self.x = self.F @ self.x

        # Predict the uncertainty of the next state
        self.P = (
            self.F @ self.P @ self.F.T + self.Q
        )

        return self.x.copy()

    def update(self, bounding_box):
        # Convert the detection into a measurement
        z = self.measurement(bounding_box)

        # Difference between observed and predicted geometry
        innovation = z - self.H @ self.x

        # Innovation covariance
        S = (
            self.H @ self.P @ self.H.T + self.R
        )

        # Kalman gain
        K = np.linalg.solve(
            S.T,
            (self.P @ self.H.T).T,
        ).T

        # Correct the estimated state
        self.x = self.x + K @ innovation

        # Correct covariance using the Joseph form
        I = np.eye(8, dtype=np.float64)

        A = I - K @ self.H

        self.P = (
            A @ self.P @ A.T + K @ self.R @ K.T
        )

        return self.x.copy()









