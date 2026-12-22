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

    def predict(self):
        # Predict the next state
        self.x = self.F @ self.x

        # Predict the uncertainty of the next state
        self.P = (
            self.F @ self.P @ self.F.T + self.Q
        )

        return self.x.copy()




