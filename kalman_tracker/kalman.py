import numpy as np

class KalmanFilter:
    def __init__(self, bounding_box):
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
        self.x = self.F @ self.x

        return self.x.copy()
