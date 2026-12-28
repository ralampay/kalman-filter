from dataclasses import dataclass

@dataclass(frozen=True)
class KalmanFilterConfig:
    # Initial state uncertainty
    initial_geometry_variance: float = 10.0
    initial_velocity_variance: float = 1000.0

    # Process noise
    geometry_process_variance: float = 1.0
    velocity_process_variance: float = 0.01

    # Measurement noise
    measurement_variance: float = 1.0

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
