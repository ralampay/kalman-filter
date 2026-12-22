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
