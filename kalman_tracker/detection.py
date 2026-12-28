from dataclasses import dataclass

@dataclass(frozen=True)
class Detection:
    bounding_box: tuple[float, float, float, float]
    class_id: int
    confidence: float
    label: str | None = None
