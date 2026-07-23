from __future__ import annotations

from dataclasses import dataclass

from app.models.bounding_box import BoundingBox


@dataclass(frozen=True)
class Detection:
    """Una detección individual: clase predicha + caja con su confianza."""

    class_id: int
    class_name: str
    box: BoundingBox

    @property
    def confidence(self) -> float:
        return self.box.confidence

    @property
    def label(self) -> str:
        return f"{self.class_name} {self.confidence:.2f}"

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "box": self.box.to_dict(),
        }
