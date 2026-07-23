from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from app.models.detection import Detection


@dataclass
class DetectionResult:
    """Resultado de una inferencia: imagen procesada + lista de detecciones."""

    image: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    source: Optional[str] = None

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def has_detections(self) -> bool:
        return bool(self.detections)

    @property
    def classes(self) -> set[str]:
        return {d.class_name for d in self.detections}

    @property
    def count_by_class(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for det in self.detections:
            result[det.class_name] = result.get(det.class_name, 0) + 1
        return result

    @property
    def max_confidence(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)

    @property
    def average_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)

    @property
    def image_shape(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return h, w

    def filter_by_confidence(self, threshold: float) -> "DetectionResult":
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return DetectionResult(image=self.image, detections=filtered, source=self.source)

    def __iter__(self) -> Iterator[Detection]:
        return iter(self.detections)

    def __len__(self) -> int:
        return len(self.detections)

    def to_dict(self) -> dict:
        h, w = self.image_shape
        return {
            "source": self.source,
            "image_width": w,
            "image_height": h,
            "count": self.count,
            "max_confidence": self.max_confidence,
            "average_confidence": self.average_confidence,
            "detections": [d.to_dict() for d in self.detections],
        }
