from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from app.config import CLASS_SEVERITY_WEIGHT
from app.models.detection_result import DetectionResult
from app.models.gps_location import OptionalLocation


class Severity(str, Enum):
    """Nivel de severidad del daño detectado."""

    LEVE = "leve"
    MODERADO = "moderado"
    GRAVE = "grave"

    @classmethod
    def from_metrics(cls, area_ratio: float, count: int) -> "Severity":
        if area_ratio > 0.08 or count >= 5:
            return cls.GRAVE
        if area_ratio > 0.03 or count >= 2:
            return cls.MODERADO
        return cls.LEVE

    @classmethod
    def from_multiclass(cls, result: "DetectionResult") -> "Severity":
        """Pondera el área según el tipo de daño (bache pesa 1.0, grieta 0.3-0.7)."""
        if not result.has_detections:
            return cls.LEVE

        h, w = result.image_shape
        image_area = float(w * h) if w and h else 1.0

        weighted_area = 0.0
        for det in result.detections:
            weight = CLASS_SEVERITY_WEIGHT.get(det.class_name, 1.0)
            weighted_area += det.box.area * weight

        weighted_ratio = weighted_area / image_area if image_area else 0.0
        return cls.from_metrics(area_ratio=weighted_ratio, count=result.count)


@dataclass
class PotholeRecord:
    """Un bache (o conjunto en una foto) guardado en la BD."""

    image_filename: str
    detections_count: int
    max_confidence: float
    area_ratio: float
    image_width: int
    image_height: int
    location: OptionalLocation = None
    severity: Severity = Severity.LEVE
    captured_at: datetime = field(default_factory=datetime.now)
    id: Optional[int] = None

    @classmethod
    def from_detection(
        cls,
        result: DetectionResult,
        image_filename: str,
        location: OptionalLocation = None,
    ) -> "PotholeRecord":
        h, w = result.image_shape

        total_box_area = sum(d.box.area for d in result.detections)
        image_area = float(w * h) if w and h else 1.0
        area_ratio = total_box_area / image_area if image_area else 0.0

        severity = Severity.from_multiclass(result)

        return cls(
            image_filename=image_filename,
            detections_count=result.count,
            max_confidence=result.max_confidence,
            area_ratio=area_ratio,
            image_width=w,
            image_height=h,
            location=location,
            severity=severity,
        )

    @property
    def has_location(self) -> bool:
        return self.location is not None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "image_filename": self.image_filename,
            "detections_count": self.detections_count,
            "max_confidence": round(self.max_confidence, 3),
            "area_ratio": round(self.area_ratio, 4),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "location": self.location.to_dict() if self.location else None,
            "severity": self.severity.value,
            "captured_at": self.captured_at.isoformat(timespec="seconds"),
        }
