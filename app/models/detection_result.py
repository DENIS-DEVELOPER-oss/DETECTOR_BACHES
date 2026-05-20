from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from app.models.detection import Detection


# Acá NO uso frozen=True a propósito: en el video voy agregando detecciones
# frame a frame, así que necesito poder modificar la lista.
@dataclass
class DetectionResult:
    """Resultado de una inferencia: imagen procesada + lista de detecciones."""

    image: np.ndarray            # imagen en BGR (formato de OpenCV)
    # OJO con esto: si pusiera `detections: list[Detection] = []` como default,
    # TODAS las instancias compartirían la MISMA lista por debajo. Es un bug
    # clásico de Python. field(default_factory=list) crea una lista nueva
    # para cada instancia.
    detections: list[Detection] = field(default_factory=list)
    source: Optional[str] = None  # de dónde vino (ruta del archivo, frame N...)

    # Estas propiedades son estadísticas que se calculan al vuelo desde la lista.
    # No las guardo como atributos porque entonces podrían quedar inconsistentes
    # si alguien agrega o quita detecciones.

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def has_detections(self) -> bool:
        return bool(self.detections)

    @property
    def classes(self) -> set[str]:
        # Set comprehension. Acá solo hay una clase ("pothole") pero el código
        # ya queda preparado por si después se entrena con varias clases.
        return {d.class_name for d in self.detections}

    @property
    def max_confidence(self) -> float:
        # default=0.0 sirve para cuando la lista está vacía. Sin ese default,
        # max() lanza ValueError y tendría que protegerlo con if en todos lados.
        return max((d.confidence for d in self.detections), default=0.0)

    @property
    def average_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)

    @property
    def image_shape(self) -> tuple[int, int]:
        """(alto, ancho) en píxeles."""
        h, w = self.image.shape[:2]
        return h, w

    def filter_by_confidence(self, threshold: float) -> "DetectionResult":
        """Devuelve un NUEVO resultado conservando solo detecciones >= threshold."""
        # Importante: devuelvo un objeto nuevo, NO modifico el self.
        # Así puedo filtrar con varios umbrales sin perder el resultado original.
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return DetectionResult(image=self.image, detections=filtered, source=self.source)

    # Estos dos métodos especiales hacen que el objeto se comporte como una
    # lista. Puedo escribir `for det in resultado:` y `len(resultado)` sin
    # tener que acceder a .detections cada vez. Queda más limpio en las plantillas.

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
