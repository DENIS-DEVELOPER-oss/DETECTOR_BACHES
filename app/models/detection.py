from __future__ import annotations

from dataclasses import dataclass

from app.models.bounding_box import BoundingBox


# Una Detection NO hereda de BoundingBox porque no "es una" caja: TIENE una caja.
# Esto es composición. Heredar acá sería forzado y mezclaría conceptos.
@dataclass(frozen=True)
class Detection:
    """Una detección individual: clase predicha + caja con su confianza."""

    class_id: int       # ej. 0
    class_name: str     # ej. "pothole"
    box: BoundingBox    # geometría + confianza juntas

    @property
    def confidence(self) -> float:
        # Podría guardar la confianza también acá, pero la dejé solo en box
        # para no tener el mismo dato en dos lugares. Esta property es un atajo
        # para que desde afuera se pueda escribir detection.confidence
        # en vez de detection.box.confidence.
        return self.box.confidence

    @property
    def label(self) -> str:
        # Texto que se va a dibujar arriba de la caja. Lo armo acá una vez para
        # no andar formateándolo en cada lugar donde se necesite mostrarlo.
        return f"{self.class_name} {self.confidence:.2f}"

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "box": self.box.to_dict(),
        }
