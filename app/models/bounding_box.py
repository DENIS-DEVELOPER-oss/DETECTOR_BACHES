from __future__ import annotations

from dataclasses import dataclass


# frozen=True hace que el objeto sea de solo lectura.
# Si alguien intenta box.x1 = 99 después, Python lanza error.
# Así me aseguro que una caja no cambie a mitad del flujo.
@dataclass(frozen=True)
class BoundingBox:
    """Caja delimitadora en coordenadas absolutas de píxel (esquina sup-izq, inf-der)."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def __post_init__(self) -> None:
        # __post_init__ corre justo después del __init__ del dataclass.
        # Aquí valido que la caja tenga sentido antes de dejarla "viva".
        # Si la dejara pasar mal formada, después al dibujarla o calcular su
        # área tendría problemas raros sin saber dónde se rompió.
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                f"BoundingBox inválida: ({self.x1}, {self.y1}) -> ({self.x2}, {self.y2})"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confianza fuera de rango [0, 1]: {self.confidence}")

    # Las siguientes propiedades NO se guardan como atributos: se calculan
    # cada vez que se piden. Así nunca pueden quedar desactualizadas respecto
    # a x1/x2/y1/y2. Con @property se usan como box.width (sin paréntesis).

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        """Coordenadas enteras listas para dibujar con OpenCV."""
        # OpenCV no acepta floats al dibujar rectángulos, así que los caste0
        # acá una sola vez en lugar de andar haciendo int() en todos lados.
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)

    # @classmethod es un constructor alternativo. Recibe la clase (cls) en
    # lugar de self. Útil cuando quiero construir el objeto desde otro formato
    # (acá una tupla, como la que devuelve YOLO).
    @classmethod
    def from_xyxy(cls, xyxy: tuple[float, float, float, float], confidence: float) -> "BoundingBox":
        x1, y1, x2, y2 = xyxy
        return cls(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence)

    def to_dict(self) -> dict:
        # Convierto a dict para poder mandarlo como JSON o pasarlo a la plantilla.
        # Los objetos custom no se serializan solos.
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
        }
