from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

from app.config import (
    BOX_COLOR,
    BOX_THICKNESS,
    LABEL_BG_COLOR,
    LABEL_TEXT_COLOR,
)
from app.models import DetectionResult


# Patrón STRATEGY.
# La idea: el procesador no sabe (ni le importa) CÓMO se dibujan las cajas.
# Solo le pasa el resultado a un BoxRenderer y este decide el estilo.
# Cambiar de estilo = pasar otra subclase, sin tocar el procesador.
class BoxRenderer(ABC):
    """Estrategia para dibujar las detecciones sobre la imagen."""

    @abstractmethod
    def render(self, result: DetectionResult) -> np.ndarray:
        """Recibe un DetectionResult y devuelve una COPIA de la imagen anotada."""
        ...


class ClassicRenderer(BoxRenderer):
    """Cajas grises con etiqueta blanca arriba. Es el estilo por defecto."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

            # Recuadro blanco bajo el texto para que se lea sobre cualquier fondo.
            (tw, th), _ = cv2.getTextSize(det.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), LABEL_BG_COLOR, -1)
            cv2.putText(
                img, det.label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_TEXT_COLOR, 1, cv2.LINE_AA,
            )
        return img


class MinimalRenderer(BoxRenderer):
    """Solo la caja, sin texto. Útil cuando hay muchas detecciones y el label estorba."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
        return img


class LabeledRenderer(BoxRenderer):
    """Caja más gruesa + etiqueta con confianza en porcentaje y texto más grande."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS + 1)

            # Confianza como % entero, más legible para presentaciones.
            label = f"{det.class_name} {int(det.confidence * 100)}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), LABEL_BG_COLOR, -1)
            cv2.putText(
                img, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_TEXT_COLOR, 2, cv2.LINE_AA,
            )
        return img
