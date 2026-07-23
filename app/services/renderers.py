from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

from app.config import (
    BOX_COLOR,
    BOX_THICKNESS,
    CLASS_COLORS_BGR,
    LABEL_BG_COLOR,
    LABEL_TEXT_COLOR,
)
from app.models import Detection, DetectionResult


class BoxRenderer(ABC):
    """Estrategia para dibujar detecciones sobre la imagen."""

    @abstractmethod
    def render(self, result: DetectionResult) -> np.ndarray:
        ...

    @staticmethod
    def _color_for(det: Detection) -> tuple[int, int, int]:
        return CLASS_COLORS_BGR.get(det.class_name, BOX_COLOR)


class ClassicRenderer(BoxRenderer):
    """Cajas coloreadas por clase con etiqueta blanca arriba."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            color = self._color_for(det)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICKNESS)

            (tw, th), _ = cv2.getTextSize(det.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), LABEL_BG_COLOR, -1)
            cv2.putText(
                img, det.label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_TEXT_COLOR, 1, cv2.LINE_AA,
            )
        return img


class MinimalRenderer(BoxRenderer):
    """Solo la caja coloreada, sin texto."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            color = self._color_for(det)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICKNESS)
        return img


class LabeledRenderer(BoxRenderer):
    """Caja gruesa + etiqueta con confianza en %."""

    def render(self, result: DetectionResult) -> np.ndarray:
        img = result.image.copy()
        for det in result:
            x1, y1, x2, y2 = det.box.xyxy
            color = self._color_for(det)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICKNESS + 1)

            label = f"{det.class_name} {int(det.confidence * 100)}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                img, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
        return img
