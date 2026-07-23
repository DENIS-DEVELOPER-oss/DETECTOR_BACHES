from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from app.config import DEFAULT_CONFIDENCE
from app.models import DetectionResult
from app.services.detector import PotholeDetector
from app.services.renderers import BoxRenderer, ClassicRenderer


class BaseProcessor(ABC):
    """Plantilla común para procesar fuentes de imagen (imagen, video, cámara)."""

    def __init__(
        self,
        detector: PotholeDetector,
        confidence: float = DEFAULT_CONFIDENCE,
        renderer: Optional[BoxRenderer] = None,
    ) -> None:
        self._detector = detector
        self._confidence = confidence
        self._renderer: BoxRenderer = renderer or ClassicRenderer()

    @property
    def confidence(self) -> float:
        return self._confidence

    @confidence.setter
    def confidence(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Confianza fuera de rango [0, 1]: {value}")
        self._confidence = value

    @abstractmethod
    def process(self, source: Any) -> Any:
        ...

    def _run_inference(self, frame: np.ndarray, augment: bool = False) -> DetectionResult:
        return self._detector.predict(frame, confidence=self._confidence, augment=augment)

    def _draw_detections(self, result: DetectionResult) -> np.ndarray:
        return self._renderer.render(result)

    @property
    def renderer(self) -> BoxRenderer:
        return self._renderer

    @renderer.setter
    def renderer(self, value: BoxRenderer) -> None:
        self._renderer = value
