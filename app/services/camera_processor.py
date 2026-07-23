from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from app.models import DetectionResult
from app.services.base_processor import BaseProcessor
from app.services.image_processor import ImageProcessor


class CameraProcessor(BaseProcessor):
    """Procesa frames de la cámara del navegador (foto o stream MJPEG)."""

    def process(self, source: np.ndarray) -> DetectionResult:
        result = self._run_inference(source)
        annotated = self._draw_detections(result)
        return DetectionResult(image=annotated, detections=result.detections)

    def stream_jpeg(self, capture: cv2.VideoCapture) -> Iterator[bytes]:
        """Generador de frames JPEG anotados para multipart/x-mixed-replace."""
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = self.process(frame)
            yield ImageProcessor.encode_jpeg(result.image)
