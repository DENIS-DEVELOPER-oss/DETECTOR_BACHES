from __future__ import annotations

import cv2
import numpy as np

from app.models import DetectionResult
from app.services.base_processor import BaseProcessor


class ImageProcessor(BaseProcessor):
    """Procesa una imagen (bytes) y devuelve el resultado con la imagen anotada."""

    def process(self, source: bytes, augment: bool = False) -> DetectionResult:
        frame = self._decode(source)
        result = self._run_inference(frame, augment=augment)
        annotated = self._draw_detections(result)
        return DetectionResult(image=annotated, detections=result.detections)

    @staticmethod
    def _decode(data: bytes) -> np.ndarray:
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("No se pudo decodificar la imagen.")
        return frame

    @staticmethod
    def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
        """Codifica la imagen a JPEG para HTTP."""
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Fallo al codificar la imagen a JPEG.")
        return buf.tobytes()
