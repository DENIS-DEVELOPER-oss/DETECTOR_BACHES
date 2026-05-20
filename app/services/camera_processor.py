from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from app.models import DetectionResult
from app.services.base_processor import BaseProcessor
from app.services.image_processor import ImageProcessor


class CameraProcessor(BaseProcessor):
    """
    Procesa frames individuales que vienen de la cámara del navegador
    (foto puntual) o del bucle de streaming MJPEG.
    """

    # Acá source ya es un ndarray (la cámara entrega frames ya decodificados).
    # Por eso no hace falta el paso de _decode como en ImageProcessor.
    def process(self, source: np.ndarray) -> DetectionResult:
        result = self._run_inference(source)
        annotated = self._draw_detections(result)
        return DetectionResult(
            image=annotated,
            detections=result.detections,
            source=result.source,
        )

    def stream_jpeg(self, capture: cv2.VideoCapture) -> Iterator[bytes]:
        """
        Generador de frames JPEG anotados para multipart/x-mixed-replace.
        El llamador es responsable de abrir y cerrar el VideoCapture.
        """
        # Esta función es un GENERADOR (usa yield). En vez de calcular todos
        # los frames y devolver una lista enorme, los va sacando de a uno.
        # Eso es lo que permite streaming "en vivo": Flask toma cada frame
        # y lo manda al navegador apenas está listo.
        while True:
            ok, frame = capture.read()
            if not ok:
                # ok=False cuando la webcam se desconecta o se acabó el video.
                break
            result = self.process(frame)
            # encode_jpeg es staticmethod, no necesito una instancia de
            # ImageProcessor para usarlo. Reutilizo código sin tener que
            # heredar ni instanciar nada raro.
            yield ImageProcessor.encode_jpeg(result.image)
