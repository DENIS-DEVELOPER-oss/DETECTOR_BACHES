from __future__ import annotations

import cv2
import numpy as np

from app.models import DetectionResult
from app.services.base_processor import BaseProcessor


# Hereda de BaseProcessor. Hereda automáticamente __init__, la property
# confidence con validación, _run_inference y _draw_detections.
# Solo necesito implementar process() y ya queda como clase concreta.
class ImageProcessor(BaseProcessor):
    """Procesa una imagen subida (en bytes) y devuelve el resultado con la imagen anotada."""

    # Acá se ve el polimorfismo en acción:
    #   ImageProcessor.process   -> recibe bytes, devuelve DetectionResult
    #   VideoProcessor.process   -> recibe Path,  devuelve VideoStats
    #   CameraProcessor.process  -> recibe ndarray, devuelve DetectionResult
    # Los tres implementan el mismo método abstracto pero con tipos distintos.
    def process(self, source: bytes) -> DetectionResult:
        # El pipeline son 3 pasos:
        #   1) decodificar los bytes a un array de píxeles
        #   2) pasar por el detector
        #   3) dibujar las cajas encima
        # Los pasos 2 y 3 son métodos heredados del padre.
        frame = self._decode(source)
        result = self._run_inference(frame)
        annotated = self._draw_detections(result)
        # Devuelvo un resultado NUEVO con la imagen ya dibujada. Las
        # detecciones son las mismas, solo cambia la imagen.
        return DetectionResult(
            image=annotated,
            detections=result.detections,
            source=result.source,
        )

    @staticmethod
    def _decode(data: bytes) -> np.ndarray:
        # Los bytes que llegan por HTTP son un JPEG/PNG comprimido. Hay que
        # "descomprimirlo" a un array de píxeles para que YOLO lo pueda procesar.
        # np.frombuffer interpreta los bytes como uint8 sin copiarlos.
        # cv2.imdecode hace la decodificación real.
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            # Si los bytes no son una imagen válida, imdecode devuelve None.
            # Lo convierto en excepción para que el error sea claro.
            raise ValueError("No se pudo decodificar la imagen.")
        return frame

    @staticmethod
    def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
        """Codifica la imagen anotada a JPEG para devolverla por HTTP."""
        # Lo opuesto a _decode: array de píxeles -> bytes JPEG.
        # Lo usa CameraProcessor para el streaming en vivo.
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Fallo al codificar la imagen a JPEG.")
        return buf.tobytes()
