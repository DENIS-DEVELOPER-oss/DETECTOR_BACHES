from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from app.config import DEFAULT_CONFIDENCE
from app.models import DetectionResult
from app.services.detector import PotholeDetector
from app.services.renderers import BoxRenderer, ClassicRenderer


# Esta es una clase ABSTRACTA. ABC = Abstract Base Class.
# No se puede instanciar directamente: si alguien escribe BaseProcessor(...)
# Python lanza TypeError. Solo se puede usar a través de sus subclases.
#
# La uso como "padre común" de los tres procesadores (imagen, video, cámara).
# Acá pongo el código que comparten para no repetirlo tres veces.
class BaseProcessor(ABC):
    """
    Plantilla común para procesar fuentes de imagen.
    Las subclases deciden de dónde viene el frame (archivo, bytes, cámara)
    pero comparten la inferencia y el dibujo de cajas.
    """

    def __init__(
        self,
        detector: PotholeDetector,
        confidence: float = DEFAULT_CONFIDENCE,
        renderer: Optional[BoxRenderer] = None,
    ) -> None:
        # El procesador NO se crea su propio detector: se lo paso por afuera.
        # Esto se llama "inyección de dependencias" y sirve sobre todo para
        # tests: puedo pasarle un detector falso (mock) sin tocar este código.
        # Lo mismo aplica para el renderer (Strategy): si no me pasan uno,
        # uso el ClassicRenderer por defecto.
        self._detector = detector
        self._confidence = confidence
        self._renderer: BoxRenderer = renderer or ClassicRenderer()

    # Encapsulación con property + setter. Desde fuera se escribe
    # `proc.confidence = 0.7` como si fuera un atributo normal, pero por debajo
    # estoy validando que el valor sea válido. Si confidence fuera atributo
    # público suelto, nadie impediría meter -5 y reventar el modelo.
    @property
    def confidence(self) -> float:
        return self._confidence

    @confidence.setter
    def confidence(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Confianza fuera de rango [0, 1]: {value}")
        self._confidence = value

    # @abstractmethod obliga a que TODA subclase implemente este método.
    # Si una subclase se olvida de hacerlo, Python no la deja instanciar.
    # Acá vive el polimorfismo: cada subclase implementa process() a su manera,
    # pero todas tienen ese método con ese nombre.
    @abstractmethod
    def process(self, source: Any) -> Any:
        """Punto de entrada polimórfico. Cada subclase define qué es 'source' y qué devuelve."""
        ...

    # Métodos protegidos (con guion bajo) que las subclases heredan y usan.
    # Acá se ve por qué vale la pena la herencia: este código se escribe UNA
    # vez y los tres procesadores lo reutilizan sin copiarlo.

    def _run_inference(self, frame: np.ndarray) -> DetectionResult:
        # Solo le pido al detector inyectado que prediga. No me importa cómo
        # lo hace por dentro. Esto se llama "ley de Demeter": no abrir el
        # detector para saber qué tiene adentro, solo usar su interfaz pública.
        return self._detector.predict(frame, confidence=self._confidence)

    def _draw_detections(self, result: DetectionResult) -> np.ndarray:
        """Delega el dibujo al renderer inyectado (Strategy)."""
        # Toda la lógica de dibujo vive ahora en BoxRenderer. El procesador
        # no toca OpenCV directamente. Cambiar de estilo es solo cuestión de
        # instanciar con otro renderer.
        return self._renderer.render(result)

    @property
    def renderer(self) -> BoxRenderer:
        return self._renderer

    @renderer.setter
    def renderer(self, value: BoxRenderer) -> None:
        # Permite cambiar el estilo de dibujo en caliente sin recrear el procesador.
        self._renderer = value
