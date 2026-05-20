from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np

from app.config import DEFAULT_CONFIDENCE
from app.models import DetectionResult
from app.services.detector import PotholeDetector


# Patrón DECORATOR.
# Idea: envolver un detector existente para AGREGAR comportamiento (caché,
# logs, métricas) SIN modificar la clase PotholeDetector original.
# Cumple el principio "abierto/cerrado": abierto a extensión, cerrado a modificación.
#
# Como cada decorador implementa predict() con la misma firma que PotholeDetector,
# desde fuera se usan exactamente igual. Esto es polimorfismo por duck typing:
# Python no exige que hereden de PotholeDetector, basta con que tengan el método.
class DetectorDecorator(ABC):
    """Base abstracta para decoradores que envuelven un detector."""

    # El "envuelto" puede ser un PotholeDetector o incluso OTRO decorador
    # (decoradores apilables). Por eso el tipo permite ambos.
    def __init__(self, wrapped: Union["PotholeDetector", "DetectorDecorator"]) -> None:
        self._wrapped = wrapped

    @abstractmethod
    def predict(self, image: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> DetectionResult:
        ...

    # Las propiedades se delegan al detector envuelto para que el decorador
    # "se vea igual" desde fuera. Si el llamador pide detector.device, no debe
    # importarle si estaba decorado o no.

    @property
    def device(self):
        return self._wrapped.device

    @property
    def model_path(self):
        return self._wrapped.model_path

    @property
    def class_names(self):
        return self._wrapped.class_names


class CachedDetector(DetectorDecorator):
    """Memoriza predicciones: si llega la misma imagen + threshold, no se vuelve a inferir."""

    def __init__(self, wrapped, max_size: int = 32) -> None:
        super().__init__(wrapped)
        self._cache: dict = {}
        self._max_size = max_size
        self._hits = 0
        self._misses = 0

    def predict(self, image: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> DetectionResult:
        # Hash de los bytes crudos de la imagen + el threshold como clave.
        # No es tan rápido como debería para imágenes grandes, pero suficiente
        # para mostrar el patrón.
        key = (hash(image.tobytes()), confidence)
        if key in self._cache:
            self._hits += 1
            return self._cache[key]

        self._misses += 1
        result = self._wrapped.predict(image, confidence)
        # FIFO simple para no crecer indefinidamente: si el caché está lleno,
        # tiro la entrada más vieja.
        if len(self._cache) >= self._max_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = result
        return result

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        hit_rate = self._hits / total if total else 0.0
        return {"hits": self._hits, "misses": self._misses, "hit_rate": round(hit_rate, 3)}


class LoggingDetector(DetectorDecorator):
    """Loguea cada llamada a predict con el tamaño de la imagen y el resultado."""

    def __init__(self, wrapped, logger: Optional[logging.Logger] = None) -> None:
        super().__init__(wrapped)
        self._logger = logger or logging.getLogger("detector")

    def predict(self, image: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> DetectionResult:
        result = self._wrapped.predict(image, confidence)
        self._logger.info(
            "predict shape=%s thresh=%.2f detections=%d max_conf=%.2f",
            image.shape, confidence, result.count, result.max_confidence,
        )
        return result


class MetricsDetector(DetectorDecorator):
    """Acumula métricas: cantidad de llamadas, total de detecciones y tiempo total."""

    def __init__(self, wrapped) -> None:
        super().__init__(wrapped)
        self._calls = 0
        self._total_detections = 0
        self._total_time_s = 0.0

    def predict(self, image: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> DetectionResult:
        # perf_counter es el reloj más preciso de Python para medir intervalos.
        t0 = time.perf_counter()
        result = self._wrapped.predict(image, confidence)
        self._total_time_s += time.perf_counter() - t0
        self._calls += 1
        self._total_detections += result.count
        return result

    @property
    def metrics(self) -> dict:
        avg = self._total_time_s / self._calls if self._calls else 0.0
        return {
            "calls": self._calls,
            "total_detections": self._total_detections,
            "total_time_s": round(self._total_time_s, 4),
            "avg_time_s": round(avg, 4),
        }
