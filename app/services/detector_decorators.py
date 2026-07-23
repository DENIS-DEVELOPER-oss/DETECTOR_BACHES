from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np

from app.config import DEFAULT_CONFIDENCE
from app.models import DetectionResult
from app.services.detector import PotholeDetector


class DetectorDecorator(ABC):
    """Base para decoradores que envuelven un detector."""

    def __init__(self, wrapped: Union["PotholeDetector", "DetectorDecorator"]) -> None:
        self._wrapped = wrapped

    @abstractmethod
    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        **kwargs,
    ) -> DetectionResult:
        ...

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
    """Memoriza predicciones: misma imagen + threshold no vuelve a inferir."""

    def __init__(self, wrapped, max_size: int = 32) -> None:
        super().__init__(wrapped)
        self._cache: dict = {}
        self._max_size = max_size
        self._hits = 0
        self._misses = 0

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        **kwargs,
    ) -> DetectionResult:
        # Los kwargs entran en la clave: augment=True y augment=False son cachés distintos
        key = (hash(image.tobytes()), confidence, tuple(sorted(kwargs.items())))
        if key in self._cache:
            self._hits += 1
            return self._cache[key]

        self._misses += 1
        result = self._wrapped.predict(image, confidence, **kwargs)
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
    """Loguea cada llamada a predict."""

    def __init__(self, wrapped, logger: Optional[logging.Logger] = None) -> None:
        super().__init__(wrapped)
        self._logger = logger or logging.getLogger("detector")

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        **kwargs,
    ) -> DetectionResult:
        result = self._wrapped.predict(image, confidence, **kwargs)
        self._logger.info(
            "predict shape=%s thresh=%.2f detections=%d max_conf=%.2f",
            image.shape, confidence, result.count, result.max_confidence,
        )
        return result


class MetricsDetector(DetectorDecorator):
    """Acumula métricas: llamadas, detecciones totales y tiempo total."""

    def __init__(self, wrapped) -> None:
        super().__init__(wrapped)
        self._calls = 0
        self._total_detections = 0
        self._total_time_s = 0.0

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        **kwargs,
    ) -> DetectionResult:
        t0 = time.perf_counter()
        result = self._wrapped.predict(image, confidence, **kwargs)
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
