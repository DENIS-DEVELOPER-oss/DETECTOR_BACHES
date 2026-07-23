from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class ValidationResult:
    """Respuesta de un validador."""
    passed: bool
    reason: Optional[str] = None
    checker: Optional[str] = None

    @classmethod
    def ok(cls) -> "ValidationResult":
        return cls(passed=True)

    @classmethod
    def fail(cls, reason: str, checker: str) -> "ValidationResult":
        return cls(passed=False, reason=reason, checker=checker)


class ImageValidator(ABC):
    """Base de la cadena. Cada nodo conoce al siguiente (o a None)."""

    def __init__(self) -> None:
        self._next: Optional["ImageValidator"] = None

    def set_next(self, other: "ImageValidator") -> "ImageValidator":
        self._next = other
        return other

    def validate(self, image: np.ndarray) -> ValidationResult:
        result = self.check(image)
        if not result.passed:
            return result
        if self._next is not None:
            return self._next.validate(image)
        return ValidationResult.ok()

    @abstractmethod
    def check(self, image: np.ndarray) -> ValidationResult:
        ...


class SizeValidator(ImageValidator):
    """Rechaza imágenes debajo de un tamaño mínimo."""

    def __init__(self, min_side: int = 200) -> None:
        super().__init__()
        self._min_side = min_side

    def check(self, image: np.ndarray) -> ValidationResult:
        h, w = image.shape[:2]
        if min(h, w) < self._min_side:
            return ValidationResult.fail(
                reason=f"Imagen muy pequeña ({w}×{h}). Mínimo {self._min_side}px por lado.",
                checker="SizeValidator",
            )
        return ValidationResult.ok()


class BrightnessValidator(ImageValidator):
    """Rechaza imágenes demasiado oscuras o sobreexpuestas."""

    def __init__(self, min_mean: float = 30.0, max_mean: float = 235.0) -> None:
        super().__init__()
        self._min_mean = min_mean
        self._max_mean = max_mean

    def check(self, image: np.ndarray) -> ValidationResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())

        if mean < self._min_mean:
            return ValidationResult.fail(
                reason=f"Imagen muy oscura (brillo medio {mean:.0f}/255).",
                checker="BrightnessValidator",
            )
        if mean > self._max_mean:
            return ValidationResult.fail(
                reason=f"Imagen sobreexpuesta (brillo medio {mean:.0f}/255).",
                checker="BrightnessValidator",
            )
        return ValidationResult.ok()


class BlurValidator(ImageValidator):
    """Rechaza imágenes borrosas usando varianza del Laplaciano."""

    def __init__(self, min_variance: float = 40.0) -> None:
        super().__init__()
        self._min_variance = min_variance

    def check(self, image: np.ndarray) -> ValidationResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if variance < self._min_variance:
            return ValidationResult.fail(
                reason=f"Imagen borrosa (nitidez {variance:.1f}, mínimo {self._min_variance}).",
                checker="BlurValidator",
            )
        return ValidationResult.ok()


def build_default_chain() -> ImageValidator:
    """Cadena por defecto: tamaño → brillo → nitidez."""
    size = SizeValidator(min_side=200)
    brightness = BrightnessValidator(min_mean=30.0, max_mean=235.0)
    blur = BlurValidator(min_variance=40.0)
    size.set_next(brightness).set_next(blur)
    return size
