from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from app.config import ALLOWED_IMAGE_EXTS, ALLOWED_VIDEO_EXTS, DEFAULT_CONFIDENCE
from app.services.base_processor import BaseProcessor
from app.services.camera_processor import CameraProcessor
from app.services.detector import PotholeDetector
from app.services.image_processor import ImageProcessor
from app.services.renderers import BoxRenderer
from app.services.video_processor import VideoProcessor


class ProcessorFactory:
    """Crea el procesador adecuado según la fuente."""

    @staticmethod
    def from_file(
        path: Union[str, Path],
        detector: Optional[PotholeDetector] = None,
        confidence: float = DEFAULT_CONFIDENCE,
        renderer: Optional[BoxRenderer] = None,
    ) -> BaseProcessor:
        ext = Path(path).suffix.lower()
        detector = detector or PotholeDetector()

        if ext in ALLOWED_IMAGE_EXTS:
            return ImageProcessor(detector, confidence=confidence, renderer=renderer)
        if ext in ALLOWED_VIDEO_EXTS:
            return VideoProcessor(detector, confidence=confidence, renderer=renderer)
        raise ValueError(
            f"Extensión no soportada: {ext}. "
            f"Usa una de: {sorted(ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS)}"
        )

    @staticmethod
    def for_camera(
        detector: Optional[PotholeDetector] = None,
        confidence: float = DEFAULT_CONFIDENCE,
        renderer: Optional[BoxRenderer] = None,
    ) -> CameraProcessor:
        return CameraProcessor(
            detector or PotholeDetector(),
            confidence=confidence,
            renderer=renderer,
        )
