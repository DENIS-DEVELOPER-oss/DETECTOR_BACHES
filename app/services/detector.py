from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from ultralytics import YOLO

from app.config import CLASS_NAMES_ES, DEFAULT_CONFIDENCE, MODEL_PATH
from app.models import BoundingBox, Detection, DetectionResult


class PotholeDetector:
    """Wrapper Singleton sobre YOLO. El modelo se carga una sola vez por proceso."""

    _instance: Optional["PotholeDetector"] = None
    _initialized: bool = False

    def __new__(cls, model_path: Optional[Path] = None,
                device: Optional[Union[int, str]] = None) -> "PotholeDetector":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_path: Optional[Path] = None,
                 device: Optional[Union[int, str]] = None) -> None:
        if self._initialized:
            return
        path = Path(model_path) if model_path else MODEL_PATH
        self._model = YOLO(str(path))
        self._model_path = path
        self._device = self._resolve_device(device)
        if self._device is not None:
            self._model.to(self._device)
        raw_names: dict[int, str] = dict(self._model.names)
        self._class_names: dict[int, str] = {
            cid: CLASS_NAMES_ES.get(name, name) for cid, name in raw_names.items()
        }
        PotholeDetector._initialized = True

    @staticmethod
    def _resolve_device(requested: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        if requested is not None:
            return requested
        try:
            import torch
            if torch.cuda.is_available():
                return 0
        except ImportError:
            pass
        return "cpu"

    @property
    def device(self) -> Optional[Union[int, str]]:
        return self._device

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._class_names)

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        imgsz: int = 640,
        augment: bool = False,
    ) -> DetectionResult:
        """Corre inferencia sobre una imagen BGR y empaqueta el resultado."""
        use_half = isinstance(self._device, int)

        raw = self._model.predict(
            source=image, conf=confidence, device=self._device,
            imgsz=imgsz, half=use_half, augment=augment, verbose=False,
        )[0]

        detections: list[Detection] = []
        if raw.boxes is not None and len(raw.boxes) > 0:
            xyxy = raw.boxes.xyxy.cpu().numpy()
            confs = raw.boxes.conf.cpu().numpy()
            class_ids = raw.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, class_ids):
                box = BoundingBox(
                    x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                    confidence=float(conf),
                )
                detections.append(
                    Detection(
                        class_id=int(cid),
                        class_name=self._class_names.get(int(cid), str(cid)),
                        box=box,
                    )
                )

        return DetectionResult(image=image, detections=detections)

    @classmethod
    def reset(cls) -> None:
        """Solo para tests: descarta la instancia."""
        cls._instance = None
        cls._initialized = False
