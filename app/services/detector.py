from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from ultralytics import YOLO

from app.config import CLASS_NAMES_ES, DEFAULT_CONFIDENCE, MODEL_PATH
from app.models import BoundingBox, Detection, DetectionResult


# Esta clase es un Singleton. La idea: el modelo YOLO pesa varios MB y carga
# tarda segundos. Lo quiero cargar UNA SOLA VEZ y reutilizar la misma
# instancia en todas las rutas. Si cualquiera escribe PotholeDetector() va a
# recibir siempre el mismo objeto.
class PotholeDetector:
    """Wrapper Singleton sobre YOLO. El modelo se carga una sola vez por proceso."""

    # Estos dos viven en la CLASE, no en la instancia. Son los que mantienen
    # el estado global del singleton entre llamadas.
    _instance: Optional["PotholeDetector"] = None
    _initialized: bool = False

    def __new__(cls, model_path: Optional[Path] = None,
                device: Optional[Union[int, str]] = None) -> "PotholeDetector":
        # __new__ es el método que REALMENTE crea el objeto, antes de __init__.
        # Si ya existe una instancia, devuelvo esa misma en lugar de crear otra.
        # Acá está la magia del Singleton.
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_path: Optional[Path] = None,
                 device: Optional[Union[int, str]] = None) -> None:
        # __init__ corre cada vez que alguien escribe PotholeDetector(...).
        # Si no pongo esta guarda, volvería a cargar el modelo en cada llamada
        # y se pierde el sentido del Singleton.
        if self._initialized:
            return
        path = Path(model_path) if model_path else MODEL_PATH
        self._model = YOLO(str(path))      # acá se lee el .pt del disco
        self._model_path = path
        self._device = self._resolve_device(device)
        if self._device is not None:
            self._model.to(self._device)   # mueve los pesos a GPU si hay
        # Tomo los nombres originales del modelo (en inglés) y los traduzco a
        # español usando el dict de config. Si una clase no tiene traducción,
        # queda con su nombre original. Esto se hace UNA sola vez al cargar.
        raw_names: dict[int, str] = dict(self._model.names)
        self._class_names: dict[int, str] = {
            cid: CLASS_NAMES_ES.get(name, name) for cid, name in raw_names.items()
        }
        PotholeDetector._initialized = True

    @staticmethod
    def _resolve_device(requested: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        # @staticmethod = no usa ni self ni cls. Es solo una función auxiliar
        # que vive dentro de la clase porque tiene sentido agruparla acá.
        # Si me pasaron un device específico lo respeto. Si no, intento usar
        # la GPU automáticamente y si no hay, caigo a CPU.
        if requested is not None:
            return requested
        try:
            import torch
            if torch.cuda.is_available():
                return 0
        except ImportError:
            pass
        return "cpu"

    # Atributos privados (con guion bajo) expuestos por property.
    # Así desde afuera se pueden LEER pero no reasignar accidentalmente.

    @property
    def device(self) -> Optional[Union[int, str]]:
        return self._device

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def class_names(self) -> dict[int, str]:
        # Devuelvo una copia del dict, no el original. Si devolviera self._class_names
        # alguien podría hacer detector.class_names[0] = "otra cosa" y romper
        # todo. Con dict(...) me protejo de eso.
        return dict(self._class_names)

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> DetectionResult:
        """Corre inferencia sobre una imagen BGR y empaqueta el resultado en objetos del dominio."""
        # YOLO.predict devuelve una lista (uno por imagen del batch). Como yo
        # le mando una sola imagen, tomo el primero con [0].
        raw = self._model.predict(
            source=image, conf=confidence, device=self._device, verbose=False,
        )[0]

        # Esta parte es importante: traduzco la salida cruda de YOLO a MIS
        # objetos (BoundingBox, Detection). El resto de la app nunca toca a
        # YOLO directamente. Si mañana cambio de modelo (Detectron2, YOLOv9...),
        # solo cambio este método.
        detections: list[Detection] = []
        if raw.boxes is not None and len(raw.boxes) > 0:
            # YOLO devuelve tensores en GPU. .cpu().numpy() los trae a la CPU
            # y los convierte a arrays normales que puedo iterar en Python.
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
        """Solo para tests: descarta la instancia y obliga a recargar el modelo."""
        # En un Singleton "puro" no existiría esto. Lo agregué para que cada
        # test arranque limpio sin que uno contamine al siguiente. En producción
        # no se llama nunca.
        cls._instance = None
        cls._initialized = False
