from __future__ import annotations

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from app.models import BoundingBox, Detection, DetectionResult
from app.services import (
    BaseProcessor,
    CameraProcessor,
    ImageProcessor,
    PotholeDetector,
    VideoProcessor,
)


# ---------- helpers ----------


def _blank_image(h: int = 100, w: int = 100) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _fake_yolo_result(boxes_xyxy: list[tuple[float, float, float, float]],
                     confs: list[float],
                     class_ids: list[int]):
    """Imita la forma del objeto que devuelve ultralytics.YOLO.predict()[0]."""
    raw = MagicMock()
    if not boxes_xyxy:
        raw.boxes = MagicMock()
        raw.boxes.__len__.return_value = 0
        return raw

    boxes = MagicMock()
    boxes.__len__.return_value = len(boxes_xyxy)

    xyxy_tensor = MagicMock()
    xyxy_tensor.cpu.return_value.numpy.return_value = np.array(boxes_xyxy, dtype=np.float32)
    conf_tensor = MagicMock()
    conf_tensor.cpu.return_value.numpy.return_value = np.array(confs, dtype=np.float32)
    cls_tensor = MagicMock()
    cls_tensor.cpu.return_value.numpy.return_value = np.array(class_ids, dtype=np.float32)

    boxes.xyxy = xyxy_tensor
    boxes.conf = conf_tensor
    boxes.cls = cls_tensor
    raw.boxes = boxes
    return raw


@pytest.fixture
def detector():
    """Detector con el modelo YOLO mockeado. No carga el .pt real."""
    PotholeDetector.reset()
    with patch("app.services.detector.YOLO") as yolo_cls:
        model = MagicMock()
        model.names = {0: "pothole"}
        yolo_cls.return_value = model
        det = PotholeDetector(model_path="fake.pt")
        det._model = model  # referencia directa para que los tests configuren su comportamiento
        yield det
    PotholeDetector.reset()


# ---------- PotholeDetector ----------


class TestPotholeDetector:
    def test_es_singleton(self, detector):
        otra = PotholeDetector(model_path="otra_ruta.pt")
        assert otra is detector
        assert otra.model_path == detector.model_path  # no recargó

    def test_class_names_se_expone_como_copia(self, detector):
        names = detector.class_names
        names[99] = "no-debe-mutar"
        assert 99 not in detector.class_names

    def test_predict_sin_detecciones(self, detector):
        detector._model.predict.return_value = [_fake_yolo_result([], [], [])]
        result = detector.predict(_blank_image(), confidence=0.5)
        assert isinstance(result, DetectionResult)
        assert result.count == 0

    def test_predict_construye_objetos_del_dominio(self, detector):
        detector._model.predict.return_value = [
            _fake_yolo_result(
                boxes_xyxy=[(10, 20, 110, 70), (0, 0, 50, 50)],
                confs=[0.9, 0.6],
                class_ids=[0, 0],
            )
        ]
        result = detector.predict(_blank_image(), confidence=0.3)

        assert result.count == 2
        # El detector traduce "pothole" -> "Bache" al construir las detecciones.
        assert all(d.class_name == "Bache" for d in result)
        assert result.detections[0].box.width == 100
        assert result.detections[0].confidence == pytest.approx(0.9, abs=1e-6)


# ---------- BaseProcessor (abstracción) ----------


class TestBaseProcessor:
    def test_no_se_puede_instanciar_directamente(self, detector):
        with pytest.raises(TypeError):
            BaseProcessor(detector)  # type: ignore[abstract]

    def test_setter_de_confianza_valida_rango(self, detector):
        proc = ImageProcessor(detector)
        proc.confidence = 0.3
        assert proc.confidence == 0.3
        with pytest.raises(ValueError):
            proc.confidence = 1.5

    def test_draw_detections_dibuja_sobre_copia(self, detector):
        proc = ImageProcessor(detector)
        img = _blank_image(200, 200)
        result = DetectionResult(
            image=img,
            detections=[
                Detection(
                    class_id=0,
                    class_name="pothole",
                    box=BoundingBox(10, 10, 100, 80, 0.9),
                )
            ],
        )
        annotated = proc._draw_detections(result)
        assert annotated.shape == img.shape
        # la imagen original sigue completamente en negro
        assert img.sum() == 0
        # la anotada tiene píxeles modificados (las cajas)
        assert annotated.sum() > 0


# ---------- ImageProcessor ----------


class TestImageProcessor:
    def test_process_decodifica_y_anota(self, detector):
        # Devolvemos una detección falsa para verificar el pipeline completo.
        detector._model.predict.return_value = [
            _fake_yolo_result(boxes_xyxy=[(5, 5, 50, 50)], confs=[0.8], class_ids=[0])
        ]

        # JPEG real en memoria para que cv2.imdecode tenga algo que parsear.
        ok, buf = cv2.imencode(".jpg", _blank_image(100, 100))
        assert ok

        proc = ImageProcessor(detector)
        result = proc.process(buf.tobytes())

        assert result.count == 1
        assert result.image.shape == (100, 100, 3)

    def test_process_rechaza_bytes_invalidos(self, detector):
        proc = ImageProcessor(detector)
        with pytest.raises(ValueError):
            proc.process(b"no soy una imagen")


# ---------- CameraProcessor ----------


class TestCameraProcessor:
    def test_process_pasa_el_frame_al_detector(self, detector):
        detector._model.predict.return_value = [_fake_yolo_result([], [], [])]
        proc = CameraProcessor(detector)
        frame = _blank_image()
        result = proc.process(frame)
        assert isinstance(result, DetectionResult)
        detector._model.predict.assert_called_once()

    def test_stream_jpeg_emite_frames_hasta_que_la_captura_termina(self, detector):
        detector._model.predict.return_value = [_fake_yolo_result([], [], [])]

        cap = MagicMock()
        # Tres frames y luego fin de stream
        cap.read.side_effect = [
            (True, _blank_image()),
            (True, _blank_image()),
            (True, _blank_image()),
            (False, None),
        ]

        proc = CameraProcessor(detector)
        frames = list(proc.stream_jpeg(cap))
        assert len(frames) == 3
        assert all(isinstance(f, bytes) and len(f) > 0 for f in frames)


# ---------- VideoProcessor ----------


class TestVideoProcessor:
    def test_process_itera_frames_y_devuelve_stats(self, detector, tmp_path):
        # Genera un video pequeño real en disco con OpenCV.
        video_path = tmp_path / "in.mp4"
        out_path = tmp_path / "out.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64)
        )
        for _ in range(5):
            writer.write(_blank_image(64, 64))
        writer.release()

        # 5 llamadas a predict, alternando detecciones / nada.
        detector._model.predict.side_effect = [
            [_fake_yolo_result([(1, 1, 10, 10)], [0.8], [0])],
            [_fake_yolo_result([], [], [])],
            [_fake_yolo_result([(2, 2, 20, 20), (3, 3, 30, 30)], [0.7, 0.6], [0, 0])],
            [_fake_yolo_result([], [], [])],
            [_fake_yolo_result([(4, 4, 40, 40)], [0.9], [0])],
        ]

        proc = VideoProcessor(detector)
        stats = proc.process(video_path, out_path)

        assert stats.total_frames == 5
        assert stats.frames_with_detections == 3
        assert stats.total_detections == 4
        assert stats.detection_rate == pytest.approx(0.6)
        assert out_path.exists() and out_path.stat().st_size > 0
