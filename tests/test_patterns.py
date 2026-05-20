from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import BoundingBox, Detection, DetectionResult
from app.services import (
    BoxRenderer,
    CachedDetector,
    CameraProcessor,
    ClassicRenderer,
    DetectorDecorator,
    ImageProcessor,
    LabeledRenderer,
    LoggingDetector,
    MetricsDetector,
    MinimalRenderer,
    PotholeDetector,
    ProcessorFactory,
    VideoProcessor,
)


def _blank(h: int = 100, w: int = 100) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _result_with_one_box() -> DetectionResult:
    return DetectionResult(
        image=_blank(200, 200),
        detections=[
            Detection(
                class_id=0,
                class_name="pothole",
                box=BoundingBox(20, 20, 120, 100, 0.85),
            )
        ],
    )


@pytest.fixture
def detector():
    PotholeDetector.reset()
    with patch("app.services.detector.YOLO") as yolo_cls:
        model = MagicMock()
        model.names = {0: "pothole"}
        yolo_cls.return_value = model
        det = PotholeDetector(model_path="fake.pt")
        det._model = model
        yield det
    PotholeDetector.reset()


# ============================================================
# STRATEGY: BoxRenderer
# ============================================================


class TestBoxRenderer:
    def test_no_se_puede_instanciar_la_base(self):
        with pytest.raises(TypeError):
            BoxRenderer()  # type: ignore[abstract]

    def test_los_tres_renderers_devuelven_copia(self):
        result = _result_with_one_box()
        for renderer in (ClassicRenderer(), MinimalRenderer(), LabeledRenderer()):
            out = renderer.render(result)
            assert out.shape == result.image.shape
            # La imagen original sigue completamente en negro.
            assert result.image.sum() == 0
            # La salida tiene píxeles modificados.
            assert out.sum() > 0

    def test_renderers_producen_salidas_distintas(self):
        result = _result_with_one_box()
        classic = ClassicRenderer().render(result)
        minimal = MinimalRenderer().render(result)
        labeled = LabeledRenderer().render(result)

        # Si los renderers dibujan distinto, las imágenes no deben ser iguales.
        assert not np.array_equal(classic, minimal)
        assert not np.array_equal(classic, labeled)
        assert not np.array_equal(minimal, labeled)

    def test_procesador_usa_el_renderer_inyectado(self, detector):
        spy = MagicMock(spec=BoxRenderer)
        spy.render.return_value = _blank(50, 50)
        # Le paso un detector que devuelve detecciones vacías para simplificar.
        detector._model.predict.return_value = [MagicMock(boxes=MagicMock(__len__=lambda s: 0))]

        proc = ImageProcessor(detector, renderer=spy)
        # encode + decode de un jpeg real para que process funcione
        import cv2
        ok, buf = cv2.imencode(".jpg", _blank(50, 50))
        proc.process(buf.tobytes())

        spy.render.assert_called_once()

    def test_setter_de_renderer_cambia_estilo_en_caliente(self, detector):
        proc = ImageProcessor(detector)
        assert isinstance(proc.renderer, ClassicRenderer)
        proc.renderer = MinimalRenderer()
        assert isinstance(proc.renderer, MinimalRenderer)


# ============================================================
# DECORATOR: DetectorDecorator y sus tres concretos
# ============================================================


class TestDetectorDecorator:
    def test_no_se_puede_instanciar_la_base(self, detector):
        with pytest.raises(TypeError):
            DetectorDecorator(detector)  # type: ignore[abstract]

    def test_cached_detector_no_reinvoca_para_la_misma_entrada(self, detector):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        cached = CachedDetector(detector)
        img = _blank()

        cached.predict(img, confidence=0.5)
        cached.predict(img, confidence=0.5)
        cached.predict(img, confidence=0.5)

        # El detector real solo se llamó una vez aunque pedimos 3.
        assert detector._model.predict.call_count == 1
        assert cached.stats == {"hits": 2, "misses": 1, "hit_rate": pytest.approx(0.667, abs=0.01)}

    def test_cached_detector_distingue_threshold(self, detector):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        cached = CachedDetector(detector)
        img = _blank()

        cached.predict(img, confidence=0.3)
        cached.predict(img, confidence=0.7)
        # Mismo frame pero distinto threshold: son dos entradas distintas.
        assert detector._model.predict.call_count == 2

    def test_cached_detector_evicta_cuando_se_llena(self, detector):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        cached = CachedDetector(detector, max_size=2)
        # Tres imágenes distintas → la primera se elimina
        for i in range(3):
            img = np.full((10, 10, 3), i, dtype=np.uint8)
            cached.predict(img)
        assert len(cached._cache) == 2

    def test_logging_detector_emite_log(self, detector, caplog):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        logged = LoggingDetector(detector, logger=logging.getLogger("test-detector"))

        with caplog.at_level(logging.INFO, logger="test-detector"):
            logged.predict(_blank(), confidence=0.6)

        assert any("predict" in m for m in caplog.messages)

    def test_metrics_detector_acumula(self, detector):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        metrics = MetricsDetector(detector)

        for _ in range(3):
            metrics.predict(_blank())

        m = metrics.metrics
        assert m["calls"] == 3
        assert m["total_detections"] == 0
        assert m["total_time_s"] >= 0.0

    def test_decoradores_se_pueden_apilar(self, detector):
        detector._model.predict.return_value = [
            MagicMock(boxes=MagicMock(__len__=lambda s: 0))
        ]
        # Decorator clásico: caché sobre métricas sobre log sobre el detector real.
        stacked = CachedDetector(MetricsDetector(LoggingDetector(detector)))

        img = _blank()
        stacked.predict(img)
        stacked.predict(img)

        # Solo una inferencia real (la 2da viene del caché).
        assert detector._model.predict.call_count == 1

    def test_decorador_expone_propiedades_del_envuelto(self, detector):
        cached = CachedDetector(detector)
        # Las propiedades device/model_path/class_names llegan desde el detector.
        assert cached.device == detector.device
        assert cached.model_path == detector.model_path
        assert cached.class_names == detector.class_names


# ============================================================
# FACTORY: ProcessorFactory
# ============================================================


class TestProcessorFactory:
    def test_from_file_jpg_devuelve_image_processor(self, detector):
        proc = ProcessorFactory.from_file("foto.jpg", detector=detector)
        assert isinstance(proc, ImageProcessor)

    def test_from_file_png_devuelve_image_processor(self, detector):
        proc = ProcessorFactory.from_file("foto.PNG", detector=detector)
        assert isinstance(proc, ImageProcessor)

    def test_from_file_mp4_devuelve_video_processor(self, detector):
        proc = ProcessorFactory.from_file("clip.mp4", detector=detector)
        assert isinstance(proc, VideoProcessor)

    def test_from_file_extension_invalida(self, detector):
        with pytest.raises(ValueError, match="no soportada"):
            ProcessorFactory.from_file("archivo.exe", detector=detector)

    def test_for_camera_devuelve_camera_processor(self, detector):
        proc = ProcessorFactory.for_camera(detector=detector)
        assert isinstance(proc, CameraProcessor)

    def test_factory_propaga_renderer(self, detector):
        custom_renderer = MinimalRenderer()
        proc = ProcessorFactory.from_file("foto.jpg", detector=detector, renderer=custom_renderer)
        assert proc.renderer is custom_renderer

    def test_factory_propaga_confidence(self, detector):
        proc = ProcessorFactory.from_file("foto.jpg", detector=detector, confidence=0.8)
        assert proc.confidence == 0.8
