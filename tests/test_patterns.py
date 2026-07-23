from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import BoundingBox, Detection, DetectionResult, PotholeRecord, Severity
from app.services import (
    BlurValidator,
    BoxRenderer,
    BrightnessValidator,
    CachedDetector,
    CameraProcessor,
    ClassicRenderer,
    DetectorDecorator,
    ImageProcessor,
    ImageValidator,
    LabeledRenderer,
    LoggingDetector,
    LoggingSubscriber,
    MetricsDetector,
    MinimalRenderer,
    PotholeDetector,
    PotholeEventBus,
    PotholeSubscriber,
    ProcessorFactory,
    SeverityAlertSubscriber,
    SizeValidator,
    ValidationResult,
    VideoProcessor,
    build_default_chain,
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




class TestImageValidators:
    def test_no_se_puede_instanciar_la_base(self):
        with pytest.raises(TypeError):
            ImageValidator()  # type: ignore[abstract]

    def test_size_validator_rechaza_pequenas(self):
        v = SizeValidator(min_side=200)
        pequena = _blank(100, 100)
        result = v.check(pequena)
        assert not result.passed
        assert result.checker == "SizeValidator"
        assert "pequeña" in result.reason.lower()

    def test_size_validator_acepta_grandes(self):
        v = SizeValidator(min_side=200)
        grande = _blank(400, 400)
        assert v.check(grande).passed

    def test_brightness_validator_rechaza_muy_oscura(self):
        v = BrightnessValidator(min_mean=30.0, max_mean=235.0)
        oscura = np.full((400, 400, 3), 10, dtype=np.uint8)  # casi negra
        result = v.check(oscura)
        assert not result.passed
        assert "oscura" in result.reason.lower()

    def test_brightness_validator_rechaza_sobreexpuesta(self):
        v = BrightnessValidator(min_mean=30.0, max_mean=235.0)
        blanca = np.full((400, 400, 3), 250, dtype=np.uint8)
        result = v.check(blanca)
        assert not result.passed
        assert "sobreexpuesta" in result.reason.lower()

    def test_blur_validator_rechaza_uniforme(self):
        # Una imagen uniforme (todo gris) tiene varianza 0 en su Laplaciano.
        v = BlurValidator(min_variance=40.0)
        uniforme = np.full((400, 400, 3), 128, dtype=np.uint8)
        result = v.check(uniforme)
        assert not result.passed
        assert "borrosa" in result.reason.lower()

    def test_blur_validator_acepta_con_bordes(self):
        # Una imagen con líneas contrastadas tiene alto Laplaciano.
        v = BlurValidator(min_variance=40.0)
        con_bordes = np.zeros((400, 400, 3), dtype=np.uint8)
        # Dibujo 20 líneas blancas verticales alternando cada 10 px:
        # crea muchos bordes y por ende alta varianza en el Laplaciano.
        for x in range(0, 400, 20):
            con_bordes[:, x:x+2] = 255
        assert v.check(con_bordes).passed

    def test_cadena_corta_en_el_primer_fallo(self):
        # Encadeno tres validadores. Si el primero rechaza, el segundo NO debe
        # ejecutarse. Uso un mock para verificar que su check() nunca se llama.
        size = SizeValidator(min_side=200)
        brightness_spy = MagicMock(spec=ImageValidator)
        size.set_next(brightness_spy)

        pequena = _blank(50, 50)   # falla en size
        result = size.validate(pequena)
        assert not result.passed
        assert result.checker == "SizeValidator"
        brightness_spy.validate.assert_not_called()

    def test_cadena_completa_pasa_cuando_todos_ok(self):
        chain = build_default_chain()
        # Imagen 400x400 con líneas contrastadas (nítida) y brillo intermedio.
        good = np.full((400, 400, 3), 128, dtype=np.uint8)
        for x in range(0, 400, 20):
            good[:, x:x+2] = 255
        assert chain.validate(good).passed

    def test_validation_result_es_value_object(self):
        # Dos resultados con los mismos campos deben ser iguales por VALOR.
        a = ValidationResult.fail("motivo", "MyChecker")
        b = ValidationResult.fail("motivo", "MyChecker")
        assert a == b
        # Y también inmutables (frozen=True).
        with pytest.raises(Exception):
            a.passed = True  # type: ignore[misc]




def _fake_record(severity: Severity = Severity.LEVE) -> PotholeRecord:
    return PotholeRecord(
        image_filename="x.jpg",
        detections_count=1,
        max_confidence=0.9,
        area_ratio=0.02,
        image_width=100,
        image_height=100,
        severity=severity,
    )


class TestEventBus:
    def test_no_se_puede_instanciar_la_base_subscriber(self):
        with pytest.raises(TypeError):
            PotholeSubscriber()  # type: ignore[abstract]

    def test_bus_notifica_a_todos_los_suscriptores(self):
        bus = PotholeEventBus()

        # Dos suscriptores mock: los dos deben recibir el mismo evento.
        sub1 = MagicMock(spec=PotholeSubscriber)
        sub2 = MagicMock(spec=PotholeSubscriber)
        bus.subscribe(sub1)
        bus.subscribe(sub2)

        record = _fake_record()
        bus.publish(record)

        sub1.on_pothole_detected.assert_called_once_with(record)
        sub2.on_pothole_detected.assert_called_once_with(record)
        assert bus.subscriber_count == 2

    def test_unsubscribe_elimina_del_bus(self):
        bus = PotholeEventBus()
        sub = MagicMock(spec=PotholeSubscriber)
        bus.subscribe(sub)
        bus.unsubscribe(sub)

        bus.publish(_fake_record())
        sub.on_pothole_detected.assert_not_called()
        assert bus.subscriber_count == 0

    def test_bus_aisla_fallos_de_un_suscriptor(self):
        # Si un suscriptor lanza excepción, el resto igual debe recibir la notif.
        # Este comportamiento es CRÍTICO en Observer bien implementado.
        bus = PotholeEventBus()
        roto = MagicMock(spec=PotholeSubscriber)
        roto.on_pothole_detected.side_effect = RuntimeError("boom")
        sano = MagicMock(spec=PotholeSubscriber)
        bus.subscribe(roto)
        bus.subscribe(sano)

        # No debe propagar la excepción.
        bus.publish(_fake_record())
        sano.on_pothole_detected.assert_called_once()

    def test_severity_alert_solo_reacciona_a_graves(self):
        alert = SeverityAlertSubscriber()

        # Leve y moderado: ignorados
        alert.on_pothole_detected(_fake_record(Severity.LEVE))
        alert.on_pothole_detected(_fake_record(Severity.MODERADO))
        assert alert.grave_count == 0

        # Grave: incrementa el contador
        alert.on_pothole_detected(_fake_record(Severity.GRAVE))
        alert.on_pothole_detected(_fake_record(Severity.GRAVE))
        assert alert.grave_count == 2

    def test_logging_subscriber_no_falla_sin_gps(self):
        # Un bache sin GPS debe loggearse igual sin lanzar excepción.
        sub = LoggingSubscriber()
        record = _fake_record()
        assert not record.has_location
        # No espero valor de retorno, solo que no lance.
        sub.on_pothole_detected(record)
