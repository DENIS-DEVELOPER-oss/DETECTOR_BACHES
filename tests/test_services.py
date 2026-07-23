from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from app.models import (
    BoundingBox,
    Detection,
    DetectionResult,
    GpsLocation,
    PotholeRecord,
    Severity,
)
from app.services import (
    BaseProcessor,
    CameraProcessor,
    GeoExtractor,
    ImageProcessor,
    PotholeDetector,
    PotholeRepository,
    TrainingCorpus,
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

    def test_frame_stride_reduce_inferencias(self, detector, tmp_path):
        """Con stride=2 se debe inferir en la mitad de los frames."""
        video_path = tmp_path / "in.mp4"
        out_path = tmp_path / "out.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64)
        )
        for _ in range(6):
            writer.write(_blank_image(64, 64))
        writer.release()

        # Solo se llamará a predict 3 veces (frames 0, 2, 4).
        detector._model.predict.return_value = [_fake_yolo_result([], [], [])]

        proc = VideoProcessor(detector)
        stats = proc.process(video_path, out_path, frame_stride=2)

        assert stats.total_frames == 6
        assert stats.inferences_run == 3
        assert stats.frame_stride == 2
        # El detector real solo recibió 3 llamadas, no 6.
        assert detector._model.predict.call_count == 3


# ---------- PotholeRepository (Repository Pattern + SQLite) ----------


class TestPotholeRepository:
    def _record(self, **overrides):
        defaults = dict(
            image_filename="foto.jpg",
            detections_count=2,
            max_confidence=0.87,
            area_ratio=0.05,
            image_width=640,
            image_height=480,
            location=GpsLocation(latitude=-15.5, longitude=-70.1),
            severity=Severity.MODERADO,
        )
        defaults.update(overrides)
        return PotholeRecord(**defaults)

    def test_save_asigna_id(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        record = self._record()
        assert record.id is None
        saved = repo.save(record)
        assert saved.id is not None
        assert saved.id == record.id  # mismo objeto, id mutado

    def test_count_inicia_en_cero(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        assert repo.count() == 0

    def test_find_by_id_recupera_value_object(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        original = self._record()
        repo.save(original)

        recuperado = repo.find_by_id(original.id)
        assert recuperado is not None
        assert recuperado.image_filename == "foto.jpg"
        assert recuperado.location == original.location   # equality by value
        assert recuperado.severity == Severity.MODERADO

    def test_find_by_id_inexistente(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        assert repo.find_by_id(9999) is None

    def test_find_all_filtra_por_ubicacion(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        repo.save(self._record(image_filename="con_gps.jpg"))
        repo.save(self._record(image_filename="sin_gps.jpg", location=None))

        todos = repo.find_all()
        con_gps = repo.find_all(only_with_location=True)

        assert len(todos) == 2
        assert len(con_gps) == 1
        assert con_gps[0].image_filename == "con_gps.jpg"

    def test_count_by_severity_inicializa_todas_las_claves(self, tmp_path):
        # Aunque la BD esté vacía, las tres claves deben existir con valor 0.
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        stats = repo.count_by_severity()
        assert stats == {"leve": 0, "moderado": 0, "grave": 0}

    def test_count_by_severity_agrupa(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        repo.save(self._record(severity=Severity.LEVE))
        repo.save(self._record(severity=Severity.LEVE))
        repo.save(self._record(severity=Severity.GRAVE))

        stats = repo.count_by_severity()
        assert stats == {"leve": 2, "moderado": 0, "grave": 1}

    def test_delete_all(self, tmp_path):
        repo = PotholeRepository(db_path=tmp_path / "t.db")
        repo.save(self._record())
        assert repo.count() == 1
        repo.delete_all()
        assert repo.count() == 0


# ---------- GeoExtractor (servicio EXIF) ----------


class TestGeoExtractor:
    def _make_image_with_gps(self) -> bytes:
        """
        Construye un JPEG en memoria con metadatos EXIF GPS.
        Uso piexif (viene con Pillow indirectamente) NO está garantizado, así
        que en su lugar mockeo el _getexif directamente en las pruebas.
        """
        from PIL import Image
        img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return buf.getvalue()

    def test_devuelve_none_si_la_imagen_no_tiene_exif(self):
        extractor = GeoExtractor()
        data = self._make_image_with_gps()
        # La imagen recién creada con PIL no trae EXIF GPS.
        assert extractor.extract_from_bytes(data) is None

    def test_devuelve_none_si_los_bytes_no_son_imagen(self):
        extractor = GeoExtractor()
        assert extractor.extract_from_bytes(b"esto no es una imagen") is None

    def test_extrae_gps_cuando_el_exif_lo_incluye(self):
        """
        Mockeo Image.open para simular una foto del celular con GPS en su EXIF.
        Reproduce el escenario real sin necesidad de armar un JPEG con piexif.
        """
        from PIL.ExifTags import GPSTAGS, TAGS

        # IDs reales del EXIF (no inventados): 34853 = GPSInfo
        gps_info_id = next(k for k, v in TAGS.items() if v == "GPSInfo")
        lat_id = next(k for k, v in GPSTAGS.items() if v == "GPSLatitude")
        lat_ref_id = next(k for k, v in GPSTAGS.items() if v == "GPSLatitudeRef")
        lon_id = next(k for k, v in GPSTAGS.items() if v == "GPSLongitude")
        lon_ref_id = next(k for k, v in GPSTAGS.items() if v == "GPSLongitudeRef")

        fake_exif = {
            gps_info_id: {
                lat_id: (15.0, 30.0, 0.0),
                lat_ref_id: "S",
                lon_id: (70.0, 8.0, 0.0),
                lon_ref_id: "W",
            }
        }

        fake_image = MagicMock()
        fake_image._getexif = MagicMock(return_value=fake_exif)

        extractor = GeoExtractor()
        with patch("app.services.geolocation.Image.open", return_value=fake_image):
            location = extractor.extract_from_bytes(b"placeholder")

        assert location is not None
        assert location.latitude == pytest.approx(-15.5)
        assert location.longitude == pytest.approx(-70.1333, abs=1e-4)


# ---------- TrainingCorpus (Repository de archivos para reentrenamiento) ---


class TestTrainingCorpus:
    def _sample_detection(self, x1=10, y1=20, x2=110, y2=90, conf=0.85, class_id=0) -> Detection:
        return Detection(
            class_id=class_id,
            class_name="Bache",
            box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf),
        )

    def _tiny_jpeg_bytes(self) -> bytes:
        # Genero un JPEG chico real para que el test simule bytes de imagen
        # de verdad (no un binario cualquiera).
        ok, buf = cv2.imencode(".jpg", _blank_image(100, 100))
        assert ok
        return buf.tobytes()

    def test_add_crea_tres_archivos_correctos(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        detection = self._sample_detection()
        sample_id = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=[detection],
            image_width=640,
            image_height=480,
        )
        # Los tres artefactos deben existir con el mismo stem.
        assert (tmp_path / "corpus" / "images" / f"{sample_id}.jpg").exists()
        assert (tmp_path / "corpus" / "labels" / f"{sample_id}.txt").exists()
        assert (tmp_path / "corpus" / "metadata" / f"{sample_id}.json").exists()

    def test_label_yolo_normaliza_correctamente(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        # Caja 100x100 en imagen 200x200: centro (0.5, 0.5), tamaño (0.5, 0.5)
        detection = self._sample_detection(x1=50, y1=50, x2=150, y2=150)
        sample_id = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=[detection],
            image_width=200,
            image_height=200,
        )
        label = (tmp_path / "corpus" / "labels" / f"{sample_id}.txt").read_text()
        parts = label.strip().split()
        # class_id x_c y_c w h
        assert parts[0] == "0"
        assert float(parts[1]) == pytest.approx(0.5, abs=1e-4)
        assert float(parts[2]) == pytest.approx(0.5, abs=1e-4)
        assert float(parts[3]) == pytest.approx(0.5, abs=1e-4)
        assert float(parts[4]) == pytest.approx(0.5, abs=1e-4)

    def test_metadata_json_valido_y_completo(self, tmp_path):
        import json
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        location = GpsLocation(latitude=-15.5, longitude=-70.1)
        sample_id = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=[self._sample_detection(conf=0.87)],
            image_width=640,
            image_height=480,
            location=location,
            model_version="detector_baches.pt",
            source="upload",
        )
        meta = json.loads(
            (tmp_path / "corpus" / "metadata" / f"{sample_id}.json").read_text()
        )
        assert meta["sample_id"] == sample_id
        assert meta["source"] == "upload"
        assert meta["model_version"] == "detector_baches.pt"
        assert meta["image_width"] == 640
        assert meta["image_height"] == 480
        assert meta["review_status"] == "auto"
        assert meta["location"] == {"latitude": -15.5, "longitude": -70.1}
        assert len(meta["detections"]) == 1
        assert meta["detections"][0]["confidence"] == pytest.approx(0.87)

    def test_count_y_por_status(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        # Guardo tres muestras
        for _ in range(3):
            corpus.add(
                image_bytes=self._tiny_jpeg_bytes(),
                detections=[self._sample_detection()],
                image_width=200, image_height=200,
            )
        assert corpus.count() == 3
        stats = corpus.count_by_review_status()
        assert stats["auto"] == 3
        assert stats["reviewed"] == 0
        assert stats["rejected"] == 0

    def test_mark_review_actualiza_status(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        sample_id = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=[self._sample_detection()],
            image_width=200, image_height=200,
        )
        # Apruebo
        assert corpus.mark_review(sample_id, approved=True)
        stats = corpus.count_by_review_status()
        assert stats["reviewed"] == 1 and stats["auto"] == 0

        # Rechazo otro
        s2 = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=[self._sample_detection()],
            image_width=200, image_height=200,
        )
        corpus.mark_review(s2, approved=False)
        stats = corpus.count_by_review_status()
        assert stats["rejected"] == 1

    def test_mark_review_sample_inexistente(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        assert corpus.mark_review("no_existe", approved=True) is False

    def test_list_recent_ordena_desc(self, tmp_path):
        import time
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        ids = []
        for _ in range(3):
            ids.append(corpus.add(
                image_bytes=self._tiny_jpeg_bytes(),
                detections=[self._sample_detection()],
                image_width=200, image_height=200,
            ))
            # Un microsleep para asegurar sample_ids distintos
            time.sleep(0.01)

        recent = corpus.list_recent(limit=2)
        assert len(recent) == 2
        # El más nuevo primero. Como sample_id incluye timestamp, orden lexicográfico = cronológico.
        assert recent[0]["sample_id"] > recent[1]["sample_id"]

    def test_multiples_detecciones_generan_multiples_lineas(self, tmp_path):
        corpus = TrainingCorpus(root=tmp_path / "corpus")
        detections = [
            self._sample_detection(x1=10, y1=10, x2=50, y2=50),
            self._sample_detection(x1=100, y1=100, x2=180, y2=180),
        ]
        sample_id = corpus.add(
            image_bytes=self._tiny_jpeg_bytes(),
            detections=detections,
            image_width=200, image_height=200,
        )
        label = (tmp_path / "corpus" / "labels" / f"{sample_id}.txt").read_text()
        lines = label.strip().split("\n")
        assert len(lines) == 2
        """
        Mockeo Image.open para simular una foto del celular con GPS en su EXIF.
        Reproduce el escenario real sin necesidad de armar un JPEG con piexif.
        """
        from PIL.ExifTags import GPSTAGS, TAGS

        # IDs reales del EXIF (no inventados): 34853 = GPSInfo
        gps_info_id = next(k for k, v in TAGS.items() if v == "GPSInfo")
        lat_id = next(k for k, v in GPSTAGS.items() if v == "GPSLatitude")
        lat_ref_id = next(k for k, v in GPSTAGS.items() if v == "GPSLatitudeRef")
        lon_id = next(k for k, v in GPSTAGS.items() if v == "GPSLongitude")
        lon_ref_id = next(k for k, v in GPSTAGS.items() if v == "GPSLongitudeRef")

        fake_exif = {
            gps_info_id: {
                lat_id: (15.0, 30.0, 0.0),
                lat_ref_id: "S",
                lon_id: (70.0, 8.0, 0.0),
                lon_ref_id: "W",
            }
        }

        fake_image = MagicMock()
        fake_image._getexif = MagicMock(return_value=fake_exif)

        extractor = GeoExtractor()
        with patch("app.services.geolocation.Image.open", return_value=fake_image):
            location = extractor.extract_from_bytes(b"placeholder")

        assert location is not None
        assert location.latitude == pytest.approx(-15.5)
        assert location.longitude == pytest.approx(-70.1333, abs=1e-4)
