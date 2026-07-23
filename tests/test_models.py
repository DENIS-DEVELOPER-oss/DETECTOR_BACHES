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


# ---------- BoundingBox ----------


class TestBoundingBox:
    def test_construye_y_calcula_geometria(self):
        box = BoundingBox(x1=10, y1=20, x2=110, y2=70, confidence=0.9)
        assert box.width == 100
        assert box.height == 50
        assert box.area == 5000
        assert box.center == (60, 45)
        assert box.xyxy == (10, 20, 110, 70)

    def test_es_inmutable(self):
        box = BoundingBox(0, 0, 10, 10, 0.5)
        with pytest.raises(Exception):
            box.x1 = 99  # type: ignore[misc]

    def test_rechaza_caja_degenerada(self):
        with pytest.raises(ValueError):
            BoundingBox(10, 10, 10, 20, 0.5)  # ancho cero
        with pytest.raises(ValueError):
            BoundingBox(10, 10, 20, 5, 0.5)  # y2 < y1

    def test_rechaza_confianza_fuera_de_rango(self):
        with pytest.raises(ValueError):
            BoundingBox(0, 0, 10, 10, 1.5)
        with pytest.raises(ValueError):
            BoundingBox(0, 0, 10, 10, -0.1)

    def test_from_xyxy_y_to_dict(self):
        box = BoundingBox.from_xyxy((1, 2, 5, 6), confidence=0.7)
        d = box.to_dict()
        assert d["width"] == 4 and d["height"] == 4
        assert d["confidence"] == 0.7


# ---------- Detection ----------


class TestDetection:
    def _make(self, conf: float = 0.8) -> Detection:
        return Detection(
            class_id=0,
            class_name="pothole",
            box=BoundingBox(0, 0, 100, 100, conf),
        )

    def test_confidence_delega_en_la_caja(self):
        det = self._make(conf=0.42)
        assert det.confidence == 0.42

    def test_label_formatea_clase_y_confianza(self):
        det = self._make(conf=0.9123)
        assert det.label == "pothole 0.91"

    def test_to_dict_contiene_la_caja(self):
        det = self._make()
        d = det.to_dict()
        assert d["class_name"] == "pothole"
        assert d["box"]["width"] == 100


# ---------- DetectionResult ----------


def _img(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _det(name: str, conf: float) -> Detection:
    return Detection(
        class_id=0,
        class_name=name,
        box=BoundingBox(0, 0, 10, 10, conf),
    )


class TestDetectionResult:
    def test_resultado_vacio(self):
        r = DetectionResult(image=_img())
        assert r.count == 0
        assert not r.has_detections
        assert r.max_confidence == 0.0
        assert r.average_confidence == 0.0
        assert r.classes == set()

    def test_propiedades_agregadas(self):
        r = DetectionResult(
            image=_img(),
            detections=[_det("pothole", 0.9), _det("pothole", 0.5)],
        )
        assert r.count == 2
        assert r.has_detections
        assert r.max_confidence == 0.9
        assert r.average_confidence == 0.7
        assert r.classes == {"pothole"}

    def test_image_shape(self):
        r = DetectionResult(image=_img(h=300, w=400))
        assert r.image_shape == (300, 400)

    def test_filter_by_confidence_devuelve_nuevo_resultado(self):
        original = DetectionResult(
            image=_img(),
            detections=[_det("pothole", 0.9), _det("pothole", 0.3)],
        )
        filtrado = original.filter_by_confidence(0.5)

        assert filtrado is not original
        assert filtrado.count == 1
        assert original.count == 2  # no muta el original

    def test_iterable_y_len(self):
        r = DetectionResult(
            image=_img(),
            detections=[_det("pothole", 0.9), _det("pothole", 0.5)],
        )
        assert len(r) == 2
        assert [d.confidence for d in r] == [0.9, 0.5]

    def test_to_dict(self):
        r = DetectionResult(
            image=_img(h=100, w=200),
            detections=[_det("pothole", 0.8)],
            source="ejemplo.jpg",
        )
        d = r.to_dict()
        assert d["source"] == "ejemplo.jpg"
        assert d["image_width"] == 200 and d["image_height"] == 100
        assert d["count"] == 1
        assert d["detections"][0]["class_name"] == "pothole"


# ---------- GpsLocation (Value Object) ----------


class TestGpsLocation:
    def test_construye_y_es_inmutable(self):
        loc = GpsLocation(latitude=-15.50, longitude=-70.13)
        with pytest.raises(Exception):
            loc.latitude = 0.0  # type: ignore[misc]

    def test_dos_iguales_son_equivalentes(self):
        # Como es Value Object, la igualdad se define por valor (no por id).
        a = GpsLocation(latitude=-15.5, longitude=-70.1)
        b = GpsLocation(latitude=-15.5, longitude=-70.1)
        assert a == b
        assert hash(a) == hash(b)

    def test_rechaza_latitud_fuera_de_rango(self):
        with pytest.raises(ValueError):
            GpsLocation(latitude=95.0, longitude=0.0)
        with pytest.raises(ValueError):
            GpsLocation(latitude=-95.0, longitude=0.0)

    def test_rechaza_longitud_fuera_de_rango(self):
        with pytest.raises(ValueError):
            GpsLocation(latitude=0.0, longitude=181.0)
        with pytest.raises(ValueError):
            GpsLocation(latitude=0.0, longitude=-181.0)

    def test_is_in_puno_region(self):
        # Juliaca y Puno caen en el bbox.
        assert GpsLocation(-15.50, -70.13).is_in_puno_region
        assert GpsLocation(-15.84, -70.02).is_in_puno_region
        # Lima NO debería caer.
        assert not GpsLocation(-12.04, -77.03).is_in_puno_region

    def test_from_dms_convierte_correctamente(self):
        # 15° 30' 0" Sur, 70° 8' 0" Oeste ≈ -15.5, -70.1333
        loc = GpsLocation.from_dms(
            lat_dms=(15, 30, 0), lat_ref="S",
            lon_dms=(70, 8, 0), lon_ref="W",
        )
        assert loc.latitude == pytest.approx(-15.5)
        assert loc.longitude == pytest.approx(-70.1333, abs=1e-4)

    def test_str_format(self):
        loc = GpsLocation(latitude=-15.123456, longitude=-70.654321)
        assert str(loc) == "-15.123456, -70.654321"


# ---------- Severity (Enum con regla de negocio) ----------


class TestSeverity:
    def test_grave_por_alta_cobertura(self):
        assert Severity.from_metrics(area_ratio=0.10, count=1) == Severity.GRAVE

    def test_grave_por_muchos_baches(self):
        assert Severity.from_metrics(area_ratio=0.01, count=6) == Severity.GRAVE

    def test_moderado(self):
        assert Severity.from_metrics(area_ratio=0.04, count=1) == Severity.MODERADO
        assert Severity.from_metrics(area_ratio=0.01, count=3) == Severity.MODERADO

    def test_leve_por_defecto(self):
        assert Severity.from_metrics(area_ratio=0.01, count=1) == Severity.LEVE
        assert Severity.from_metrics(area_ratio=0.0, count=0) == Severity.LEVE


# ---------- PotholeRecord (Entity) ----------


class TestPotholeRecord:
    def _result_con_dos_baches(self) -> DetectionResult:
        # Imagen 200x200 con dos cajas pequeñas (~5% del área en total).
        return DetectionResult(
            image=_img(h=200, w=200),
            detections=[
                Detection(
                    class_id=0, class_name="pothole",
                    box=BoundingBox(10, 10, 60, 60, 0.9),   # 50x50 = 2500 px
                ),
                Detection(
                    class_id=0, class_name="pothole",
                    box=BoundingBox(80, 80, 130, 130, 0.7),  # 50x50 = 2500 px
                ),
            ],
        )

    def test_from_detection_calcula_area_y_severidad(self):
        result = self._result_con_dos_baches()
        record = PotholeRecord.from_detection(
            result=result, image_filename="x.jpg",
        )
        # 5000 / 40000 = 0.125 → área alta → GRAVE (umbral 0.08)
        assert record.area_ratio == pytest.approx(0.125)
        assert record.severity == Severity.GRAVE
        assert record.detections_count == 2
        assert record.max_confidence == pytest.approx(0.9)
        assert record.image_width == 200 and record.image_height == 200

    def test_from_detection_acepta_location_opcional(self):
        result = self._result_con_dos_baches()
        loc = GpsLocation(latitude=-15.5, longitude=-70.1)
        record = PotholeRecord.from_detection(
            result=result, image_filename="x.jpg", location=loc,
        )
        assert record.location == loc
        assert record.has_location

    def test_has_location_false_sin_gps(self):
        record = PotholeRecord(
            image_filename="x.jpg", detections_count=1, max_confidence=0.8,
            area_ratio=0.01, image_width=100, image_height=100,
        )
        assert not record.has_location

    def test_to_dict_serializa_location_y_severidad(self):
        result = self._result_con_dos_baches()
        loc = GpsLocation(latitude=-15.5, longitude=-70.1)
        record = PotholeRecord.from_detection(
            result=result, image_filename="x.jpg", location=loc,
        )
        d = record.to_dict()
        assert d["location"] == {"latitude": -15.5, "longitude": -70.1}
        assert d["severity"] == "grave"
        assert "captured_at" in d
