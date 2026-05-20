import numpy as np
import pytest

from app.models import BoundingBox, Detection, DetectionResult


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
