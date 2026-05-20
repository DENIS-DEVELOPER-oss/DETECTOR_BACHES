from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.services import PotholeDetector


@pytest.fixture
def client():
    PotholeDetector.reset()
    with patch("app.services.detector.YOLO") as yolo_cls:
        model = MagicMock()
        model.names = {0: "pothole"}
        yolo_cls.return_value = model
        from app import create_app
        app = create_app()
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c
    PotholeDetector.reset()


class TestRoutes:
    def test_index_responde(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert b"Detector de baches" in r.data

    def test_paginas_de_formulario(self, client):
        for path in ["/imagen/", "/video/", "/camara/", "/camara/vivo"]:
            r = client.get(path)
            assert r.status_code == 200, f"{path} respondió {r.status_code}"

    def test_imagen_sin_archivo_devuelve_error(self, client):
        r = client.post("/imagen/", data={})
        assert r.status_code == 400

    def test_video_extension_invalida(self, client):
        from io import BytesIO
        data = {"video": (BytesIO(b"fake"), "clip.gif")}
        r = client.post("/video/", data=data, content_type="multipart/form-data")
        assert r.status_code == 400
