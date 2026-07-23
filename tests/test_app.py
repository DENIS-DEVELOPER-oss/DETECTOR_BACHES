from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.services import PotholeDetector


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Cliente Flask para pruebas. Aísla TODO el estado externo:
      - YOLO se mockea (no carga el .pt real).
      - DATABASE_PATH se reapunta a un sqlite temporal en tmp_path para no
        ensuciar la BD del usuario (potholes.db) durante los tests.
      - UPLOAD_DIR y OUTPUT_DIR también van a tmp_path para no escribir en
        las carpetas reales del proyecto.
    """
    # monkeypatch sobre el módulo `config` para que create_app lea las rutas
    # temporales. Lo hago ANTES de importar create_app para que tome los
    # nuevos valores.
    import app.config as cfg

    monkeypatch.setattr(cfg, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(cfg, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(cfg, "OUTPUT_DIR", tmp_path / "results")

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

    def test_mapa_responde_aunque_no_haya_registros(self, client):
        # La ruta /mapa debe funcionar con la BD vacía: muestra el mapa con
        # el centro por defecto (Juliaca) y el empty-state debajo.
        r = client.get("/mapa/")
        assert r.status_code == 200
        assert b"Mapa de baches" in r.data

    def test_imagen_sin_archivo_devuelve_error(self, client):
        r = client.post("/imagen/", data={})
        assert r.status_code == 400

    def test_video_extension_invalida(self, client):
        from io import BytesIO
        data = {"video": (BytesIO(b"fake"), "clip.gif")}
        r = client.post("/video/", data=data, content_type="multipart/form-data")
        assert r.status_code == 400
