from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request, url_for

from app.config import ALLOWED_IMAGE_EXTS, DEFAULT_CONFIDENCE
from app.models import GpsLocation, PotholeRecord
from app.services import ImageProcessor


bp = Blueprint("image", __name__, url_prefix="/imagen")


@bp.get("/")
def form():
    return render_template("image.html")


@bp.post("/api/exif-gps")
def api_exif_gps():
    """Devuelve las coords EXIF de una foto (para pre-llenar el picker)."""
    file = request.files.get("imagen")
    if file is None or file.filename == "":
        return jsonify(error="No se recibió imagen."), 400
    geo = current_app.extensions["geo_extractor"]
    loc = geo.extract_from_bytes(file.read())
    return jsonify(location=loc.to_dict() if loc else None)


class _ProcessError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _parse_manual_location(form) -> "GpsLocation | None":
    lat_raw = form.get("manual_lat", "").strip()
    lon_raw = form.get("manual_lon", "").strip()
    if not lat_raw or not lon_raw:
        return None
    try:
        lat = float(lat_raw)
        lon = float(lon_raw)
        return GpsLocation(latitude=lat, longitude=lon)
    except (ValueError, TypeError):
        return None


def _process_upload(file, confidence: float, augment: bool, manual_location=None) -> dict[str, Any]:
    """Pipeline compartido entre HTML y JSON. manual_location tiene prioridad sobre EXIF."""
    if file is None or file.filename == "":
        raise _ProcessError("Selecciona una imagen.", status=400)

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise _ProcessError(
            f"Formato no permitido. Usa: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}",
            status=400,
        )

    raw_bytes = file.read()

    validator = current_app.extensions["image_validator"]
    frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise _ProcessError("No se pudo decodificar la imagen. ¿Está corrupta?", status=400)

    validation = validator.validate(frame)
    if not validation.passed:
        raise _ProcessError(
            f"Imagen rechazada por {validation.checker}: {validation.reason}",
            status=400,
        )

    geo = current_app.extensions["geo_extractor"]
    location_exif = geo.extract_from_bytes(raw_bytes)

    location = manual_location if manual_location is not None else location_exif

    detector = current_app.extensions["detector"]
    processor = ImageProcessor(detector, confidence=confidence)
    result = processor.process(raw_bytes, augment=augment)

    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name
    cv2.imwrite(str(out_path), result.image)

    record = None
    if result.has_detections:
        record = PotholeRecord.from_detection(
            result=result, image_filename=out_name, location=location,
        )
        current_app.extensions["pothole_repo"].save(record)
        current_app.extensions["event_bus"].publish(record)

        h, w = result.image_shape
        current_app.extensions["training_corpus"].add(
            image_bytes=raw_bytes,
            detections=list(result.detections),
            image_width=w, image_height=h,
            location=location,
            model_version=str(current_app.config["MODEL_PATH"].name),
            source="upload",
        )

    return {
        "result": result,
        "record": record,
        "location": location,
        "location_exif": location_exif,
        "location_source": "manual" if manual_location is not None else ("exif" if location_exif else "none"),
        "out_name": out_name,
    }


@bp.post("/")
def process():
    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    augment = request.form.get("augment") == "on"
    manual_loc = _parse_manual_location(request.form)

    try:
        data = _process_upload(
            request.files.get("imagen"), confidence, augment, manual_location=manual_loc,
        )
    except _ProcessError as e:
        return render_template(
            "image.html", error=str(e), confidence=confidence, augment=augment,
        ), e.status

    return render_template(
        "image.html",
        result=data["result"],
        record=data["record"],
        location=data["location"],
        image_url=url_for("static", filename=f"results/{data['out_name']}"),
        confidence=confidence,
        augment=augment,
    )


@bp.post("/api/process")
def api_process():
    """Versión JSON del endpoint de procesado, para el frontend Vue."""
    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    augment_raw = request.form.get("augment", "").lower()
    augment = augment_raw in ("on", "true", "1", "yes")
    manual_loc = _parse_manual_location(request.form)

    try:
        data = _process_upload(
            request.files.get("imagen"), confidence, augment, manual_location=manual_loc,
        )
    except _ProcessError as e:
        return jsonify(error=str(e)), e.status

    result = data["result"]
    record = data["record"]
    location = data["location"]
    location_exif = data["location_exif"]

    return jsonify(
        image_url=url_for("static", filename=f"results/{data['out_name']}"),
        count=result.count,
        max_confidence=round(result.max_confidence, 3),
        average_confidence=round(result.average_confidence, 3),
        count_by_class=result.count_by_class,
        location=location.to_dict() if location else None,
        location_source=data["location_source"],
        location_exif=location_exif.to_dict() if location_exif else None,
        location_in_puno=(location.is_in_puno_region if location else None),
        record={
            "id": record.id,
            "severity": record.severity.value,
        } if record else None,
    )
