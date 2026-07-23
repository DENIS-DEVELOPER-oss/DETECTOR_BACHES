from __future__ import annotations

import uuid
from pathlib import Path

import cv2
from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    url_for,
)

from app.config import DEFAULT_CONFIDENCE
from app.models import GpsLocation, PotholeRecord
from app.services import CameraProcessor, ImageProcessor

bp = Blueprint("camera", __name__, url_prefix="/camara")


def _parse_manual_location(form) -> "GpsLocation | None":
    lat_raw = form.get("manual_lat", "").strip()
    lon_raw = form.get("manual_lon", "").strip()
    if not lat_raw or not lon_raw:
        return None
    try:
        return GpsLocation(latitude=float(lat_raw), longitude=float(lon_raw))
    except (ValueError, TypeError):
        return None


@bp.get("/")
def photo_form():
    return render_template("camera.html")


@bp.post("/foto")
def process_photo():
    """Recibe foto del navegador + opcionalmente coords de la Geolocation API."""
    file = request.files.get("foto")
    if file is None:
        return jsonify(error="No se recibió la foto."), 400

    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    manual_loc = _parse_manual_location(request.form)

    raw_bytes = file.read()

    processor = ImageProcessor(current_app.extensions["detector"], confidence=confidence)
    result = processor.process(raw_bytes)

    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name
    cv2.imwrite(str(out_path), result.image)

    record = None
    if result.has_detections:
        h, w = result.image_shape

        current_app.extensions["training_corpus"].add(
            image_bytes=raw_bytes,
            detections=list(result.detections),
            image_width=w,
            image_height=h,
            location=manual_loc,
            model_version=str(current_app.config["MODEL_PATH"].name),
            source="camera",
        )

        # Sin ubicación no vale la pena registrarlo en el mapa (pero el corpus sí)
        if manual_loc is not None:
            record = PotholeRecord.from_detection(
                result=result,
                image_filename=out_name,
                location=manual_loc,
            )
            current_app.extensions["pothole_repo"].save(record)
            current_app.extensions["event_bus"].publish(record)

    return jsonify(
        image_url=url_for("static", filename=f"results/{out_name}"),
        count=result.count,
        max_confidence=round(result.max_confidence, 3),
        average_confidence=round(result.average_confidence, 3),
        count_by_class=result.count_by_class,
        location=manual_loc.to_dict() if manual_loc else None,
        location_in_puno=manual_loc.is_in_puno_region if manual_loc else None,
        record={
            "id": record.id,
            "severity": record.severity.value,
        } if record else None,
    )


@bp.get("/vivo")
def live_form():
    return render_template("live.html")


@bp.get("/vivo/stream")
def live_stream():
    """Stream MJPEG desde la webcam del servidor."""
    confidence = float(request.args.get("confidence", DEFAULT_CONFIDENCE))
    device = int(request.args.get("device", 0))
    processor = CameraProcessor(current_app.extensions["detector"], confidence=confidence)
    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        return Response(f"No se pudo abrir la cámara con índice {device}.", status=503)

    def frames():
        try:
            for jpeg in processor.stream_jpeg(capture):
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
        finally:
            capture.release()

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@bp.post("/vivo/snapshot")
def live_snapshot():
    """Captura UN frame de la webcam con coords GPS del cliente."""
    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    device = int(request.form.get("device", 0))
    manual_loc = _parse_manual_location(request.form)

    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        return jsonify(error=f"No se pudo abrir la cámara {device}"), 503

    try:
        # Descarto los primeros frames para que se estabilice el auto-exposure
        for _ in range(3):
            capture.read()
        ok, frame = capture.read()
        if not ok:
            return jsonify(error="No se pudo leer el frame."), 500
    finally:
        capture.release()

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return jsonify(error="Fallo al codificar el frame."), 500
    raw_bytes = buf.tobytes()

    processor = ImageProcessor(current_app.extensions["detector"], confidence=confidence)
    result = processor.process(raw_bytes)

    out_name = f"snapshot_{uuid.uuid4().hex}.jpg"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name
    cv2.imwrite(str(out_path), result.image)

    record = None
    if result.has_detections:
        h, w = result.image_shape
        current_app.extensions["training_corpus"].add(
            image_bytes=raw_bytes,
            detections=list(result.detections),
            image_width=w, image_height=h,
            location=manual_loc,
            model_version=str(current_app.config["MODEL_PATH"].name),
            source="live_snapshot",
        )
        if manual_loc is not None:
            record = PotholeRecord.from_detection(
                result=result, image_filename=out_name, location=manual_loc,
            )
            current_app.extensions["pothole_repo"].save(record)
            current_app.extensions["event_bus"].publish(record)

    return jsonify(
        image_url=url_for("static", filename=f"results/{out_name}"),
        count=result.count,
        max_confidence=round(result.max_confidence, 3),
        count_by_class=result.count_by_class,
        location=manual_loc.to_dict() if manual_loc else None,
        record={"id": record.id, "severity": record.severity.value} if record else None,
    )
