from __future__ import annotations

import uuid
from pathlib import Path

from flask import Blueprint, current_app, render_template, request, url_for

from app.config import ALLOWED_VIDEO_EXTS, DEFAULT_CONFIDENCE
from app.models import GpsLocation, PotholeRecord, Severity
from app.services import VideoProcessor

bp = Blueprint("video", __name__, url_prefix="/video")


SPEED_PRESETS = {
    "calidad": {"stride": 1, "imgsz": 640, "label": "Calidad (cada frame)"},
    "rapido":  {"stride": 2, "imgsz": 640, "label": "Rápido (1 de cada 2)"},
    "turbo":   {"stride": 4, "imgsz": 480, "label": "Turbo (1 de cada 4 + 480px)"},
}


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
def form():
    return render_template("video.html", speed_presets=SPEED_PRESETS)


@bp.post("/")
def process():
    file = request.files.get("video")
    if file is None or file.filename == "":
        return render_template(
            "video.html", speed_presets=SPEED_PRESETS,
            error="Selecciona un video.",
        ), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        return render_template(
            "video.html", speed_presets=SPEED_PRESETS,
            error=f"Formato no permitido. Usa: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
        ), 400

    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    manual_loc = _parse_manual_location(request.form)

    preset_key = request.form.get("speed", "rapido")
    if preset_key not in SPEED_PRESETS:
        preset_key = "rapido"
    preset = SPEED_PRESETS[preset_key]

    upload_id = uuid.uuid4().hex
    in_path = Path(current_app.config["UPLOAD_DIR"]) / f"{upload_id}{ext}"
    file.save(in_path)

    out_name = f"{upload_id}.mp4"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name

    processor = VideoProcessor(current_app.extensions["detector"], confidence=confidence)
    stats = processor.process(
        in_path, out_path,
        frame_stride=preset["stride"],
        inference_size=preset["imgsz"],
    )

    # Con ubicación manual + detecciones, guardo un PotholeRecord agregado del clip
    record = None
    if manual_loc is not None and stats.total_detections > 0:
        severity = Severity.from_metrics(area_ratio=0.0, count=stats.total_detections)
        record = PotholeRecord(
            image_filename=out_name,
            detections_count=stats.total_detections,
            max_confidence=stats.max_confidence,
            area_ratio=0.0,
            image_width=0,
            image_height=0,
            location=manual_loc,
            severity=severity,
        )
        current_app.extensions["pothole_repo"].save(record)
        current_app.extensions["event_bus"].publish(record)
        current_app.logger.info(
            f"Video {out_name}: PotholeRecord #{record.id} guardado en {manual_loc}"
        )

    return render_template(
        "video.html", speed_presets=SPEED_PRESETS,
        stats=stats,
        video_url=url_for("static", filename=f"results/{out_name}"),
        confidence=confidence,
        selected_speed=preset_key,
        manual_location=manual_loc,
        record=record,
    )
