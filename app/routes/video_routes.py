from __future__ import annotations

import uuid
from pathlib import Path

from flask import Blueprint, current_app, render_template, request, url_for

from app.config import ALLOWED_VIDEO_EXTS, DEFAULT_CONFIDENCE
from app.services import PotholeDetector, VideoProcessor

bp = Blueprint("video", __name__, url_prefix="/video")


@bp.get("/")
def form():
    return render_template("video.html")


@bp.post("/")
def process():
    file = request.files.get("video")
    if file is None or file.filename == "":
        return render_template("video.html", error="Selecciona un video."), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        return render_template(
            "video.html",
            error=f"Formato no permitido. Usa: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
        ), 400

    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))

    # Para video sí necesito guardar el archivo en disco primero, porque
    # cv2.VideoCapture necesita una ruta (no acepta bytes en memoria).
    # Genero un id único y lo uso tanto para la entrada como para la salida.
    upload_id = uuid.uuid4().hex
    in_path = Path(current_app.config["UPLOAD_DIR"]) / f"{upload_id}{ext}"
    file.save(in_path)

    out_name = f"{upload_id}.mp4"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name

    # Mismo patrón que en imagen: el detector singleton + el procesador.
    # process() devuelve VideoStats (no DetectionResult) porque acá el
    # resultado es distinto: estadísticas agregadas de todo el video.
    processor = VideoProcessor(PotholeDetector(), confidence=confidence)
    stats = processor.process(in_path, out_path)

    return render_template(
        "video.html",
        stats=stats,
        video_url=url_for("static", filename=f"results/{out_name}"),
        confidence=confidence,
    )
