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
from app.services import CameraProcessor, ImageProcessor, PotholeDetector

bp = Blueprint("camera", __name__, url_prefix="/camara")


@bp.get("/")
def photo_form():
    return render_template("camera.html")


@bp.post("/foto")
def process_photo():
    """Recibe una foto capturada en el navegador (blob) y devuelve la URL del resultado."""
    # Esta ruta la llama el JS de camera.html con fetch(). El navegador toma
    # la foto del canvas, la convierte a blob y la sube como FormData.
    # Devolvemos JSON en vez de HTML porque es una llamada AJAX.
    file = request.files.get("foto")
    if file is None:
        return jsonify(error="No se recibió la foto."), 400

    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))
    # Uso ImageProcessor (no CameraProcessor) porque la foto llega como bytes
    # JPEG desde el navegador, igual que una imagen subida normal.
    processor = ImageProcessor(PotholeDetector(), confidence=confidence)
    result = processor.process(file.read())

    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name
    cv2.imwrite(str(out_path), result.image)

    return jsonify(
        image_url=url_for("static", filename=f"results/{out_name}"),
        count=result.count,
        max_confidence=round(result.max_confidence, 3),
        average_confidence=round(result.average_confidence, 3),
    )


@bp.get("/vivo")
def live_form():
    return render_template("live.html")


@bp.get("/vivo/stream")
def live_stream():
    """
    Stream MJPEG desde la webcam del servidor (en desarrollo, el server y el
    cliente suelen ser la misma máquina, por lo que esto equivale a "tu webcam").
    """
    confidence = float(request.args.get("confidence", DEFAULT_CONFIDENCE))
    # device = índice de la cámara del sistema (0, 1, 2...). Si tienes cámaras
    # virtuales (OBS, Iriun, DroidCam, etc.) puede que la real no sea la 0.
    device = int(request.args.get("device", 0))
    processor = CameraProcessor(PotholeDetector(), confidence=confidence)
    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        return Response(f"No se pudo abrir la cámara con índice {device}.", status=503)

    def frames():
        # Función interna que va generando frames JPEG envueltos en el
        # protocolo multipart/x-mixed-replace. El navegador interpreta esto
        # como un "stream de imágenes" y va reemplazando el <img> en vivo.
        try:
            for jpeg in processor.stream_jpeg(capture):
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
        finally:
            # Liberar la webcam SIEMPRE, incluso si el cliente cierra la
            # conexión a mitad del stream. Si no, queda ocupada y nadie más
            # puede usarla hasta reiniciar el server.
            capture.release()

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
