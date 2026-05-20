from __future__ import annotations

import uuid
from pathlib import Path

import cv2
from flask import Blueprint, current_app, render_template, request, url_for

from app.config import ALLOWED_IMAGE_EXTS, DEFAULT_CONFIDENCE
from app.services import ImageProcessor, PotholeDetector


# Un Blueprint agrupa rutas relacionadas bajo un mismo prefijo. Es la forma
# que da Flask para modularizar y no tener todas las rutas en un solo archivo
# gigante. Después en create_app() se registra con app.register_blueprint.
bp = Blueprint("image", __name__, url_prefix="/imagen")


@bp.get("/")
def form():
    # GET = solo mostrar el formulario vacío.
    return render_template("image.html")


@bp.post("/")
def process():
    # POST = el usuario subió una imagen. Acá la valido, la proceso y vuelvo
    # a renderizar la misma plantilla pero ahora con el resultado.
    file = request.files.get("imagen")
    if file is None or file.filename == "":
        return render_template("image.html", error="Selecciona una imagen."), 400

    # Lista BLANCA de extensiones. Más seguro que una lista negra: si alguien
    # sube un .exe disfrazado, no está en la lista permitida y se rechaza.
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        return render_template(
            "image.html",
            error=f"Formato no permitido. Usa: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}",
        ), 400

    confidence = float(request.form.get("confidence", DEFAULT_CONFIDENCE))

    # PotholeDetector() devuelve la instancia singleton (la que se cargó en
    # create_app). NO vuelve a cargar el modelo. Se la inyecto al procesador.
    processor = ImageProcessor(PotholeDetector(), confidence=confidence)
    # Toda la lógica pesada vive en el servicio. La ruta es "delgada":
    # solo orquesta HTTP -> servicio -> plantilla.
    result = processor.process(file.read())

    # uuid para evitar colisiones de nombres si dos usuarios suben a la vez.
    # Guardo en app/static/results/ porque desde ahí Flask sirve archivos
    # estáticos automáticamente (con url_for('static', ...)).
    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = Path(current_app.config["OUTPUT_DIR"]) / out_name
    cv2.imwrite(str(out_path), result.image)

    # Renderizo la MISMA plantilla pero ahora con datos. La plantilla se
    # encarga de mostrar 'result' (que es un DetectionResult, con sus
    # propiedades count, max_confidence, etc.).
    return render_template(
        "image.html",
        result=result,
        image_url=url_for("static", filename=f"results/{out_name}"),
        confidence=confidence,
    )
