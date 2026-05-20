from __future__ import annotations

from pathlib import Path

from flask import Flask

from app import config
from app.services import PotholeDetector


# Esto es un "Application Factory": en vez de crear la app de Flask a nivel
# global, la creo dentro de una función. Es el patrón que recomienda Flask.
# Ventajas: puedo crear varias apps con configs distintas (útil en tests) y
# evito problemas de importación circular con los blueprints.
def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")

    # Config a nivel Flask. MAX_CONTENT_LENGTH limita el tamaño de los archivos
    # que se pueden subir. Si pasa de 50 MB Flask responde 413 automáticamente.
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
    app.config["UPLOAD_DIR"] = config.UPLOAD_DIR
    app.config["OUTPUT_DIR"] = config.OUTPUT_DIR
    app.config["MODEL_PATH"] = config.MODEL_PATH

    # Me aseguro de que las carpetas existan ANTES de recibir el primer
    # request. Si no, la primera subida fallaría con FileNotFoundError.
    Path(config.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Cargo el modelo UNA SOLA VEZ al arrancar. Como PotholeDetector es
    # Singleton, todas las llamadas posteriores a PotholeDetector() desde las
    # rutas reciben este mismo objeto ya cargado en GPU.
    detector = PotholeDetector(model_path=config.MODEL_PATH)
    app.logger.info(f"Detector cargado: {config.MODEL_PATH.name} (device={detector.device})")

    # Context processor: agrega variables disponibles en TODAS las plantillas
    # sin tener que pasarlas en cada render_template. Lo uso para mostrar el
    # device (GPU/CPU) y el nombre del modelo en el header.
    @app.context_processor
    def inject_detector_info():
        device = detector.device
        # Si es int significa índice de GPU. Lo traduzco a algo legible.
        device_label = "GPU" if isinstance(device, int) else str(device).upper()
        return {
            "device_label": device_label,
            "model_name": config.MODEL_PATH.name,
        }

    # Importo los blueprints DENTRO de la función a propósito. Si los importara
    # arriba podría dar problemas de importación circular: algunos blueprints
    # usan cosas de app.services que se inicializan recién acá.
    from app.routes.main import bp as main_bp
    from app.routes.image_routes import bp as image_bp
    from app.routes.video_routes import bp as video_bp
    from app.routes.camera_routes import bp as camera_bp

    # Cada blueprint es un grupo de rutas (imagen, video, cámara). Registrarlos
    # los "engancha" a la app principal con su prefijo de URL correspondiente.
    app.register_blueprint(main_bp)
    app.register_blueprint(image_bp)
    app.register_blueprint(video_bp)
    app.register_blueprint(camera_bp)

    return app
