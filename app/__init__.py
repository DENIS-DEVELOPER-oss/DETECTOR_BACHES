from __future__ import annotations

from pathlib import Path

from flask import Flask

from app import config
from app.services import (
    CachedDetector,
    GeoExtractor,
    InMemoryFeedSubscriber,
    LoggingSubscriber,
    MetricsDetector,
    PotholeDetector,
    PotholeEventBus,
    PotholeRepository,
    SeverityAlertSubscriber,
    TrainingCorpus,
    build_default_chain,
)


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")

    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
    app.config["UPLOAD_DIR"] = config.UPLOAD_DIR
    app.config["OUTPUT_DIR"] = config.OUTPUT_DIR
    app.config["MODEL_PATH"] = config.MODEL_PATH
    app.config["DATABASE_PATH"] = config.DATABASE_PATH

    Path(config.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    detector = PotholeDetector(model_path=config.MODEL_PATH)

    # Cache por fuera para que un hit no cuente como inferencia real
    metered_detector = MetricsDetector(detector)
    smart_detector = CachedDetector(metered_detector, max_size=64)
    app.extensions["detector"] = smart_detector
    app.extensions["detector_metrics"] = metered_detector
    app.extensions["detector_cache"] = smart_detector
    app.logger.info(f"Detector cargado: {config.MODEL_PATH.name} (device={detector.device})")

    repository = PotholeRepository(db_path=config.DATABASE_PATH)
    app.extensions["pothole_repo"] = repository
    app.logger.info(f"Repositorio SQLite listo: {config.DATABASE_PATH.name} "
                    f"({repository.count()} registros)")

    corpus = TrainingCorpus(root=config.CORPUS_DIR)
    app.extensions["training_corpus"] = corpus
    app.logger.info(f"Corpus de reentrenamiento: {corpus.count()} muestras")

    app.extensions["geo_extractor"] = GeoExtractor(logger=app.logger)
    app.extensions["image_validator"] = build_default_chain()

    bus = PotholeEventBus()
    bus.subscribe(LoggingSubscriber(logger=app.logger))
    bus.subscribe(SeverityAlertSubscriber(logger=app.logger))
    feed = InMemoryFeedSubscriber(capacity=20)
    bus.subscribe(feed)
    app.extensions["event_bus"] = bus
    app.extensions["feed"] = feed
    app.logger.info(f"EventBus con {bus.subscriber_count} suscriptores")

    @app.context_processor
    def inject_globals():
        device = detector.device
        device_label = "GPU" if isinstance(device, int) else str(device).upper()
        return {
            "device_label": device_label,
            "model_name": config.MODEL_PATH.name,
            "total_potholes": repository.count(),
        }

    from app.routes.main import bp as main_bp
    from app.routes.image_routes import bp as image_bp
    from app.routes.video_routes import bp as video_bp
    from app.routes.camera_routes import bp as camera_bp
    from app.routes.map_routes import bp as map_bp
    from app.routes.dashboard_routes import bp as dashboard_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(image_bp)
    app.register_blueprint(video_bp)
    app.register_blueprint(camera_bp)
    app.register_blueprint(map_bp)
    app.register_blueprint(dashboard_bp)

    return app
