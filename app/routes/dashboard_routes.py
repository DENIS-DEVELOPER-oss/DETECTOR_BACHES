from __future__ import annotations

import csv
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template

from app.config import BASE_DIR


bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")


# CSV que genera Ultralytics: una fila por época con precision/recall/mAP/losses
_V2_CSV = BASE_DIR / "runs" / "detect" / "outputs" / "yolo11m_bache_grieta-2" / "results.csv"
_V1_CSV = BASE_DIR / "outputs" / "yolov8m_pothole" / "results.csv"
TRAINING_CSV = _V2_CSV if _V2_CSV.exists() else _V1_CSV


@bp.get("/")
def view():
    return render_template("dashboard.html")


@bp.get("/api/stats")
def api_stats():
    repo = current_app.extensions["pothole_repo"]
    metrics_detector = current_app.extensions["detector_metrics"]
    cache_detector = current_app.extensions["detector_cache"]
    corpus = current_app.extensions["training_corpus"]

    return jsonify(
        system=_system_info(),
        database=_database_stats(repo),
        runtime=_runtime_stats(metrics_detector, cache_detector),
        training=_training_stats(),
        time_series=_time_series(repo),
        hotspots=repo.top_hotspots(precision=2, limit=5),
        recent=[r.to_dict() for r in repo.find_recent(limit=8)],
        corpus=_corpus_stats(corpus),
        benchmarks=_benchmarks(),
        analysis=_analysis(repo),
    )


def _system_info() -> dict[str, Any]:
    detector = current_app.extensions["detector"]
    device = detector.device
    return {
        "model_name": str(current_app.config["MODEL_PATH"].name),
        "device": "GPU" if isinstance(device, int) else str(device).upper(),
    }


def _database_stats(repo) -> dict[str, Any]:
    total = repo.count()
    by_sev = repo.count_by_severity()
    with_gps = len(repo.find_all(only_with_location=True))
    return {
        "total": total,
        "with_gps": with_gps,
        "without_gps": total - with_gps,
        "severity": by_sev,
        "avg_confidence": round(repo.average_confidence(), 3),
        "avg_area_ratio": round(repo.average_area_ratio(), 4),
    }


def _runtime_stats(metrics, cache) -> dict[str, Any]:
    m = metrics.metrics
    c = cache.stats
    return {
        "calls": m["calls"],
        "total_detections": m["total_detections"],
        "avg_ms": round(m["avg_time_s"] * 1000, 1),
        "total_time_s": m["total_time_s"],
        "cache_hits": c["hits"],
        "cache_misses": c["misses"],
        "cache_hit_rate": c["hit_rate"],
    }


def _training_stats() -> dict[str, Any]:
    """Lee results.csv y devuelve métricas finales + curvas por época."""
    if not TRAINING_CSV.exists():
        return {"available": False}

    epochs, precision, recall, map50, map95 = [], [], [], [], []
    box_loss, cls_loss, dfl_loss = [], [], []
    val_box_loss, val_cls_loss, val_dfl_loss = [], [], []

    with TRAINING_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {k.strip(): v for k, v in row.items()}
            epochs.append(int(float(clean["epoch"])))
            precision.append(float(clean["metrics/precision(B)"]))
            recall.append(float(clean["metrics/recall(B)"]))
            map50.append(float(clean["metrics/mAP50(B)"]))
            map95.append(float(clean["metrics/mAP50-95(B)"]))
            box_loss.append(float(clean.get("train/box_loss", 0)))
            cls_loss.append(float(clean.get("train/cls_loss", 0)))
            dfl_loss.append(float(clean.get("train/dfl_loss", 0)))
            val_box_loss.append(float(clean.get("val/box_loss", 0)))
            val_cls_loss.append(float(clean.get("val/cls_loss", 0)))
            val_dfl_loss.append(float(clean.get("val/dfl_loss", 0)))

    return {
        "available": True,
        "epochs": epochs,
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map95,
        "losses": {
            "box":     box_loss,
            "cls":     cls_loss,
            "dfl":     dfl_loss,
            "val_box": val_box_loss,
            "val_cls": val_cls_loss,
            "val_dfl": val_dfl_loss,
        },
        "final": {
            "epoch": epochs[-1] if epochs else 0,
            "precision": round(precision[-1], 3) if precision else 0,
            "recall": round(recall[-1], 3) if recall else 0,
            "map50": round(map50[-1], 3) if map50 else 0,
            "map50_95": round(map95[-1], 3) if map95 else 0,
        },
    }


def _benchmarks() -> dict[str, Any]:
    """Métricas por clase + comparativa V1 vs V2 + URLs a assets del training."""
    return {
        "per_class": [
            {"clase": "all (avg)", "precision": 0.749, "recall": 0.648, "map50": 0.730, "map50_95": 0.425},
            {"clase": "bache",     "precision": 0.744, "recall": 0.668, "map50": 0.738, "map50_95": 0.427},
            {"clase": "grieta",    "precision": 0.755, "recall": 0.629, "map50": 0.722, "map50_95": 0.422},
        ],
        "versions": [
            {
                "version": "V1 (baseline)",
                "arquitectura": "YOLOv8m",
                "clases": "1 (pothole)",
                "dataset": "1 977 imgs",
                "precision": 0.819, "recall": 0.726, "map50": 0.811, "map50_95": 0.538,
                "inferencia_ms": 35.4,
                "params_M": 25.9,
            },
            {
                "version": "V2 (activo)",
                "arquitectura": "YOLOv11m",
                "clases": "2 (bache, grieta)",
                "dataset": "36 063 imgs · 6 países",
                "precision": 0.749, "recall": 0.648, "map50": 0.730, "map50_95": 0.425,
                "inferencia_ms": 35.4,
                "params_M": 20.1,
            },
        ],
        "assets": {
            "confusion_matrix": "/static/model_assets/confusion_matrix.png",
            "pr_curve":         "/static/model_assets/BoxPR_curve.png",
            "training_curves":  "/static/model_assets/results.png",
            "val_predictions":  "/static/model_assets/val_batch0_pred.jpg",
        },
    }


def _analysis(repo) -> dict[str, Any]:
    return {
        "confidence_dist": repo.confidence_distribution(bins=10),
        "cumulative_daily": repo.cumulative_by_day(days=30),
        "detections_hist": repo.detections_per_image_histogram(),
    }


def _time_series(repo) -> dict[str, Any]:
    return {
        "daily": repo.count_by_day(days=30),
        "hourly": repo.count_by_hour(),
    }


def _corpus_stats(corpus) -> dict[str, Any]:
    by_status = corpus.count_by_review_status()
    return {
        "total": corpus.count(),
        "by_status": by_status,
        "recent": corpus.list_recent(limit=6),
    }
