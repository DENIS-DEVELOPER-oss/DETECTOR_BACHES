from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "modelo" / "detector_baches.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "app" / "static" / "results"
DATABASE_PATH = BASE_DIR / "potholes.db"
CORPUS_DIR = BASE_DIR / "corpus"

DEFAULT_CONFIDENCE = 0.5

DEFAULT_MAP_CENTER = (-15.4986, -70.1334)
DEFAULT_MAP_ZOOM = 13

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# OpenCV usa BGR, no RGB
BOX_COLOR = (40, 40, 40)
BOX_THICKNESS = 2
LABEL_BG_COLOR = (255, 255, 255)
LABEL_TEXT_COLOR = (40, 40, 40)

CLASS_COLORS_BGR = {
    "Bache":  (36, 36, 212),
    "Grieta": (11, 118, 217),
}

CLASS_NAMES_ES = {
    "pothole": "Bache",
    "crack": "Grieta",
    "D00": "Grieta longitudinal",
    "D10": "Grieta transversal",
    "D20": "Grieta tipo cocodrilo",
    "D40": "Bache",
}

CLASS_SEVERITY_WEIGHT = {
    "Bache": 1.0,
    "Grieta": 0.5,
    "Grieta tipo cocodrilo": 0.7,
    "Grieta transversal": 0.4,
    "Grieta longitudinal": 0.3,
}
