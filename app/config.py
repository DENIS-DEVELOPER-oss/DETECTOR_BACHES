from __future__ import annotations

from pathlib import Path


# BASE_DIR se calcula desde este mismo archivo. Así no importa desde dónde se
# ejecute el proyecto, las rutas siempre apuntan al lugar correcto.
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "modelo" / "detector_baches.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "app" / "static" / "results"

DEFAULT_CONFIDENCE = 0.5

# Listas blancas de extensiones. Lo que no esté acá se rechaza.
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# Colores en formato BGR (no RGB) porque OpenCV trabaja en BGR.
# Si pongo (0, 0, 255) en BGR sale ROJO en pantalla, no azul.
BOX_COLOR = (40, 40, 40)
BOX_THICKNESS = 2
LABEL_BG_COLOR = (255, 255, 255)
LABEL_TEXT_COLOR = (40, 40, 40)

# Traducción de nombres de clase. El modelo está entrenado con etiquetas en
# inglés ("pothole") pero la UI es en español. Hago la traducción en el
# detector, así todo el resto de la app ve los nombres traducidos.
CLASS_NAMES_ES = {
    "pothole": "Bache",
}
