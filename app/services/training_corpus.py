from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.models import Detection
from app.models.gps_location import OptionalLocation


class TrainingCorpus:
    """Almacena imágenes + labels YOLO + metadata para reentrenamiento futuro.

    Estructura en disco:
        corpus/
        ├── images/    (JPEG originales sin cajas dibujadas)
        ├── labels/    (TXT en formato YOLO: class x_c y_c w h, normalizados)
        └── metadata/  (JSON sidecar con GPS, confianzas, revisión)
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._images_dir = self._root / "images"
        self._labels_dir = self._root / "labels"
        self._metadata_dir = self._root / "metadata"
        for d in (self._images_dir, self._labels_dir, self._metadata_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def add(
        self,
        image_bytes: bytes,
        detections: list[Detection],
        image_width: int,
        image_height: int,
        location: OptionalLocation = None,
        model_version: str = "unknown",
        source: str = "upload",
    ) -> str:
        """Guarda una muestra (imagen + label + metadata). Devuelve el sample_id."""
        now = datetime.now()
        short_id = uuid.uuid4().hex[:8]
        sample_id = f"{now:%Y%m%d_%H%M%S}_{short_id}"

        (self._images_dir / f"{sample_id}.jpg").write_bytes(image_bytes)

        label_text = self._detections_to_yolo(detections, image_width, image_height)
        (self._labels_dir / f"{sample_id}.txt").write_text(
            label_text, encoding="utf-8",
        )

        metadata = {
            "sample_id": sample_id,
            "captured_at": now.isoformat(timespec="seconds"),
            "source": source,
            "model_version": model_version,
            "image_width": image_width,
            "image_height": image_height,
            "detections": [
                {
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "confidence": round(det.box.confidence, 4),
                    "bbox_pixels": [
                        round(det.box.x1, 2), round(det.box.y1, 2),
                        round(det.box.x2, 2), round(det.box.y2, 2),
                    ],
                }
                for det in detections
            ],
            "location": location.to_dict() if location else None,
            "review_status": "auto",
            "reviewed_at": None,
        }
        (self._metadata_dir / f"{sample_id}.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8",
        )

        return sample_id

    def count(self) -> int:
        return sum(1 for _ in self._images_dir.glob("*.jpg"))

    def count_by_review_status(self) -> dict[str, int]:
        counts = {"auto": 0, "reviewed": 0, "rejected": 0}
        for meta_file in self._metadata_dir.glob("*.json"):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                status = meta.get("review_status", "auto")
                counts[status] = counts.get(status, 0) + 1
            except (json.JSONDecodeError, OSError):
                continue
        return counts

    def list_recent(self, limit: int = 8) -> list[dict]:
        files = sorted(
            self._metadata_dir.glob("*.json"),
            key=lambda p: p.stem,
            reverse=True,
        )[:limit]

        result = []
        for f in files:
            try:
                result.append(json.loads(f.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return result

    def mark_review(self, sample_id: str, approved: bool) -> bool:
        meta_file = self._metadata_dir / f"{sample_id}.json"
        if not meta_file.exists():
            return False
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False

        meta["review_status"] = "reviewed" if approved else "rejected"
        meta["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        meta_file.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        return True

    def get_image_path(self, sample_id: str) -> Optional[Path]:
        path = self._images_dir / f"{sample_id}.jpg"
        return path if path.exists() else None

    @staticmethod
    def _detections_to_yolo(
        detections: list[Detection],
        image_width: int,
        image_height: int,
    ) -> str:
        """Convierte detecciones al formato YOLO: class_id x_c y_c w h (normalizado 0-1)."""
        if not image_width or not image_height:
            return ""

        lines = []
        for det in detections:
            box = det.box
            x_center = (box.x1 + box.x2) / 2.0 / image_width
            y_center = (box.y1 + box.y2) / 2.0 / image_height
            w = box.width / image_width
            h = box.height / image_height

            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            w = max(0.0, min(1.0, w))
            h = max(0.0, min(1.0, h))

            lines.append(
                f"{det.class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
            )

        return "\n".join(lines)
