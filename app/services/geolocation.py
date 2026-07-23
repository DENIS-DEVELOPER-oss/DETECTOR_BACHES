from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional, Union

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

from app.models.gps_location import GpsLocation, OptionalLocation


class GeoExtractor:
    """Extrae coordenadas GPS desde el EXIF de imágenes JPEG/HEIC."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self._logger = logger or logging.getLogger("geolocation")

    def extract_from_bytes(self, data: bytes) -> OptionalLocation:
        try:
            image = Image.open(io.BytesIO(data))
        except Exception as e:
            self._logger.warning("No se pudo abrir la imagen para EXIF: %s", e)
            return None
        return self._extract(image)

    def extract_from_path(self, path: Union[str, Path]) -> OptionalLocation:
        try:
            image = Image.open(path)
        except Exception as e:
            self._logger.warning("No se pudo abrir %s para EXIF: %s", path, e)
            return None
        return self._extract(image)

    def _extract(self, image: Image.Image) -> OptionalLocation:
        exif_data = getattr(image, "_getexif", lambda: None)()
        if not exif_data:
            return None

        gps_info: Optional[dict] = None
        for tag_id, value in exif_data.items():
            if TAGS.get(tag_id) == "GPSInfo":
                gps_info = value
                break

        if not gps_info:
            return None

        gps: dict = {}
        for tag_id, value in gps_info.items():
            name = GPSTAGS.get(tag_id, tag_id)
            gps[name] = value

        required = ("GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef")
        if not all(k in gps for k in required):
            return None

        try:
            return GpsLocation.from_dms(
                lat_dms=gps["GPSLatitude"],
                lat_ref=str(gps["GPSLatitudeRef"]),
                lon_dms=gps["GPSLongitude"],
                lon_ref=str(gps["GPSLongitudeRef"]),
            )
        except (ValueError, TypeError) as e:
            self._logger.warning("EXIF GPS inválido: %s", e)
            return None
