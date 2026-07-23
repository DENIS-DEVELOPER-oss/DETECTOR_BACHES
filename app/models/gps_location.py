from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GpsLocation:
    """Coordenada GPS en grados decimales (WGS84)."""

    latitude: float
    longitude: float

    def __post_init__(self) -> None:
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError(f"Latitud fuera de rango [-90, 90]: {self.latitude}")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError(f"Longitud fuera de rango [-180, 180]: {self.longitude}")

    @property
    def is_in_puno_region(self) -> bool:
        return (-17.5 <= self.latitude <= -14.5) and (-71.5 <= self.longitude <= -68.5)

    @classmethod
    def from_dms(
        cls,
        lat_dms: tuple[float, float, float],
        lat_ref: str,
        lon_dms: tuple[float, float, float],
        lon_ref: str,
    ) -> "GpsLocation":
        """Convierte DMS (grados/minutos/segundos, formato EXIF) a decimal."""
        lat = cls._dms_to_decimal(lat_dms, lat_ref)
        lon = cls._dms_to_decimal(lon_dms, lon_ref)
        return cls(latitude=lat, longitude=lon)

    @staticmethod
    def _dms_to_decimal(dms: tuple[float, float, float], ref: str) -> float:
        degrees, minutes, seconds = float(dms[0]), float(dms[1]), float(dms[2])
        decimal = degrees + minutes / 60.0 + seconds / 3600.0
        if ref.upper() in ("S", "W"):
            decimal = -decimal
        return decimal

    def to_dict(self) -> dict:
        return {"latitude": self.latitude, "longitude": self.longitude}

    def __str__(self) -> str:
        return f"{self.latitude:.6f}, {self.longitude:.6f}"


OptionalLocation = Optional[GpsLocation]
