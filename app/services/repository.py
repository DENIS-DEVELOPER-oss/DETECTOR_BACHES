from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.models import GpsLocation, PotholeRecord, Severity


class PotholeRepository:
    """Persistencia de PotholeRecord en SQLite."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS potholes (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        image_filename  TEXT NOT NULL,
        detections      INTEGER NOT NULL,
        max_confidence  REAL NOT NULL,
        area_ratio      REAL NOT NULL,
        image_width     INTEGER NOT NULL,
        image_height    INTEGER NOT NULL,
        latitude        REAL,
        longitude       REAL,
        severity        TEXT NOT NULL,
        captured_at     TEXT NOT NULL
    );
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(self._SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # sqlite3 es thread-local: abro/cierro por operación para evitar problemas con workers
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, record: PotholeRecord) -> PotholeRecord:
        location = record.location
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO potholes (
                    image_filename, detections, max_confidence, area_ratio,
                    image_width, image_height, latitude, longitude,
                    severity, captured_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.image_filename,
                    record.detections_count,
                    record.max_confidence,
                    record.area_ratio,
                    record.image_width,
                    record.image_height,
                    location.latitude if location else None,
                    location.longitude if location else None,
                    record.severity.value,
                    record.captured_at.isoformat(timespec="seconds"),
                ),
            )
            record.id = cursor.lastrowid
        return record

    def find_all(self, only_with_location: bool = False) -> list[PotholeRecord]:
        query = "SELECT * FROM potholes"
        if only_with_location:
            query += " WHERE latitude IS NOT NULL AND longitude IS NOT NULL"
        query += " ORDER BY captured_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_record(row) for row in rows]

    def find_by_id(self, record_id: int) -> Optional[PotholeRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM potholes WHERE id = ?", (record_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM potholes").fetchone()[0]

    def count_by_severity(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT severity, COUNT(*) AS n FROM potholes GROUP BY severity"
            ).fetchall()
        result = {s.value: 0 for s in Severity}
        for row in rows:
            result[row["severity"]] = row["n"]
        return result

    def delete_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM potholes")

    def average_confidence(self) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT AVG(max_confidence) FROM potholes").fetchone()
        return float(row[0]) if row and row[0] is not None else 0.0

    def average_area_ratio(self) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT AVG(area_ratio) FROM potholes").fetchone()
        return float(row[0]) if row and row[0] is not None else 0.0

    def count_by_day(self, days: int = 30) -> list[dict]:
        """Últimos N días CON DATOS (no desde hoy)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DATE(captured_at) AS d, COUNT(*) AS n
                FROM potholes
                GROUP BY d
                ORDER BY d DESC
                LIMIT ?
                """,
                (days,),
            ).fetchall()
        return [{"date": row["d"], "count": row["n"]} for row in reversed(rows)]

    def count_by_hour(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT CAST(strftime('%H', captured_at) AS INTEGER) AS h,
                       COUNT(*) AS n
                FROM potholes
                GROUP BY h
                ORDER BY h ASC
                """
            ).fetchall()
        by_hour = {row["h"]: row["n"] for row in rows}
        return [{"hour": h, "count": by_hour.get(h, 0)} for h in range(24)]

    def top_hotspots(self, precision: int = 2, limit: int = 5) -> list[dict]:
        """Top-k ubicaciones agrupando por lat/lon redondeados (precision 2 ≈ 1.1 km)."""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ROUND(latitude, {precision}) AS lat,
                       ROUND(longitude, {precision}) AS lon,
                       COUNT(*) AS n,
                       AVG(max_confidence) AS avg_conf
                FROM potholes
                WHERE latitude IS NOT NULL AND longitude IS NOT NULL
                GROUP BY lat, lon
                ORDER BY n DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {"latitude": row["lat"], "longitude": row["lon"],
             "count": row["n"], "avg_confidence": round(row["avg_conf"], 3)}
            for row in rows
        ]

    def find_recent(self, limit: int = 10) -> list[PotholeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM potholes ORDER BY captured_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def confidence_distribution(self, bins: int = 10) -> list[dict]:
        """Histograma de confianza en `bins` cubetas de 0 a 1."""
        width = 1.0 / bins
        buckets = [{"range": f"{i*width:.1f}-{(i+1)*width:.1f}",
                    "lo": i * width, "hi": (i + 1) * width, "count": 0}
                   for i in range(bins)]

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT max_confidence FROM potholes"
            ).fetchall()

        for r in rows:
            c = float(r["max_confidence"])
            idx = min(int(c / width), bins - 1)
            buckets[idx]["count"] += 1

        return [{"range": b["range"], "count": b["count"]} for b in buckets]

    def cumulative_by_day(self, days: int = 30) -> list[dict]:
        daily = self.count_by_day(days=days)
        result = []
        running = 0
        for d in daily:
            running += d["count"]
            result.append({"date": d["date"], "cumulative": running})
        return result

    def detections_per_image_histogram(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT detections AS n, COUNT(*) AS imgs FROM potholes GROUP BY n ORDER BY n"
            ).fetchall()
        return [{"detections": row["n"], "images": row["imgs"]} for row in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PotholeRecord:
        location: Optional[GpsLocation] = None
        if row["latitude"] is not None and row["longitude"] is not None:
            location = GpsLocation(
                latitude=row["latitude"],
                longitude=row["longitude"],
            )
        return PotholeRecord(
            id=row["id"],
            image_filename=row["image_filename"],
            detections_count=row["detections"],
            max_confidence=row["max_confidence"],
            area_ratio=row["area_ratio"],
            image_width=row["image_width"],
            image_height=row["image_height"],
            location=location,
            severity=Severity(row["severity"]),
            captured_at=datetime.fromisoformat(row["captured_at"]),
        )
