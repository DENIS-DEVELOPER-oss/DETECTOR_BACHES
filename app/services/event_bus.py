from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from app.models import PotholeRecord, Severity


class PotholeSubscriber(ABC):
    """Base de todo suscriptor a eventos de bache."""

    @abstractmethod
    def on_pothole_detected(self, record: PotholeRecord) -> None:
        ...


class PotholeEventBus:
    """Registra suscriptores y despacha eventos."""

    def __init__(self) -> None:
        self._subscribers: list[PotholeSubscriber] = []

    def subscribe(self, subscriber: PotholeSubscriber) -> None:
        self._subscribers.append(subscriber)

    def unsubscribe(self, subscriber: PotholeSubscriber) -> None:
        if subscriber in self._subscribers:
            self._subscribers.remove(subscriber)

    def publish(self, record: PotholeRecord) -> None:
        for sub in self._subscribers:
            try:
                sub.on_pothole_detected(record)
            except Exception as e:
                logging.getLogger("event_bus").warning(
                    "Suscriptor %s falló: %s", type(sub).__name__, e,
                )

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


class LoggingSubscriber(PotholeSubscriber):
    """Cada bache se loguea con nivel INFO."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self._logger = logger or logging.getLogger("potholes")

    def on_pothole_detected(self, record: PotholeRecord) -> None:
        loc = str(record.location) if record.has_location else "sin GPS"
        self._logger.info(
            "Bache #%s registrado · %s detecciones · severidad=%s · %s",
            record.id, record.detections_count, record.severity.value, loc,
        )


class SeverityAlertSubscriber(PotholeSubscriber):
    """Alerta cuando la severidad es GRAVE."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self._logger = logger or logging.getLogger("alertas")
        self._grave_count = 0

    def on_pothole_detected(self, record: PotholeRecord) -> None:
        if record.severity != Severity.GRAVE:
            return
        self._grave_count += 1
        self._logger.warning(
            "ALERTA GRAVE #%s · %s detecciones · GPS=%s · total-graves-sesión=%d",
            record.id, record.detections_count,
            record.location if record.has_location else "sin GPS",
            self._grave_count,
        )

    @property
    def grave_count(self) -> int:
        return self._grave_count


class InMemoryFeedSubscriber(PotholeSubscriber):
    """Guarda los N últimos eventos en RAM para un endpoint /feed."""

    def __init__(self, capacity: int = 20) -> None:
        self._capacity = capacity
        self._feed: list[dict] = []

    def on_pothole_detected(self, record: PotholeRecord) -> None:
        self._feed.insert(0, record.to_dict())
        if len(self._feed) > self._capacity:
            self._feed = self._feed[: self._capacity]

    @property
    def feed(self) -> list[dict]:
        return list(self._feed)
