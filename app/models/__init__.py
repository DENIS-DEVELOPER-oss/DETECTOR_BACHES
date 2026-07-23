from app.models.bounding_box import BoundingBox
from app.models.detection import Detection
from app.models.detection_result import DetectionResult
from app.models.gps_location import GpsLocation, OptionalLocation
from app.models.pothole_record import PotholeRecord, Severity

__all__ = [
    "BoundingBox",
    "Detection",
    "DetectionResult",
    "GpsLocation",
    "OptionalLocation",
    "PotholeRecord",
    "Severity",
]
