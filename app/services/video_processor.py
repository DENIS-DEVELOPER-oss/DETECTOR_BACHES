from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import cv2
import imageio_ffmpeg

from app.models import DetectionResult
from app.services.base_processor import BaseProcessor


@dataclass
class VideoStats:
    total_frames: int
    frames_with_detections: int
    total_detections: int
    fps: float
    output_path: Path
    inferences_run: int = 0
    frame_stride: int = 1
    max_confidence: float = 0.0

    @property
    def detection_rate(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.frames_with_detections / self.total_frames

    @property
    def speedup(self) -> float:
        return float(self.frame_stride) if self.frame_stride else 1.0

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "frames_with_detections": self.frames_with_detections,
            "total_detections": self.total_detections,
            "fps": self.fps,
            "detection_rate": self.detection_rate,
            "output_path": str(self.output_path),
            "inferences_run": self.inferences_run,
            "frame_stride": self.frame_stride,
        }


class VideoProcessor(BaseProcessor):
    """Procesa un archivo de video completo y escribe la versión anotada."""

    def process(
        self,
        source: Union[str, Path],
        output_path: Union[str, Path, None] = None,
        frame_stride: int = 1,
        inference_size: int = 640,
    ) -> VideoStats:
        """
        frame_stride: infiere 1 de cada N frames y reusa las cajas en los otros.
        inference_size: tamaño al que YOLO redimensiona antes de inferir.
        """
        if frame_stride < 1:
            frame_stride = 1

        input_path = Path(source)
        if output_path is None:
            output_path = input_path.with_name(f"{input_path.stem}_detected.mp4")
        output_path = Path(output_path)

        # OpenCV en Windows escribe mp4v que el <video> HTML no reproduce.
        # Escribo primero a .avi con MJPG y luego reencodeo a H.264 con ffmpeg.
        temp_path = output_path.with_suffix(".raw.avi")

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(temp_path), fourcc, fps, (width, height))

        total_frames = 0
        frames_with_detections = 0
        total_detections = 0
        inferences_run = 0
        max_confidence = 0.0

        last_detections: list = []

        try:
            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_index % frame_stride == 0:
                    result = self._detector.predict(
                        frame, confidence=self._confidence, imgsz=inference_size,
                    )
                    last_detections = list(result.detections)
                    inferences_run += 1
                    if result.has_detections:
                        total_detections += result.count
                        if result.max_confidence > max_confidence:
                            max_confidence = result.max_confidence

                synthetic = DetectionResult(image=frame, detections=last_detections)
                annotated = self._renderer.render(synthetic)
                writer.write(annotated)

                if last_detections:
                    frames_with_detections += 1

                total_frames += 1
                frame_index += 1
        finally:
            cap.release()
            writer.release()

        self._reencode_to_h264(temp_path, output_path)
        try:
            temp_path.unlink()
        except OSError:
            pass

        return VideoStats(
            total_frames=total_frames,
            frames_with_detections=frames_with_detections,
            total_detections=total_detections,
            fps=fps,
            output_path=output_path,
            inferences_run=inferences_run,
            frame_stride=frame_stride,
            max_confidence=max_confidence,
        )

    @staticmethod
    def _reencode_to_h264(input_path: Path, output_path: Path) -> None:
        """Convierte a H.264 (yuv420p) reproducible en HTML5 <video>."""
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(input_path),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-movflags", "+faststart",
                "-loglevel", "error",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
