from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import imageio_ffmpeg

from app.services.base_processor import BaseProcessor


# Dataclass auxiliar para devolver las estadísticas del video.
# En vez de devolver un dict suelto desde process(), uso este objeto: queda
# tipado, con autocompletado en el IDE, y puedo meterle una @property propia
# (detection_rate) que se calcula al vuelo.
@dataclass
class VideoStats:
    total_frames: int
    frames_with_detections: int
    total_detections: int
    fps: float
    output_path: Path

    @property
    def detection_rate(self) -> float:
        # Calculado, no guardado. Si guardara este campo podría quedar
        # desincronizado si alguien modifica los contadores.
        if self.total_frames == 0:
            return 0.0
        return self.frames_with_detections / self.total_frames

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "frames_with_detections": self.frames_with_detections,
            "total_detections": self.total_detections,
            "fps": self.fps,
            "detection_rate": self.detection_rate,
            "output_path": str(self.output_path),
        }


class VideoProcessor(BaseProcessor):
    """Procesa un archivo de video completo y escribe la versión anotada en disco."""

    def process(self, source: Union[str, Path], output_path: Union[str, Path, None] = None) -> VideoStats:
        input_path = Path(source)
        if output_path is None:
            output_path = input_path.with_name(f"{input_path.stem}_detected.mp4")
        output_path = Path(output_path)

        # OpenCV en Windows solo puede escribir mp4v (MPEG-4 Part 2), que el
        # navegador NO reproduce en <video>. Truco: escribo primero a un .avi
        # temporal con MJPG y luego lo reencodeo a H.264 con ffmpeg para que
        # quede como .mp4 reproducible.
        temp_path = output_path.with_suffix(".raw.avi")

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # MJPG es un codec que SIEMPRE viene con OpenCV (no requiere ffmpeg
        # del sistema) y produce archivos grandes pero válidos para reencodear.
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(temp_path), fourcc, fps, (width, height))

        total_frames = 0
        frames_with_detections = 0
        total_detections = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                total_frames += 1
                result = self._run_inference(frame)
                if result.has_detections:
                    frames_with_detections += 1
                    total_detections += result.count
                annotated = self._draw_detections(result)
                writer.write(annotated)
        finally:
            cap.release()
            writer.release()

        # Paso 2: convertir el .avi temporal a un .mp4 con H.264 reproducible
        # en navegadores. El binario de ffmpeg lo provee imageio_ffmpeg como
        # archivo embebido, así no dependo de un ffmpeg instalado en el sistema.
        self._reencode_to_h264(temp_path, output_path)
        # Limpio el archivo intermedio para no llenar el disco.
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
        )

    @staticmethod
    def _reencode_to_h264(input_path: Path, output_path: Path) -> None:
        """Convierte un video a H.264 (yuv420p) reproducible en HTML5 <video>."""
        # -movflags +faststart pone los metadatos al inicio del archivo. Sin
        # esto, el navegador tiene que descargar el archivo entero antes de
        # empezar a reproducir. Con +faststart empieza enseguida.
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(input_path),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "fast",
                "-movflags", "+faststart",
                "-loglevel", "error",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
