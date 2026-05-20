# Diagramas y errores comunes

Complemento visual de [GUIA_ESTUDIO.md](GUIA_ESTUDIO.md). Acá están los
diagramas UML simplificados (en ASCII) y una lista de errores que cometí
durante el desarrollo, con sus soluciones — útiles si el profesor pregunta
"¿qué problemas encontraste?".

---

## 1. Jerarquía de procesadores

```
              ┌───────────────────────────┐
              │     BaseProcessor (ABC)   │
              │───────────────────────────│
              │ - _detector               │
              │ - _confidence             │
              │ - _renderer               │
              │───────────────────────────│
              │ + process(source)  [abstr]│
              │ + confidence  [property]  │
              │ # _run_inference(frame)   │
              │ # _draw_detections(res)   │
              └─────────────▲─────────────┘
                            │  (herencia)
       ┌────────────────────┼────────────────────┐
       │                    │                    │
┌──────┴───────┐    ┌───────┴────────┐   ┌───────┴────────┐
│ImageProcessor│    │ VideoProcessor │   │CameraProcessor │
│──────────────│    │────────────────│   │────────────────│
│+ process(    │    │+ process(      │   │+ process(      │
│   bytes)     │    │   path,        │   │   frame:       │
│              │    │   output_path) │   │   ndarray)     │
│+ encode_jpeg │    │# _reencode_to_ │   │+ stream_jpeg(  │
│  (estático)  │    │   h264         │   │   capture)     │
└──────────────┘    └────────────────┘   └────────────────┘
```

**Observaciones:**
- `BaseProcessor` es abstracta (no se puede instanciar).
- Las tres subclases comparten `_run_inference` y `_draw_detections` del padre.
- Cada una implementa `process` con tipos distintos: ese es el **polimorfismo**.

---

## 2. Jerarquía de renderers (Strategy)

```
        ┌───────────────────────────┐
        │     BoxRenderer (ABC)     │
        │───────────────────────────│
        │ + render(result)  [abstr] │
        └─────────────▲─────────────┘
                      │
     ┌────────────────┼────────────────┐
     │                │                │
┌────┴──────┐  ┌──────┴────────┐  ┌────┴────────┐
│ Classic   │  │   Minimal     │  │   Labeled   │
│ Renderer  │  │   Renderer    │  │   Renderer  │
│───────────│  │───────────────│  │─────────────│
│ caja gris │  │ solo la caja, │  │ caja gruesa │
│ + texto   │  │ sin texto     │  │ + label %   │
└───────────┘  └───────────────┘  └─────────────┘

Uso:
   proc.renderer = MinimalRenderer()   # cambio en caliente
```

---

## 3. Jerarquía de decoradores (Decorator)

```
              ┌───────────────────────────────┐
              │   DetectorDecorator (ABC)     │
              │───────────────────────────────│
              │ - _wrapped : detector         │
              │───────────────────────────────│
              │ + predict(image,c)  [abstr]   │
              │ + device, model_path,         │
              │   class_names  [delegan]      │
              └─────────────▲─────────────────┘
                            │
     ┌──────────────────────┼──────────────────────┐
     │                      │                      │
┌────┴─────────┐  ┌─────────┴────────┐  ┌──────────┴──────┐
│  Cached      │  │   Logging        │  │   Metrics       │
│  Detector    │  │   Detector       │  │   Detector      │
│──────────────│  │──────────────────│  │─────────────────│
│ - _cache     │  │ - _logger        │  │ - _calls        │
│ - _max_size  │  │                  │  │ - _total_time_s │
│ + stats      │  │                  │  │ + metrics       │
└──────────────┘  └──────────────────┘  └─────────────────┘

Composición apilable (decoradores envuelven a otros decoradores):

   PotholeDetector
        ▲
        │ envuelto por
   LoggingDetector
        ▲
        │ envuelto por
   MetricsDetector
        ▲
        │ envuelto por
   CachedDetector  ←── el llamador usa esto
```

---

## 4. Composición del procesador

```
┌─────────────────────────────────────┐
│         ImageProcessor              │
│─────────────────────────────────────│
│         (es-un BaseProcessor)       │
│                                     │
│  TIENE-UN:                          │
│      _detector : PotholeDetector ───┼──► instancia singleton
│      _renderer : BoxRenderer     ───┼──► ClassicRenderer por default
│      _confidence : float         ───┼──► 0.5 por default
│                                     │
└─────────────────────────────────────┘
```

`ImageProcessor` **ES-UN** `BaseProcessor` (herencia) y **TIENE-UN** detector y
un renderer (composición). Los dos juntos = composición sobre herencia bien
balanceada.

---

## 5. Composición del modelo de dominio

```
┌──────────────────────────────┐
│      DetectionResult         │
│──────────────────────────────│
│  image : np.ndarray          │
│  detections : list[Detection]│
│  source : str | None         │
└──────────────┬───────────────┘
               │ contiene N
               ▼
┌──────────────────────────┐
│       Detection          │
│──────────────────────────│
│  class_id : int          │
│  class_name : str        │
│  box : BoundingBox  ←────┼──┐
└──────────────────────────┘  │
                              │ contiene 1
                              ▼
              ┌──────────────────────────┐
              │      BoundingBox         │
              │──────────────────────────│
              │  x1, y1, x2, y2 : float  │
              │  confidence : float      │
              │  + width, height [prop]  │
              │  + area, center [prop]   │
              │  + xyxy [prop]           │
              └──────────────────────────┘
```

Tres niveles de composición: un resultado tiene N detecciones, cada detección
tiene 1 caja.

---

## 6. Flujo de petición HTTP (subir una imagen)

```
   Navegador
      │
      │ POST /imagen/  (multipart/form-data)
      ▼
   ┌─────────────────────────┐
   │  image_routes.py        │  ← capa de adaptador HTTP
   │  process()              │
   └─────────────────────────┘
      │ 1. Valida extensión
      │ 2. Lee bytes
      │ 3. Crea ImageProcessor(PotholeDetector(), ...)
      ▼
   ┌─────────────────────────┐
   │  ImageProcessor         │  ← capa de servicio
   │  process(bytes)         │
   └─────────────────────────┘
      │ a) _decode(bytes)    →  frame numpy
      │ b) _run_inference()  →  detector.predict()
      │                                │
      │                                ▼
      │                   ┌─────────────────────────┐
      │                   │  PotholeDetector        │
      │                   │  predict(frame, conf)   │
      │                   └─────────────────────────┘
      │                                │
      │                                ▼  YOLO.predict() en GPU
      │                                │  + traducción a objetos del dominio
      │                                ▼
      │ ←─────────────────────  DetectionResult
      │ c) _draw_detections(result)  →  ClassicRenderer.render()
      │ d) devuelve resultado anotado
      ▼
   ┌─────────────────────────┐
   │  image_routes.py        │
   │  - guarda en static/    │
   │  - render_template      │
   └─────────────────────────┘
      │
      ▼
   HTML con <img src="/static/results/abc.jpg">
      │
      ▼
   Navegador (usuario ve la imagen anotada)
```

---

## 7. Flujo de procesamiento de video

```
   POST /video/  con  archivo.mp4
        │
        ▼
   video_routes.py
        │ guarda en uploads/<uuid>.mp4
        │ VideoProcessor(detector, confidence)
        ▼
   VideoProcessor.process(in, out)
        │
        ├──► cv2.VideoCapture(in)        ← abre el video
        ├──► cv2.VideoWriter(temp.avi, MJPG)  ← codec siempre disponible
        │
        │    LOOP:
        │      cap.read()      → frame
        │      _run_inference  → result
        │      _draw_detections → annotated
        │      writer.write(annotated)
        │      contadores += 1
        │
        ├──► cap.release(); writer.release()
        │
        ├──► _reencode_to_h264(temp.avi, out.mp4)
        │       └──► ffmpeg embebido (imageio_ffmpeg)
        │            convierte a H.264 + yuv420p + faststart
        │
        ├──► temp.avi.unlink()
        │
        └──► return VideoStats(total, detected, time, ...)
                │
                ▼
        video_routes.py renderiza video.html
                │
                ▼
        <video src="static/results/<uuid>.mp4">  ← reproducible en navegador
```

---

## 8. Errores comunes que cometí (útil para "¿qué problemas tuviste?")

### 8.1 El video procesado no se reproducía en el navegador

**Síntoma:** OpenCV genera un `.mp4` pero el `<video>` HTML quedaba vacío o el
navegador decía "no se puede reproducir".

**Causa:** OpenCV en Windows (paquete `opencv-python` de pip) solo soporta el
codec `mp4v` (MPEG-4 Part 2). Los navegadores HTML5 solo reproducen H.264
(MPEG-4 Part 10 / AVC) dentro de `.mp4`.

**Solución:** generar primero un `.avi` temporal con codec MJPG (que siempre
funciona), después reencodear a `.mp4` H.264 con ffmpeg embebido vía
`imageio-ffmpeg`. Ver
[app/services/video_processor.py](app/services/video_processor.py).

---

### 8.2 Reenvíos accidentales del formulario de video

**Síntoma:** el usuario subía un video largo, no veía feedback inmediato, hacía
clic 8 veces y el server terminaba procesando el mismo video 8 veces en paralelo.

**Causa:** después del submit no había indicador de "estoy procesando".

**Solución:** [app/static/js/form.js](app/static/js/form.js) deshabilita el botón
y cambia el texto a "Procesando..." al enviar. Texto plano, sin spinner animado.

---

### 8.3 El procesamiento era lentísimo

**Síntoma:** procesar un video de 15 segundos tardaba más de un minuto.

**Causa:** Ultralytics no recibía explícitamente el `device` y a veces caía a
CPU aunque hubiera GPU disponible.

**Solución:** en [app/services/detector.py](app/services/detector.py), método
`_resolve_device`, autodetectar GPU con `torch.cuda.is_available()` y pasar
`device=self._device` a `predict()`. Mostramos el device en el header como pill.

---

### 8.4 La cámara en vivo abría la equivocada

**Síntoma:** `cv2.VideoCapture(0)` abría una cámara virtual (OBS / Iriun) en
lugar de la webcam física.

**Solución:** parametrizar el índice en la URL como `?device=N` y agregar un
input en la página para que el usuario lo cambie sin tocar código. Si el índice
no existe, devolver `503` en lugar de quedarse colgado. Ver
[app/routes/camera_routes.py](app/routes/camera_routes.py).

---

### 8.5 Caching y el bug del default mutable

**Casi-error:** en `DetectionResult`, si hubiera escrito:

```python
@dataclass
class DetectionResult:
    detections: list[Detection] = []   # ← BUG
```

Todas las instancias de `DetectionResult` compartirían la **misma** lista por
debajo. Modificar una afectaría a las otras.

**Solución correcta:** usar `field(default_factory=list)` que crea una lista
nueva en cada instancia. Ver
[app/models/detection_result.py](app/models/detection_result.py).

---

### 8.6 El Singleton recargaba el modelo en cada llamada

**Casi-error:** sin la bandera `_initialized` en
[app/services/detector.py](app/services/detector.py), cada vez que se escribiera
`PotholeDetector()` se ejecutaría todo el `__init__` (cargar el `.pt`, mover a
GPU, copiar nombres...). El Singleton solo evita crear **el objeto**, pero no el
`__init__`.

**Solución:** dentro de `__init__`, guarda `if self._initialized: return` al
inicio. Después se setea a `True`.

---

### 8.7 La librería de OpenCV no acepta floats en `cv2.rectangle`

**Síntoma:** al dibujar las cajas, `cv2.rectangle(img, (x1, y1), ...)` lanzaba
error porque las coordenadas venían como `float` desde YOLO.

**Solución:** la property `BoundingBox.xyxy` retorna ya las coordenadas como
`int`. Ver [app/models/bounding_box.py](app/models/bounding_box.py).

---

### 8.8 Devolver referencias en lugar de copias

**Casi-error:** en `PotholeDetector.class_names`, si retornara `self._class_names`
en lugar de `dict(self._class_names)`, el llamador podría mutar el dict interno
del detector.

**Por qué importa:** un detector mutable hace que la app sea impredecible. Es
parte de la encapsulación: el exterior recibe copias o tipos inmutables, nunca
referencias a estado interno.

---

## 9. Cómo defender cada decisión si el profesor pregunta

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué Singleton para el detector? | Cargar el modelo cuesta segundos y memoria; queremos UNA instancia. |
| ¿Por qué ABC y no solo herencia? | `ABC` impide instanciar la base por error y obliga a las subclases a implementar `process()`. |
| ¿Por qué frozen=True en BoundingBox? | Inmutabilidad = encapsulación fuerte. La caja no puede mutar a mitad del pipeline. |
| ¿Por qué Strategy para los renderers? | Permite cambiar el estilo sin tocar el procesador. Cumple SRP. |
| ¿Por qué Decorator para el detector? | Agregar caché/logs/métricas sin modificar `PotholeDetector`. Cumple open/closed. |
| ¿Por qué Factory para los procesadores? | Centraliza la decisión "qué clase concreta usar según el archivo". |
| ¿Por qué Application Factory en Flask? | Permite múltiples instancias de la app (tests), evita imports circulares. |
| ¿Por qué imageio-ffmpeg y no ffmpeg del sistema? | No queremos depender de que el usuario tenga ffmpeg instalado. Pip lo trae embebido. |
| ¿Por qué traduces "pothole" a "Bache" en el detector? | Para que toda la app aguas abajo (JSON, stats, UI) vea ya el nombre en español. |
| ¿Por qué tests con mocks del modelo? | Para que CI/tests corran sin descargar el .pt y sin necesidad de GPU. |
