# Guía de estudio — Detector de baches con POO

Documento para entender el proyecto y poder explicarlo en clase. Está organizado
por conceptos: primero la visión general, después cada principio POO con su
ubicación exacta en el código, después los patrones de diseño y finalmente un
listado de preguntas probables.

---

## 1. ¿Qué hace el proyecto?

Aplicación web en Flask que detecta baches en imágenes y videos usando un modelo
**YOLOv8m** entrenado por nosotros (el notebook con el entrenamiento está en
[notebooks/photole_detection.ipynb](notebooks/photole_detection.ipynb)).

Tiene cuatro modos de uso:

| Modo | Entrada | Procesador usado | Salida |
|---|---|---|---|
| Imagen | archivo .jpg/.png/... | `ImageProcessor` | imagen con cajas dibujadas |
| Cámara (foto) | foto del navegador | `ImageProcessor` | imagen con cajas |
| Video | archivo .mp4/.avi/... | `VideoProcessor` | video con cajas + estadísticas |
| En vivo | webcam del servidor | `CameraProcessor` | stream MJPEG en tiempo real |

---

## 2. Arquitectura por capas

```
PROYECTO_POO/
├── app/
│   ├── __init__.py        Application factory (crea la app de Flask)
│   ├── config.py          Rutas, umbrales, colores, traducciones de clases
│   ├── models/            DATOS del dominio (objetos puros, sin lógica HTTP)
│   │   ├── bounding_box.py
│   │   ├── detection.py
│   │   └── detection_result.py
│   ├── services/          LÓGICA: detector, procesadores, renderers
│   │   ├── detector.py
│   │   ├── detector_decorators.py
│   │   ├── base_processor.py
│   │   ├── image_processor.py
│   │   ├── video_processor.py
│   │   ├── camera_processor.py
│   │   ├── renderers.py
│   │   └── processor_factory.py
│   ├── routes/            ADAPTADOR HTTP (Flask blueprints)
│   │   ├── main.py
│   │   ├── image_routes.py
│   │   ├── video_routes.py
│   │   └── camera_routes.py
│   ├── templates/         PRESENTACIÓN (Jinja2)
│   └── static/            CSS + JS vanilla
├── modelo/detector_baches.pt   Pesos entrenados
├── tests/                 Tests con pytest (50 en total)
└── run.py                 Punto de entrada
```

La regla importante es: **cada capa solo conoce a la de abajo, nunca al revés**.

- Las rutas usan los servicios, pero los servicios no saben que existe Flask.
- Los servicios usan los modelos, pero los modelos no saben que existen los servicios.
- Los modelos no saben de OpenCV ni de YOLO.

Esto es lo que permite que si mañana cambio de Flask a FastAPI, o de YOLOv8 a
otro detector, solo se toca una capa.

---

## 3. Los cuatro pilares de POO en este proyecto

### 3.1 Encapsulación

**Qué es:** ocultar el estado interno de un objeto y exponer solo lo necesario,
controlando cómo se modifica.

**Dónde está en el proyecto:**

**a) [app/models/bounding_box.py](app/models/bounding_box.py)**

```python
@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(...)
```

- `frozen=True` hace que **no se puedan modificar los atributos** después de crear el objeto. Si alguien intenta `box.x1 = 99`, Python lanza error. La caja queda como "solo lectura".
- `__post_init__` impone **invariantes**: una caja siempre tiene área positiva y la confianza está entre 0 y 1. Si no fuera así, se rechaza la creación.
- Las propiedades `width`, `height`, `area`, `center` se **calculan al vuelo** con `@property`, no se guardan. Así nunca pueden estar desactualizadas respecto a `x1/x2/y1/y2`.

**b) [app/services/base_processor.py](app/services/base_processor.py)**

```python
@property
def confidence(self) -> float:
    return self._confidence

@confidence.setter
def confidence(self, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(...)
    self._confidence = value
```

- El atributo `_confidence` (con guion bajo por convención) es **privado**.
- Se expone con `@property` para leerlo y un setter con **validación**: si alguien intenta poner `proc.confidence = 99`, falla.
- Sin esto, cualquiera podría meter un valor inválido y romper el modelo.

**c) [app/services/detector.py](app/services/detector.py)**

```python
@property
def class_names(self) -> dict[int, str]:
    return dict(self._class_names)  # COPIA, no la referencia
```

- Devolvemos una **copia** del dict interno. Si devolviéramos la referencia, alguien podría escribir `detector.class_names[0] = "otra cosa"` y romper todo. Con `dict(...)` el llamador recibe una copia que puede modificar libremente sin afectar al detector.

**Cómo lo explicas:** "Los objetos protegen sus invariantes. La caja no puede
nacer degenerada. El umbral no puede salirse de [0, 1]. Y nadie puede modificar
el dict interno del detector accidentalmente."

---

### 3.2 Herencia

**Qué es:** una clase hija recibe atributos y métodos de una clase padre, y los
puede extender o modificar.

**Dónde está en el proyecto:**

**a) Procesadores ([app/services/](app/services/))**

```
BaseProcessor (abstracta)
├── ImageProcessor
├── VideoProcessor
└── CameraProcessor
```

Las tres heredan de `BaseProcessor` y reciben gratis:
- el constructor que inyecta detector + renderer
- la property `confidence` con su validación
- los métodos `_run_inference()` y `_draw_detections()`

Solo necesitan implementar `process()`.

**b) Renderers ([app/services/renderers.py](app/services/renderers.py))**

```
BoxRenderer (abstracta)
├── ClassicRenderer
├── MinimalRenderer
└── LabeledRenderer
```

**c) Decoradores ([app/services/detector_decorators.py](app/services/detector_decorators.py))**

```
DetectorDecorator (abstracta)
├── CachedDetector
├── LoggingDetector
└── MetricsDetector
```

**Cómo lo explicas:** "Tengo tres procesadores distintos pero comparten cómo
corren la inferencia y cómo dibujan las cajas. En vez de copiar y pegar ese
código tres veces, lo pongo una sola vez en `BaseProcessor` y las subclases lo
heredan."

---

### 3.3 Polimorfismo

**Qué es:** el mismo método, llamado sobre objetos distintos, hace cosas
distintas según el tipo concreto del objeto.

**Dónde está en el proyecto:**

**a) `process()` de los procesadores**

```python
ImageProcessor.process(bytes)        -> DetectionResult
VideoProcessor.process(Path)         -> VideoStats
CameraProcessor.process(np.ndarray)  -> DetectionResult
```

Los tres implementan el **mismo método abstracto** `process()` declarado en
`BaseProcessor`, pero cada uno con tipos de entrada y salida distintos. Quien
los usa puede escribir `procesador.process(fuente)` sin saber cuál tiene.

**b) `render()` de los renderers**

```python
ClassicRenderer().render(result)  # cajas grises + texto pequeño
MinimalRenderer().render(result)  # solo la caja, sin texto
LabeledRenderer().render(result)  # caja gruesa + texto grande
```

El procesador llama `self._renderer.render(result)` sin importarle cuál es.
Cambiar el estilo = cambiar el renderer.

**c) `predict()` del detector y sus decoradores**

`PotholeDetector.predict()` y `CachedDetector.predict()` tienen la misma firma.
Quien recibe "un detector" no sabe si es el original o uno decorado, ni le
importa: lo usa igual.

**Cómo lo explicas:** "Defino el método `process` en la base. Cada subclase
decide qué pasa cuando se invoca según su propio tipo. El llamador no necesita
saber cuál subclase tiene enfrente."

---

### 3.4 Abstracción

**Qué es:** definir lo que se debe poder hacer sin decir cómo se hace.

**Dónde está en el proyecto:**

**a) Las tres clases abstractas (ABCs)**

```python
# app/services/base_processor.py
class BaseProcessor(ABC):
    @abstractmethod
    def process(self, source: Any) -> Any:
        ...

# app/services/renderers.py
class BoxRenderer(ABC):
    @abstractmethod
    def render(self, result: DetectionResult) -> np.ndarray:
        ...

# app/services/detector_decorators.py
class DetectorDecorator(ABC):
    @abstractmethod
    def predict(self, image, confidence=0.5) -> DetectionResult:
        ...
```

`ABC` viene de `abc.ABC`. Lo que hace `@abstractmethod` es:
- Marca el método como obligatorio para las subclases.
- Hace que la clase abstracta **no se pueda instanciar directamente**. Si escribes `BaseProcessor(detector)` Python lanza `TypeError`.

**b) Separación de capas como abstracción de alto nivel**

Las **rutas** ([app/routes/image_routes.py](app/routes/image_routes.py)) no saben
nada de cómo se procesan las imágenes. Solo escriben:

```python
processor = ImageProcessor(PotholeDetector(), confidence=confidence)
result = processor.process(file.read())
```

Si mañana cambio toda la lógica interna del procesador, las rutas siguen funcionando.

**Cómo lo explicas:** "La clase abstracta dice QUÉ debe poder hacer cualquier
procesador (un método `process`), sin decir CÓMO. Cada subclase aporta el cómo
específico para imagen, video o cámara."

---

## 4. Patrones de diseño aplicados

### 4.1 Singleton — `PotholeDetector`

**Archivo:** [app/services/detector.py](app/services/detector.py)

**Por qué:** cargar el modelo desde disco tarda varios segundos y consume
memoria. Queremos una sola instancia compartida durante toda la vida del proceso.

**Cómo está implementado:**

```python
class PotholeDetector:
    _instance: Optional["PotholeDetector"] = None
    _initialized: bool = False

    def __new__(cls, ...):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, ...):
        if self._initialized:
            return       # idempotente
        ...
        PotholeDetector._initialized = True
```

- `__new__` es lo que **realmente crea el objeto**, antes de `__init__`. Si ya existe instancia, devolvemos esa.
- `_initialized` evita que `__init__` recargue el modelo en cada llamada (sin esta guarda, llamar `PotholeDetector()` dos veces cargaría el modelo dos veces).

**Cómo lo demuestras:**

```python
a = PotholeDetector()
b = PotholeDetector()
assert a is b   # son el MISMO objeto en memoria
```

El test [tests/test_services.py](tests/test_services.py) `test_es_singleton` lo verifica.

---

### 4.2 Template Method — `BaseProcessor`

**Archivo:** [app/services/base_processor.py](app/services/base_processor.py)

**Por qué:** los tres procesadores comparten pasos comunes (inferencia y dibujo).
En vez de duplicar ese código, lo ponemos UNA vez en la clase padre y las
subclases lo invocan.

**Cómo está implementado:**

```python
class BaseProcessor(ABC):
    def _run_inference(self, frame):  # implementado en el padre
        return self._detector.predict(frame, confidence=self._confidence)

    def _draw_detections(self, result):  # implementado en el padre
        return self._renderer.render(result)

    @abstractmethod
    def process(self, source):  # las subclases lo implementan
        ...
```

```python
class ImageProcessor(BaseProcessor):
    def process(self, source):
        frame = self._decode(source)
        result = self._run_inference(frame)   # reusa del padre
        annotated = self._draw_detections(result)  # reusa del padre
        return DetectionResult(image=annotated, ...)
```

**Cómo lo explicas:** "El esqueleto del algoritmo está en el padre. Las
subclases solo rellenan los huecos específicos. Esto evita duplicación y asegura
que todos sigan el mismo pipeline."

---

### 4.3 Strategy — `BoxRenderer`

**Archivo:** [app/services/renderers.py](app/services/renderers.py)

**Por qué:** podríamos querer dibujar las cajas de varias formas distintas
(clásico, minimalista, con etiqueta grande) sin tocar el procesador.

**Cómo está implementado:**

```python
class BoxRenderer(ABC):
    @abstractmethod
    def render(self, result) -> np.ndarray: ...

class ClassicRenderer(BoxRenderer): ...
class MinimalRenderer(BoxRenderer): ...
class LabeledRenderer(BoxRenderer): ...
```

El procesador recibe un renderer por constructor:

```python
proc = ImageProcessor(detector, renderer=MinimalRenderer())
# o cambiarlo en caliente:
proc.renderer = LabeledRenderer()
```

**Cómo lo explicas:** "El procesador no sabe ni quiere saber cómo se dibujan
las cajas. Delega a una estrategia. Cambiar el estilo es cambiar la estrategia."

---

### 4.4 Decorator — `DetectorDecorator`

**Archivo:** [app/services/detector_decorators.py](app/services/detector_decorators.py)

**Por qué:** queremos agregar comportamiento al detector (caché, logs, métricas)
sin modificar la clase `PotholeDetector`. Esto es el principio **abierto/cerrado**:
abierto a extensión, cerrado a modificación.

**Cómo está implementado:**

```python
class DetectorDecorator(ABC):
    def __init__(self, wrapped):
        self._wrapped = wrapped

    @abstractmethod
    def predict(self, image, confidence=0.5): ...

    @property
    def device(self):  # delega al wrapped
        return self._wrapped.device

class CachedDetector(DetectorDecorator):
    def predict(self, image, confidence=0.5):
        key = (hash(image.tobytes()), confidence)
        if key in self._cache:
            return self._cache[key]
        result = self._wrapped.predict(image, confidence)
        self._cache[key] = result
        return result
```

Lo más potente: los decoradores **se apilan**:

```python
base = PotholeDetector()
detector = CachedDetector(MetricsDetector(LoggingDetector(base)))
```

Esto da un detector que **loguea**, **mide tiempo** y **cachea**, sin haber
tocado una sola línea de `PotholeDetector`.

**Cómo lo explicas:** "Cada decorador envuelve a otro, agregando una capa de
comportamiento. Como todos tienen el mismo método `predict`, desde fuera se ven
iguales al original. Esto se llama duck typing."

---

### 4.5 Factory Method — `ProcessorFactory`

**Archivo:** [app/services/processor_factory.py](app/services/processor_factory.py)

**Por qué:** las rutas no deberían decidir manualmente "si es .jpg uso
ImageProcessor, si es .mp4 uso VideoProcessor". Eso se centraliza.

**Cómo está implementado:**

```python
class ProcessorFactory:
    @staticmethod
    def from_file(path, detector=None, confidence=0.5, renderer=None) -> BaseProcessor:
        ext = Path(path).suffix.lower()
        detector = detector or PotholeDetector()
        if ext in ALLOWED_IMAGE_EXTS:
            return ImageProcessor(detector, confidence, renderer)
        if ext in ALLOWED_VIDEO_EXTS:
            return VideoProcessor(detector, confidence, renderer)
        raise ValueError(...)
```

**Cómo lo explicas:** "El llamador no decide qué clase concreta crear. Solo le
pasa el archivo al factory. Si mañana agrego `AudioProcessor` para audio, solo
toco este archivo."

---

### 4.6 Application Factory (Flask) — `create_app`

**Archivo:** [app/__init__.py](app/__init__.py)

**Por qué:** en lugar de crear la app Flask como variable global, la creamos
dentro de una función. Esto permite crear varias apps con configuraciones
distintas (útil para tests) y evita problemas de imports circulares.

```python
def create_app() -> Flask:
    app = Flask(__name__, ...)
    app.config[...] = ...
    PotholeDetector(model_path=...)  # carga el modelo una vez
    app.register_blueprint(main_bp)
    ...
    return app
```

---

## 5. Conceptos complementarios

### 5.1 Composición vs herencia

**Composición** = "TIENE-UN". **Herencia** = "ES-UN".

| Caso | Cuál usamos | Por qué |
|---|---|---|
| `Detection` tiene una `BoundingBox` | Composición | Una detección no ES una caja, TIENE una caja |
| `ImageProcessor` y `BaseProcessor` | Herencia | Un ImageProcessor ES UN BaseProcessor |
| `BaseProcessor` tiene un detector y un renderer | Composición | El procesador no es un detector |
| `CachedDetector` y `DetectorDecorator` | Herencia | Un CachedDetector ES UN DetectorDecorator |
| `DetectorDecorator` envuelve un detector | Composición | El decorador no es un detector, lo envuelve |

**Regla práctica:** preferir composición salvo cuando claramente hay relación
"es-un" + se quiere reutilizar comportamiento del padre.

---

### 5.2 Inyección de dependencias

Los procesadores **reciben** el detector y el renderer en lugar de crearlos:

```python
# Mal (acoplado):
class ImageProcessor:
    def __init__(self):
        self._detector = PotholeDetector()  # acoplado al singleton

# Bien (inyectado):
class ImageProcessor(BaseProcessor):
    def __init__(self, detector, confidence=0.5, renderer=None):
        self._detector = detector
```

**Ventaja para tests:** en
[tests/test_services.py](tests/test_services.py) inyectamos un detector falso
(mock) que no requiere descargar el modelo real.

---

### 5.3 Inmutabilidad

Patrón fuerte en el proyecto:

- `BoundingBox` y `Detection` son `frozen=True`.
- `class_names` se expone como copia.
- `filter_by_confidence` devuelve un **nuevo** `DetectionResult` en lugar de mutar.

**Por qué:** un objeto inmutable es seguro de pasar entre funciones. Nadie lo
puede romper accidentalmente. Es una forma fuerte de encapsulación.

---

### 5.4 Duck typing

> "Si camina como pato y suena como pato, es un pato."

Los decoradores **no heredan de `PotholeDetector`** pero tienen un método
`predict(image, confidence)` con la misma firma. Cuando el procesador llama
`self._detector.predict(...)`, le da igual si es el detector real o un
decorador: solo necesita que tenga ese método.

---

## 6. Flujo completo: ¿qué pasa cuando subo una imagen?

```
1. Usuario en el navegador clickea "Procesar" con imagen.jpg
   ↓
2. El navegador envía POST /imagen/ con el archivo en multipart/form-data
   ↓
3. Flask lo recibe en app/routes/image_routes.py → process()
   ↓
4. La ruta valida que la extensión esté en ALLOWED_IMAGE_EXTS
   ↓
5. Construye:
       detector  = PotholeDetector()   ← devuelve el singleton ya cargado
       processor = ImageProcessor(detector, confidence)
   ↓
6. Llama processor.process(file.read())
       │
       └──> ImageProcessor.process(bytes):
                a) frame = self._decode(bytes)         ← cv2.imdecode
                b) result = self._run_inference(frame)  ← detector.predict()
                                │
                                └─> YOLO.predict() en GPU
                                    devuelve cajas crudas
                                    el detector las convierte a
                                    BoundingBox + Detection objects
                c) annotated = self._draw_detections(result)
                                └─> renderer.render(result)
                                    dibuja cajas con OpenCV
                d) devuelve DetectionResult con la imagen anotada
   ↓
7. La ruta guarda la imagen en app/static/results/<uuid>.jpg
   ↓
8. Renderiza image.html pasándole result + image_url
   ↓
9. El navegador recibe HTML con <img src="/static/results/...">
   ↓
10. Usuario ve la imagen con las cajas
```

---

## 7. Flujo completo: ¿qué pasa con un video?

```
1. POST /video/ con archivo.mp4
   ↓
2. Ruta video_routes.py guarda el archivo en uploads/
   ↓
3. processor = VideoProcessor(PotholeDetector(), confidence)
   ↓
4. processor.process(input_path, output_path)
       │
       ├─> Abre el video con cv2.VideoCapture
       ├─> Crea un VideoWriter temporal en .raw.avi (MJPG)
       ├─> Loop frame por frame:
       │       result = self._run_inference(frame)
       │       annotated = self._draw_detections(result)
       │       writer.write(annotated)
       │       contadores += 1
       ├─> Cierra el writer
       ├─> Llama _reencode_to_h264(temp_path, output_path)
       │       └─> ffmpeg embebido convierte .avi → .mp4 H.264
       ├─> Borra el .avi temporal
       └─> Devuelve VideoStats con totales
   ↓
5. Ruta renderiza video.html con stats + url del .mp4
   ↓
6. El navegador reproduce el video H.264 en <video>
```

---

## 8. Preguntas que te podría hacer el profesor

### Sobre encapsulación

**P: ¿Por qué `BoundingBox` es `frozen=True`?**
R: Para que una vez creada no se pueda modificar. Garantiza que las cajas que
pasan por el pipeline (procesador → renderer → JSON) son las mismas que se
crearon. Es una forma de encapsulación: protege la integridad del objeto.

**P: ¿Por qué `class_names` devuelve `dict(self._class_names)` y no `self._class_names`?**
R: Para que el llamador reciba una copia, no la referencia interna. Si
devolviera la referencia, alguien podría mutar el dict desde fuera y romper el
detector. Devolver una copia hace que el atributo sea "de solo lectura
defensivo".

---

### Sobre herencia y polimorfismo

**P: ¿Por qué `BaseProcessor` es abstracta?**
R: Porque no tiene sentido instanciar un "procesador genérico". Cada subclase
sabe cómo procesar su tipo específico (imagen, video, cámara). Hacerla abstracta
con `ABC` impide que alguien escriba `BaseProcessor(...)` por error.

**P: Si las tres clases implementan `process()` con tipos distintos, ¿es realmente polimorfismo?**
R: Sí, es polimorfismo paramétrico/ad-hoc. El nombre del método y su rol
conceptual son los mismos; cambian los tipos concretos según el contexto. Python
permite esto por duck typing.

**P: ¿Cómo agregarías un nuevo tipo de procesador, por ejemplo para audio?**
R: Crearía `AudioProcessor(BaseProcessor)`, implementaría `process(audio_bytes)`,
y reutilizaría todo lo demás (detector, renderer, validación de confianza).
Después agregaría una entrada al `ProcessorFactory`.

---

### Sobre patrones

**P: ¿Cómo aseguras que el modelo se carga una sola vez?**
R: Con el patrón Singleton. `PotholeDetector.__new__` devuelve siempre la misma
instancia, y `__init__` tiene una guarda `_initialized` que evita recargar el
modelo. El factory de la app (`create_app`) crea la instancia una vez al
arrancar; las rutas posteriores reciben la misma instancia.

**P: ¿Qué pasa si queremos agregar logging a las inferencias sin modificar `PotholeDetector`?**
R: Lo envolvemos con `LoggingDetector`, que es un decorator. Como tiene
`predict()` con la misma firma, todo lo que esperaba un detector funciona igual,
pero ahora se loguea cada llamada. Es el principio abierto/cerrado en acción.

**P: ¿Cuál es la diferencia entre el decorator del proyecto y el `@decorator` de Python?**
R: Son cosas distintas con nombre parecido. El patrón Decorator (GoF) es una
clase que envuelve otra. El `@decorator` de Python es azúcar sintáctico para
funciones que modifican otras funciones. Aquí usamos el patrón clásico de POO.

---

### Sobre diseño

**P: ¿Por qué los procesadores no crean su propio detector?**
R: Para poder inyectarlo. Si lo crearan, los tests tendrían que cargar el modelo
real para poder testear el procesador. Como se inyecta, en tests le pasamos un
mock. Esto se llama inyección de dependencias.

**P: ¿Por qué hay una capa de "modelos" separada de los "servicios"?**
R: Los modelos son objetos de datos puros (sin lógica HTTP, sin OpenCV, sin
YOLO). Los servicios contienen la lógica de procesamiento. Las rutas adaptan
HTTP a llamadas a servicios. Esta separación permite testear cada capa
independientemente.

**P: ¿Cómo cambiarías el estilo de las cajas en la imagen?**
R: Cambiando el renderer. `ImageProcessor(detector, renderer=MinimalRenderer())`
dibuja solo cajas sin texto. `LabeledRenderer()` dibuja con etiquetas grandes.
No hay que tocar el procesador.

---

### Sobre el modelo y la inferencia

**P: ¿Cómo se entrenó el modelo?**
R: Con el notebook [notebooks/photole_detection.ipynb](notebooks/photole_detection.ipynb).
1977 imágenes (1581 train + 396 valid), 50 épocas, YOLOv8m, imgsz 640, batch 8,
en una RTX 4060. Métricas finales: mAP@50 = 0.81, precision = 0.82, recall = 0.73.

**P: ¿Por qué usaste YOLOv8m y no nano o small?**
R: Por balance entre velocidad y precisión. Nano es ~5x más rápido pero detecta
peor baches pequeños y a distancia. Medium da mejor mAP. La GPU disponible
(RTX 4060) lo procesa en tiempo real igual.

**P: ¿Por qué traduces "pothole" a "Bache" en el detector y no en el renderer?**
R: Para que toda la app aguas abajo (JSON, stats, renderers, tests) vea ya
"Bache". Si solo tradujera al dibujar, la API expondría "pothole" pero la imagen
diría "Bache" — inconsistencia. Traducir en la frontera (el detector) mantiene
un único nombre canónico en español.

---

## 9. Mapa rápido de archivos

| Archivo | Qué contiene | Conceptos clave |
|---|---|---|
| [app/__init__.py](app/__init__.py) | `create_app()` factory de Flask | Application Factory |
| [app/config.py](app/config.py) | rutas, umbrales, colores, traducciones | constantes |
| [app/models/bounding_box.py](app/models/bounding_box.py) | clase `BoundingBox` | encapsulación, inmutabilidad, `@property` |
| [app/models/detection.py](app/models/detection.py) | clase `Detection` | composición |
| [app/models/detection_result.py](app/models/detection_result.py) | clase `DetectionResult` | `@property`, `__iter__`, `__len__` |
| [app/services/detector.py](app/services/detector.py) | `PotholeDetector` | **Singleton**, encapsulación |
| [app/services/detector_decorators.py](app/services/detector_decorators.py) | 3 decoradores | **Decorator**, ABC |
| [app/services/base_processor.py](app/services/base_processor.py) | `BaseProcessor` | **Abstracción (ABC)**, **Template Method**, encapsulación, inyección |
| [app/services/image_processor.py](app/services/image_processor.py) | procesa imágenes | herencia, polimorfismo |
| [app/services/video_processor.py](app/services/video_processor.py) | procesa videos | herencia, polimorfismo |
| [app/services/camera_processor.py](app/services/camera_processor.py) | foto y streaming | herencia, generadores |
| [app/services/renderers.py](app/services/renderers.py) | `BoxRenderer` + 3 estilos | **Strategy**, ABC |
| [app/services/processor_factory.py](app/services/processor_factory.py) | `ProcessorFactory` | **Factory Method** |
| [app/routes/main.py](app/routes/main.py) | ruta `/` | Flask blueprint |
| [app/routes/image_routes.py](app/routes/image_routes.py) | `/imagen/` | blueprint, validación |
| [app/routes/video_routes.py](app/routes/video_routes.py) | `/video/` | blueprint |
| [app/routes/camera_routes.py](app/routes/camera_routes.py) | `/camara/`, `/camara/vivo/` | blueprint, MJPEG streaming |
| [tests/test_models.py](tests/test_models.py) | 14 tests de modelos | TDD, encapsulación |
| [tests/test_services.py](tests/test_services.py) | 12 tests de servicios | mocks, fixtures |
| [tests/test_patterns.py](tests/test_patterns.py) | 20 tests de patrones | Strategy, Decorator, Factory |
| [tests/test_app.py](tests/test_app.py) | 4 tests de rutas | Flask test client |

---

## 10. Resumen ejecutivo (un minuto de explicación)

> "Es una app web que detecta baches usando un YOLOv8 que entrené. La arquitectura
> tiene cuatro capas: modelos (datos), servicios (lógica), rutas (HTTP) y
> plantillas (UI). Aplico los cuatro pilares de POO: encapsulación con dataclasses
> frozen y properties validadas, herencia entre los tres procesadores que extienden
> una base abstracta, polimorfismo en el método `process` que cada uno implementa a
> su manera, y abstracción con clases `ABC` que definen el contrato sin la
> implementación. Además uso cinco patrones de diseño: Singleton para que el modelo
> se cargue una sola vez, Template Method en el procesador base, Strategy para
> intercambiar estilos de dibujo, Decorator para envolver el detector con caché,
> logs y métricas sin modificarlo, y Factory Method para crear el procesador
> correcto según el archivo. El proyecto tiene 50 tests automatizados que
> verifican el comportamiento de todas estas piezas."

---

## 11. Cómo correr y testear

```bash
# instalar dependencias
pip install -r requirements.txt

# correr la aplicación
python run.py
# abrir http://127.0.0.1:5000/

# correr los tests
python -m pytest tests/ -v

# correr un solo grupo de tests
python -m pytest tests/test_patterns.py -v
```
