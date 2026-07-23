# Detector de Baches

Aplicación web para detectar baches y grietas en calles de Puno / Juliaca usando visión por computadora. Proyecto final del curso de Programación Orientada a Objetos (UNAP).

## Características

- Detección en imagen, video y cámara en vivo
- Modelo YOLOv11m entrenado con RDD2022 (36 mil imágenes, 6 países) sobre 2 clases: **bache** y **grieta**
- Persistencia en SQLite con GPS (extraído del EXIF o marcado en el mapa)
- Mapa interactivo con Folium y picker con Leaflet
- Dashboard con métricas del modelo y estadísticas de los registros reales
- Corpus de reentrenamiento que se llena en runtime en formato YOLO

## Requisitos

- Python 3.10+
- (Opcional) GPU con CUDA para inferencia rápida

## Instalación

```bash
git clone <repo>
cd PROYECTO_POO
python -m venv .venv
.venv\Scripts\activate         # Windows
# source .venv/bin/activate    # Linux/Mac
pip install -r requirements.txt
```

## Uso

```bash
python -m app
```

Después abrir `http://127.0.0.1:5000`.

## Rutas principales

| Ruta | Descripción |
|---|---|
| `/` | Página de inicio |
| `/imagen/` | Subir foto y detectar |
| `/video/` | Procesar video con presets de velocidad |
| `/camara/` | Foto desde la webcam del navegador |
| `/camara/vivo` | Stream MJPEG en vivo |
| `/mapa/` | Mapa Folium con todos los registros |
| `/dashboard/` | Benchmarks del modelo + análisis de registros reales |

## Estructura del proyecto

```
app/
├── config.py          # constantes, umbrales, paletas
├── __init__.py        # create_app() (Application Factory)
├── models/            # entidades y value objects
├── services/          # detector, decoradores, procesadores, repositorio
├── routes/            # blueprints Flask
├── templates/         # Jinja2 + Vue 3 (por CDN)
└── static/            # CSS, JS, imágenes generadas

scripts/
├── generate_report.py            # arma el informe DOCX
├── capture_screenshots.py        # capturas del prototipo con Playwright
├── prepare_multiclass_dataset.py # convierte RDD2022 a YOLO
└── export_corpus.py              # exporta corpus a dataset entrenable

tests/                # 102 tests (pytest)
modelo/               # pesos .pt del modelo activo + backups
```

## Patrones POO implementados

Application Factory, Singleton, Decorator, Strategy, Template Method, Factory Method, Repository (SQL y filesystem), Chain of Responsibility, Observer, Value Object, Entity, Enum + regla de negocio.

## Tests

```bash
pytest -q
```

## Modelo

El archivo `modelo/detector_baches.pt` es el modelo activo (YOLOv11m, 2 clases). Los pesos se cargan una sola vez al arrancar la app (patrón Singleton).

Para reentrenar con nuevos datos:

```bash
python scripts/prepare_multiclass_dataset.py --mode bache-grieta
yolo detect train data=dataset_bache_grieta/data.yaml model=yolo11m.pt epochs=50
```

## Licencia

Uso académico — UNAP.
