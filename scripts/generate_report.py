"""Genera el informe de avances en formato Word (.docx) para UNAP."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# V2 (nuevo): YOLOv11m con 2 clases (bache + grieta) sobre RDD2022 + Kaggle
OUTPUTS_DIR = ROOT / "runs" / "detect" / "outputs" / "yolo11m_bache_grieta-2"
# V1 (antiguo, se mantiene para la sección comparativa)
OUTPUTS_DIR_V1 = ROOT / "outputs" / "yolov8m_pothole"
SCREENSHOTS_DIR = ROOT / "docs" / "screenshots"


# ---------- Helpers ----------

def set_cell_border(cell, color="000000", sz="4"):
    """Aplica un borde fino y negro a una celda de tabla."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), sz)
        border.set(qn("w:color"), color)
        tcBorders.append(border)
    tcPr.append(tcBorders)


def add_heading(doc, text, level=1, number=""):
    """Encabezado numerado con color negro y tamaño coherente."""
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(6)
    run = h.add_run(f"{number}. {text}" if number else text)
    run.bold = True
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.font.size = Pt(16 if level == 1 else 13)


def add_paragraph(doc, text, justify=True):
    p = doc.add_paragraph()
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(1.0)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    run.font.size = Pt(11)


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)
    if not p.runs:
        run = p.add_run(text)
        run.font.size = Pt(11)
    else:
        p.runs[0].text = text


def add_numbered(doc, text):
    p = doc.add_paragraph(style="List Number")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text) if not p.runs else p.runs[0]
    if not p.runs:
        run.font.size = Pt(11)
    else:
        p.runs[0].text = text
        for r in p.runs:
            r.font.size = Pt(11)


def add_figure(doc, image_path, caption, description, width_cm=13.5):
    """Inserta imagen centrada + pie de figura en negrita + descripción justificada."""
    if image_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(image_path), width=Cm(width_cm))
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(
            f"[ Captura pendiente: {image_path.name} ]"
        )
        run.italic = True
        run.font.color.rgb = RGBColor(0xB8, 0x22, 0x2F)
        run.font.size = Pt(10)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(4)
    cap_run = cap.add_run(caption)
    cap_run.bold = True
    cap_run.font.size = Pt(10)

    desc = doc.add_paragraph()
    desc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    desc.paragraph_format.space_after = Pt(12)
    desc_run = desc.add_run(description)
    desc_run.font.size = Pt(10)
    desc_run.italic = True


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for i, text in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(10)
        # Sombrear cabecera
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "DDDDDD")
        tcPr.append(shd)
        set_cell_border(cell)

    for row_data in rows:
        row = table.add_row()
        for i, text in enumerate(row_data):
            cell = row.cells[i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(text)
            run.font.size = Pt(10)
            set_cell_border(cell)


def add_horizontal_line(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "12")
    bottom.set(qn("w:color"), "000000")
    pBdr.append(bottom)
    pPr.append(pBdr)


# ---------- Cover page ----------

def build_cover(doc):
    """Carátula al estilo UNAP, replicando la estructura del informe de referencia."""
    uni = doc.add_paragraph()
    uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = uni.add_run("Universidad Nacional del Altiplano")
    run.bold = True
    run.font.size = Pt(18)

    fac = doc.add_paragraph()
    fac.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fac.add_run("Facultad de Ingeniería Estadística e Informática")
    run.font.size = Pt(13)

    doc.add_paragraph()
    add_horizontal_line(doc)
    doc.add_paragraph()

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "Detector de Baches en Vías Urbanas de Puno y Juliaca\n"
        "mediante Visión por Computador con YOLOv8"
    )
    run.bold = True
    run.font.size = Pt(20)

    doc.add_paragraph()
    add_horizontal_line(doc)
    for _ in range(3):
        doc.add_paragraph()

    # Bloques de información
    blocks = [
        ("Curso:",       "Programación Orientada a Objetos"),
        ("Integrante:",  "Aguilar Ramírez, Johan Denis"),
        ("Docente:",     "Ing. Zanabria Gálvez, Aldo Hernán"),
    ]
    for label, value in blocks:
        l = doc.add_paragraph()
        l.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = l.add_run(label)
        run.bold = True
        run.font.size = Pt(13)

        v = doc.add_paragraph()
        v.alignment = WD_ALIGN_PARAGRAPH.CENTER
        v.paragraph_format.space_after = Pt(12)
        run = v.add_run(value)
        run.font.size = Pt(12)

    for _ in range(3):
        doc.add_paragraph()

    fecha = doc.add_paragraph()
    fecha.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fecha.add_run("Puno, Perú               27 de mayo de 2026")
    run.font.size = Pt(12)

    doc.add_page_break()


# ---------- Build ----------

def build_report() -> Path:
    doc = Document()

    # Margen estándar
    for section in doc.sections:
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)

    build_cover(doc)

    # ============================
    # 1. PLANTEAMIENTO DEL PROBLEMA
    # ============================
    add_heading(doc, "Planteamiento del Problema", 1, "1")
    add_paragraph(doc,
        "Las ciudades de Puno y Juliaca, ubicadas en el altiplano peruano, "
        "concentran un parque automotor en crecimiento sostenido y una red vial "
        "urbana cuya conservación no avanza al mismo ritmo que su uso. El "
        "deterioro continuo del pavimento se manifiesta principalmente en la "
        "aparición de baches, que constituyen una de las causas más frecuentes "
        "de accidentes de tránsito, daños mecánicos al parque automotor y "
        "demoras en el transporte público.")
    add_paragraph(doc,
        "Las municipalidades no disponen de un mecanismo sistemático para "
        "inventariar y georreferenciar los baches presentes en sus vías. La "
        "información se recoge de manera reactiva, en su mayoría por quejas "
        "ciudadanas, lo que limita la planificación del mantenimiento vial y "
        "la asignación eficiente de recursos públicos [4][5].")
    add_paragraph(doc,
        "Frente a este contexto, surge la oportunidad de aplicar técnicas de "
        "visión por computador, en particular la familia de modelos YOLO [1][2], "
        "para automatizar la identificación de baches a partir de imágenes "
        "capturadas con teléfonos móviles o cámaras instaladas en vehículos. "
        "La aplicación de Programación Orientada a Objetos permite estructurar "
        "esta solución de manera mantenible, extensible y verificable mediante "
        "los patrones clásicos de diseño [7][8].")

    add_heading(doc, "Pregunta de Investigación", 2, "1.1")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.right_indent = Cm(1.0)
    run = p.add_run(
        "¿Cómo puede un sistema basado en YOLOv8 y estructurado bajo "
        "patrones de Programación Orientada a Objetos mejorar el inventariado "
        "automático de baches en las vías urbanas de Puno y Juliaca, "
        "facilitando su georreferenciación y la posterior gestión municipal "
        "del mantenimiento vial?"
    )
    run.italic = True
    run.font.size = Pt(11)

    # ============================
    # 2. OBJETIVOS
    # ============================
    add_heading(doc, "Objetivos", 1, "2")

    add_heading(doc, "Objetivo General", 2, "2.1")
    add_paragraph(doc,
        "Desarrollar un sistema de detección automática de baches en vías "
        "urbanas de Puno y Juliaca, basado en el modelo YOLOv8 y estructurado "
        "bajo los principios y patrones de la Programación Orientada a Objetos, "
        "que permita procesar fotografías y video con georreferenciación de los "
        "registros detectados.")

    add_heading(doc, "Objetivos Específicos", 2, "2.2")
    objetivos = [
        "Entrenar un modelo YOLOv8 sobre un dataset etiquetado de baches en "
        "formato YOLO, alcanzando métricas de precisión adecuadas para "
        "condiciones reales de carretera.",

        "Diseñar e implementar la arquitectura de la aplicación aplicando al "
        "menos trece patrones de diseño POO (Application Factory, Singleton, Decorator, Strategy, "
        "Template Method, Factory Method, Value Object, Entity, "
        "Repository sobre SQL y sobre filesystem, Chain of Responsibility, "
        "Observer y Enum con regla de negocio).",

        "Construir una aplicación web Flask con cinco modos de procesamiento "
        "(imagen, foto de cámara, video, stream en vivo y mapa) que exponga "
        "el modelo entrenado a través de una interfaz accesible.",

        "Persistir cada detección con sus metadatos (coordenadas GPS, severidad "
        "y fecha) en una base de datos local, y visualizarlas sobre un mapa "
        "interactivo de la ciudad.",

        "Cubrir las clases del dominio con pruebas unitarias automatizadas "
        "(pytest) que validen los patrones de diseño aplicados.",
    ]
    for obj in objetivos:
        p = doc.add_paragraph(style="List Number")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(obj)
        run.font.size = Pt(11)

    # ============================
    # 3. TECNOLOGÍA USADA
    # ============================
    add_heading(doc, "Tecnología Usada", 1, "3")
    add_paragraph(doc,
        "El sistema se construye sobre un conjunto de bibliotecas de código "
        "abierto del ecosistema Python, seleccionadas por su madurez, "
        "documentación y amplia adopción en proyectos de visión por computador.")

    add_heading(doc, "Lenguaje y Entorno", 2, "3.1")
    add_paragraph(doc,
        "Python 3.10+ como lenguaje principal, por su extensa colección de "
        "bibliotecas científicas. Flask [9] como microframework para la capa "
        "web, elegido por su simplicidad y por el patrón Application Factory "
        "que permite crear instancias separadas para producción y pruebas.")

    add_heading(doc, "Visión por Computador", 2, "3.2")
    add_paragraph(doc,
        "Ultralytics YOLOv11m [1] como modelo activo, construido sobre "
        "PyTorch. Se aprovechan los pesos preentrenados del dataset COCO y se "
        "realiza fine-tuning sobre el dataset combinado descrito en [3][5]. "
        "La arquitectura YOLO [2] fue elegida por su velocidad y por permitir "
        "inferencia en tiempo real (35 ms/imagen en GPU). Se mantiene un "
        "modelo V1 (YOLOv8m) como baseline comparativo.")

    add_heading(doc, "Procesamiento de Imagen y Video", 2, "3.3")
    add_paragraph(doc,
        "OpenCV [10] para la decodificación de imágenes y video, el dibujo "
        "de bounding boxes y la captura de cuadros desde dispositivos físicos. "
        "Pillow para la lectura de metadatos EXIF, en particular las "
        "coordenadas GPS embebidas por las cámaras de teléfonos móviles. "
        "imageio-ffmpeg para la recodificación de videos al formato H.264 "
        "reproducible directamente desde el navegador.")

    add_heading(doc, "Persistencia y Geolocalización", 2, "3.4")
    add_paragraph(doc,
        "SQLite como motor de base de datos embebido, accedido a través de "
        "una clase PotholeRepository que implementa el patrón Repository [8] "
        "para aislar al resto de la aplicación del SQL concreto. Las "
        "coordenadas GPS se modelan como un Value Object inmutable "
        "(GpsLocation) con validación en su construcción. Se soportan tres "
        "fuentes de GPS: metadata EXIF de la foto, selección manual del "
        "usuario en un mapa embebido, y la Geolocation API del navegador "
        "cuando se captura desde la cámara del cliente.")

    add_heading(doc, "Visualización Geoespacial", 2, "3.5")
    add_paragraph(doc,
        "Folium, wrapper de Python sobre Leaflet.js, para generar el mapa "
        "interactivo principal. Permite mostrar los baches detectados como "
        "marcadores agrupados por severidad, con popups que incluyen "
        "miniatura, fecha y nivel de confianza del modelo. Adicionalmente, "
        "Leaflet.js se usa directamente en las páginas de imagen y video "
        "como picker interactivo: el usuario puede corregir a mano el punto "
        "cuando el EXIF cae en ubicaciones incoherentes (dentro del lago, "
        "en áreas residenciales) haciendo click sobre el mapa.")

    add_heading(doc, "Capa Frontend Reactiva", 2, "3.6")
    add_paragraph(doc,
        "Vue 3 [11] cargado desde CDN (sin build tools) para las páginas de "
        "mayor interactividad: home, procesamiento de imagen y dashboard. "
        "Convive con templates Jinja2 en el resto de la aplicación. Chart.js "
        "para los gráficos del dashboard. Los efectos de scroll-reveal, "
        "ripple en botones y notificaciones toast son implementaciones "
        "propias con IntersectionObserver y vanilla JavaScript.")

    # ============================
    # 4. DESARROLLO DEL MODELO
    # ============================
    add_heading(doc, "Desarrollo del Modelo", 1, "4")
    add_paragraph(doc,
        "El entrenamiento del modelo se realizó en dos iteraciones sobre una "
        "GPU NVIDIA RTX 4060 Laptop (8.59 GB VRAM). La primera iteración "
        "(V1) utilizó un dataset acotado de una sola clase y sirvió como "
        "prueba de concepto. La segunda iteración (V2) escaló a un dataset "
        "multi-nacional con dos clases balanceadas, siguiendo la metodología "
        "de fine-tuning propuesta por [6].")

    add_heading(doc, "Dataset", 2, "4.1")
    add_paragraph(doc,
        "El dataset final combina el conjunto original de Kaggle [5][6] "
        "(1977 imágenes de baches) con el conjunto RDD2022 [3][4] "
        "(Road Damage Detection 2022), formado por 35 000+ imágenes "
        "provenientes de seis países: Japón, India, República Checa, "
        "Noruega y China (motorbike POV). El total unificado suma "
        "36 063 imágenes válidas con anotaciones en formato YOLO.")
    add_paragraph(doc,
        "Se colapsaron las tres clases de grieta del estándar RDD2022 "
        "(D00 grieta longitudinal, D10 transversal, D20 tipo cocodrilo) "
        "en una única clase crack (grieta), mientras que D40 y pothole "
        "originales se unificaron como bache. El resultado son dos "
        "clases: 19 983 cajas de bache (22.4%) y 69 202 cajas de grieta "
        "(77.6%). El dataset se dividió en 30 654 imágenes de "
        "entrenamiento y 5 409 de validación con estratificación por país.")

    add_heading(doc, "Entrenamiento", 2, "4.2")
    add_paragraph(doc,
        "Se eligió la variante yolo11m (YOLOv11 medium) por combinar la "
        "arquitectura más reciente de Ultralytics con un tamaño compatible "
        "con la VRAM disponible. El entrenamiento se configuró por 50 épocas "
        "con tamaño de imagen 640×640 píxeles, batch size de 4 (ajustado a "
        "la memoria disponible de la GPU tras un intento inicial fallido "
        "con batch=8 por out-of-memory), learning rate coseno y early "
        "stopping con patience de 15 épocas. Se activó cache en disco para "
        "las imágenes de entrenamiento.")

    add_heading(doc, "Resultados", 2, "4.3")
    add_paragraph(doc, "Métricas finales del modelo V2 sobre validación (5032 imágenes, 12 602 instancias):")
    add_table(
        doc,
        headers=["Clase", "Precision", "Recall", "mAP50", "mAP50-95"],
        rows=[
            ["bache (pothole)",  "0.744", "0.668", "0.738", "0.427"],
            ["grieta (crack)",   "0.755", "0.629", "0.722", "0.422"],
            ["promedio (all)",   "0.749", "0.648", "0.730", "0.425"],
        ],
    )
    doc.add_paragraph()

    add_heading(doc, "Comparativa V1 vs V2", 3, "4.3.1")
    add_paragraph(doc,
        "Aunque la mAP50 global del modelo V2 (0.730) parece inferior a la "
        "del modelo V1 (0.811), la comparación no es directa: son problemas "
        "de complejidad distinta. El modelo V2 clasifica en dos clases "
        "sobre un dataset 18 veces más grande y geográficamente diverso, "
        "lo cual constituye una tarea significativamente más difícil.")
    add_table(
        doc,
        headers=["Aspecto", "V1 (baseline)", "V2 (nuevo)"],
        rows=[
            ["Arquitectura",     "YOLOv8m",              "YOLOv11m"],
            ["Clases",           "1 (solo pothole)",     "2 (bache + grieta)"],
            ["Dataset",          "1 977 imágenes",       "36 063 imágenes"],
            ["Países",           "1 (Kaggle genérico)",  "6 (Japan, India, Czech, Norway, China, Peru)"],
            ["mAP50 pothole",    "0.811",                "0.738"],
            ["mAP50 all",        "0.811",                "0.730"],
            ["Utilidad",         "solo detecta baches",  "detecta baches Y grietas"],
        ],
    )
    doc.add_paragraph()
    add_paragraph(doc,
        "El modelo V2 aporta valor real a la aplicación: distingue entre "
        "baches (que requieren reparación con parche) y grietas (que "
        "requieren sellado). Esta distinción es clave para que la "
        "municipalidad priorice el tipo de intervención correspondiente.")

    add_figure(
        doc,
        OUTPUTS_DIR / "results.png",
        "Figura 1. Curvas de pérdida y métricas durante el entrenamiento V2.",
        "Evolución de las tres pérdidas (box, cls, dfl) y las métricas "
        "(Precision, Recall, mAP50 y mAP50-95) a lo largo de las 50 épocas. "
        "Nótese la caída inicial en las primeras 3 épocas correspondiente al "
        "warmup del learning rate, seguida de una subida monotónica hasta la "
        "convergencia.",
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "confusion_matrix.png",
        "Figura 2. Matriz de confusión sobre el conjunto de validación.",
        "La diagonal concentra la mayoría de las predicciones, indicando que "
        "el modelo distingue correctamente entre las clases bache y grieta. "
        "Los valores fuera de la diagonal identifican los casos ambiguos "
        "donde una grieta profunda podría confundirse con un bache pequeño.",
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "BoxPR_curve.png",
        "Figura 3. Curva Precision-Recall del modelo final.",
        "Relación entre precisión y recall a distintos umbrales de confianza "
        "para cada clase. El área bajo la curva equivale a la métrica mAP50 "
        "reportada. Cuanto más cerca de la esquina superior derecha, mejor "
        "es el modelo.",
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "val_batch0_pred.jpg",
        "Figura 4. Predicciones del modelo sobre un batch de validación.",
        "Ejemplos reales de detecciones generadas por el modelo entrenado. "
        "Cada caja marca un bache identificado junto con su nivel de "
        "confianza. Estas imágenes confirman visualmente que el modelo "
        "aprendió a localizar los baches en imágenes que no formaron parte "
        "del entrenamiento.",
    )

    # ============================
    # 5. PROTOTIPO
    # ============================
    add_heading(doc, "Prototipo", 1, "5")
    add_paragraph(doc,
        "La aplicación Flask expone cinco modos de procesamiento integrados "
        "bajo una misma interfaz. Se diseñó una paleta cívica inspirada en "
        "la señalización vial: crema, rojo señalética, navy y mostaza.")

    add_heading(doc, "Arquitectura y Patrones POO", 2, "5.1")
    add_paragraph(doc,
        "La arquitectura se organiza en tres capas (dominio, servicios y "
        "rutas HTTP) y aplica trece patrones de diseño que cubren los tres "
        "tipos clásicos del catálogo Gang of Four [7], complementados con "
        "patrones tácticos del Domain-Driven Design.")
    add_table(
        doc,
        headers=["Patrón", "Implementación", "Justificación"],
        rows=[
            ["Application Factory",    "create_app() en app/__init__.py", "Instanciar la app Flask con inyección de dependencias por request."],
            ["Singleton",              "PotholeDetector",             "Cargar el modelo .pt una sola vez por proceso."],
            ["Decorator",              "Cached / Logging / Metrics",  "Agregar caché, logs o métricas sin tocar el detector."],
            ["Strategy",               "BoxRenderer (3 estilos)",     "Intercambiar estilo de dibujado de cajas."],
            ["Template Method",        "BaseProcessor (ABC)",         "Compartir flujo entre imagen, video y cámara."],
            ["Factory Method",         "ProcessorFactory",            "Elegir el procesador según la extensión del archivo."],
            ["Value Object",           "BoundingBox, GpsLocation",    "Inmutables, igualdad por valor, validación al construir."],
            ["Entity",                 "PotholeRecord",               "Igualdad por identidad (id asignado por SQLite)."],
            ["Repository (SQL)",       "PotholeRepository",           "Ocultar el SQL detrás de una interfaz del dominio."],
            ["Repository (filesystem)","TrainingCorpus",              "Persistir imágenes + labels YOLO para reentrenamiento."],
            ["Chain of Responsibility","ImageValidator (Size, Bright, Blur)", "Validar calidad de imagen antes de inferir."],
            ["Observer",               "PotholeEventBus + 3 Subscribers","Notificar detecciones a listeners desacoplados (log, alerta, feed)."],
            ["Enum + regla de negocio","Severity.from_multiclass",    "Centralizar la heurística ponderada de severidad."],
        ],
    )
    doc.add_paragraph()

    add_heading(doc, "Interfaz", 2, "5.2")
    add_paragraph(doc,
        "A continuación se muestran las seis vistas principales del "
        "prototipo, capturadas sobre la base de datos de registros reales "
        "generada por el uso propio de la aplicación (subida de imágenes, "
        "procesamiento de videos y captura desde la cámara del navegador).")

    add_figure(
        doc,
        SCREENSHOTS_DIR / "01-home.png",
        "Figura 5. Página principal del sistema.",
        "Pantalla de inicio con cinco tarjetas, cada una identificada por un "
        "color distinto, que dan acceso a los modos de procesamiento. En la "
        "cabecera se muestra el contador en tiempo real de baches "
        "registrados en la base de datos y el dispositivo donde corre el "
        "modelo (GPU o CPU).",
    )

    add_figure(
        doc,
        SCREENSHOTS_DIR / "02-image-result.png",
        "Figura 6. Procesamiento de una imagen con GPS extraído del EXIF.",
        "Al subir una fotografía tomada con teléfono móvil, el sistema lee "
        "el EXIF y extrae las coordenadas GPS cuando están disponibles. "
        "Posteriormente clasifica la severidad (leve, moderado, grave) a "
        "partir del área cubierta por baches respecto al área total de la "
        "imagen, y persiste el registro en la base de datos para que aparezca "
        "en el mapa.",
    )

    add_figure(
        doc,
        SCREENSHOTS_DIR / "03-map.png",
        "Figura 7. Mapa interactivo de baches detectados.",
        "Vista Folium con todos los baches geolocalizados sobre el mapa de "
        "Puno y Juliaca. Los marcadores se agrupan en capas por severidad "
        "(azul leve, ámbar moderado, rojo grave) que el usuario puede "
        "alternar. Cada popup muestra la miniatura de la foto, la fecha de "
        "captura y la confianza del modelo.",
    )

    add_figure(
        doc,
        SCREENSHOTS_DIR / "04-video.png",
        "Figura 8. Procesamiento de video con modo rápido.",
        "El usuario elige entre tres modos de velocidad (Calidad, Rápido o "
        "Turbo) que controlan cada cuántos frames se ejecuta el modelo y a "
        "qué resolución. El modo Turbo es hasta cuatro veces más rápido "
        "reusando la última detección en los frames intermedios, lo cual "
        "resulta visualmente imperceptible en grabaciones de cámara vehicular.",
    )

    add_figure(
        doc,
        SCREENSHOTS_DIR / "05-live.png",
        "Figura 9. Stream MJPEG en vivo desde la webcam.",
        "Detección en tiempo real procesada en el servidor. El navegador "
        "recibe los cuadros anotados mediante el protocolo "
        "multipart/x-mixed-replace y los muestra como un stream continuo. "
        "Útil para demostraciones y para validar el detector con escenas en "
        "movimiento.",
    )

    add_figure(
        doc,
        SCREENSHOTS_DIR / "06-dashboard.png",
        "Figura 10. Dashboard con benchmarks y análisis de registros reales.",
        "Panel de control con métricas del modelo (Precision, Recall, mAP50, "
        "mAP50-95), curvas de entrenamiento por época, curvas de pérdida "
        "(box, cls, dfl), matriz de confusión y curva Precision-Recall "
        "generadas durante el training. También incluye análisis de los "
        "registros reales almacenados en la base de datos: distribución de "
        "confianza, crecimiento acumulado, tabla comparativa V1 vs V2 y "
        "métricas desglosadas por clase.",
    )

    add_heading(doc, "Funcionalidades avanzadas del prototipo", 2, "5.3")
    add_paragraph(doc,
        "El prototipo incorpora cinco características que lo diferencian de "
        "una demo académica típica y lo acercan a un sistema utilizable en "
        "campo por operarios municipales:")

    add_paragraph(doc,
        "1) Test-Time Augmentation (TTA): checkbox opcional en la ruta de "
        "imagen que activa inferencia a tres escalas más flip horizontal. "
        "Aporta entre 2 y 4 por ciento de mAP adicional a costa de "
        "aproximadamente tres veces el tiempo de inferencia por foto.")

    add_paragraph(doc,
        "2) Picker de ubicación en mapa: las rutas de imagen y video "
        "embeben un mapa interactivo Leaflet donde el usuario puede "
        "corregir manualmente la ubicación del bache. Resuelve el problema "
        "real de fotos con EXIF cuyo GPS cae en el lago Titicaca o dentro "
        "de casas. El backend prioriza la ubicación manual sobre la "
        "extraída del EXIF.")

    add_paragraph(doc,
        "3) Geolocation API en cámara y stream en vivo: al activar la "
        "cámara del navegador se solicita también permiso de ubicación. "
        "Un widget muestra en tiempo real las coordenadas actuales con "
        "precisión estimada. Al capturar una foto, las coordenadas se "
        "envían junto con el blob y el backend guarda el PotholeRecord "
        "georreferenciado automáticamente.")

    add_paragraph(doc,
        "4) Modos de velocidad para video: tres presets (Calidad, Rápido, "
        "Turbo) que combinan frame stride e imgsz para acelerar hasta "
        "cuatro veces el procesamiento sin pérdida visual apreciable. "
        "Además, el video puede opcionalmente ser registrado en el mapa "
        "como un tramo inspeccionado con una única entrada agregada.")

    add_paragraph(doc,
        "5) Corpus de reentrenamiento: cada imagen procesada con "
        "detecciones se guarda automáticamente en formato YOLO (imagen "
        "original más archivo .txt con las cajas normalizadas más un "
        ".json de metadata) dentro de la carpeta corpus/. Un script "
        "auxiliar exporta el corpus a un dataset listo para reentrenar "
        "con Ultralytics YOLO. Sirve para el ciclo continuo de mejora "
        "del modelo con datos reales de campo.")

    add_heading(doc, "Estado final del proyecto y depuración del repositorio", 2, "5.4")
    add_paragraph(doc,
        "Como paso previo a la entrega se realizó una revisión exhaustiva de "
        "todos los artefactos generados durante el desarrollo y se aplicó una "
        "limpieza controlada para reducir el tamaño del repositorio sin "
        "comprometer el funcionamiento de la aplicación ni la trazabilidad "
        "de los experimentos.")

    add_paragraph(doc,
        "Se eliminaron los siguientes elementos: el dataset RDD2022 "
        "descomprimido (36 063 imágenes) que ya no era necesario porque el "
        "modelo V2 quedó entrenado y sus pesos consolidados en modelo/; los "
        "pesos duplicados del training V1 que ya se preservaban en modelo/ "
        "detector_baches_v1_pothole.pt; los modelos pre-entrenados que "
        "Ultralytics descarga automáticamente al inicio de cualquier "
        "entrenamiento (yolo11m.pt, yolov8m.pt, etc.); el run fallido "
        "abortado por CUDA out-of-memory; un archivo JavaScript huérfano "
        "de la versión previa del dashboard (dashboard.js, reemplazado por "
        "vue-dashboard.js); imágenes de ejemplo obsoletas; y los cachés "
        "regenerables de Python y pytest.")

    add_paragraph(doc,
        "Adicionalmente se corrigieron tres imports huérfanos en el código "
        "fuente (typing.Optional en video_processor.py, pathlib.Path en "
        "dashboard_routes.py e io en capture_screenshots.py) que quedaron "
        "como residuo de refactorizaciones anteriores.")

    add_paragraph(doc,
        "El resultado neto: el repositorio pasó de 146 GB a 38 GB "
        "(73 por ciento de reducción, aproximadamente 107 GB liberados), la "
        "totalidad de los 102 tests unitarios siguió pasando, la aplicación "
        "arranca sin errores con sus nueve extensiones cableadas "
        "correctamente (detector, detector_cache, detector_metrics, "
        "event_bus, feed, geo_extractor, image_validator, pothole_repo y "
        "training_corpus) y la interfaz gráfica se verificó regenerando "
        "las seis capturas del prototipo con Playwright.")

    add_paragraph(doc,
        "Se preservaron deliberadamente: los tres archivos .pt en modelo/ "
        "(activo, V1 baseline y V2 archive), el training exitoso V2 "
        "completo con sus curvas y matriz de confusión (fuente de verdad "
        "del benchmark del dashboard), el dataset original single-class "
        "de V1 en dataset/ (para permitir reproducir la baseline), la "
        "base de datos con los registros reales, el corpus de reentrenamiento "
        "y todas las capturas del informe. El detalle completo de items "
        "borrados y preservados queda documentado en docs/CLEANUP_REPORT.md.")

    # ============================
    # 6. APLICACIONES
    # ============================
    add_heading(doc, "Aplicaciones", 1, "6")
    add_paragraph(doc,
        "El sistema desarrollado encuentra aplicación en múltiples contextos "
        "de la gestión urbana y del transporte:")

    add_heading(doc, "Gestión Municipal de Mantenimiento Vial", 2, "6.1")
    add_paragraph(doc,
        "Las municipalidades de Puno y Juliaca pueden adoptar la herramienta "
        "para construir un inventario geolocalizado de baches sin necesidad "
        "de patrullaje físico. La severidad calculada automáticamente "
        "permite priorizar intervenciones, mientras que el historial "
        "almacenado en la base de datos sirve como insumo para indicadores "
        "de gestión.")

    add_heading(doc, "Operadores de Transporte Público y Privado", 2, "6.2")
    add_paragraph(doc,
        "Empresas de transporte urbano e interprovincial pueden instalar "
        "cámaras frontales en sus unidades y procesar las grabaciones "
        "diariamente para identificar puntos críticos en sus rutas, lo que "
        "permite redirigir tráfico y reducir daños mecánicos en sus flotas.")

    add_heading(doc, "Investigación y Educación", 2, "6.3")
    add_paragraph(doc,
        "El código fuente, documentado bajo principios de Programación "
        "Orientada a Objetos, sirve como caso de estudio para cursos de "
        "visión por computador y de patrones de diseño, facilitando la "
        "replicación de la metodología en otras ciudades del Perú [3].")

    add_heading(doc, "Datos Abiertos y Participación Ciudadana", 2, "6.4")
    add_paragraph(doc,
        "Los registros pueden publicarse como datos abiertos accesibles "
        "para la ciudadanía y para organizaciones de sociedad civil "
        "interesadas en monitorear el estado de la infraestructura vial. "
        "El mapa puede embeberse en sitios web municipales sin desarrollo "
        "adicional.")

    add_heading(doc, "Extensión a Otras Ciudades", 2, "6.5")
    add_paragraph(doc,
        "La arquitectura modular permite que el sistema sea reentrenado "
        "con imágenes locales de otras ciudades andinas y aplicado sin "
        "modificaciones al código de la aplicación. Solo cambia el archivo "
        "del modelo y, opcionalmente, las coordenadas por defecto del mapa.")

    # ============================
    # REFERENCIAS
    # ============================
    doc.add_page_break()
    add_heading(doc, "Referencias", 1, "")
    refs = [
        ("Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8 "
         "[Documentación técnica]. Ultralytics. ",
         "https://docs.ultralytics.com/"),

        ("Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). "
         "You Only Look Once: Unified, Real-Time Object Detection. "
         "arXiv:1506.02640. ",
         "https://arxiv.org/abs/1506.02640"),

        ("Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. "
         "(2022). RDD2022: A multi-national image dataset for automatic road "
         "damage detection. arXiv:2209.08538. ",
         "https://arxiv.org/abs/2209.08538"),

        ("Roboflow. (s.f.). Road Damage Detection Dataset [Conjunto de datos "
         "público]. ",
         "https://public.roboflow.com/object-detection/road-damage"),

        ("Andrew, M. V. D. (s.f.). Road Damage Detection [Dataset]. Kaggle. ",
         "https://www.kaggle.com/datasets/andrewmvd/road-damage-detection"),

        ("Agarwal, D. (s.f.). YOLO Pothole Detection [Notebook]. Kaggle. "
         "Referencia base para la estructura del entrenamiento y el origen "
         "del dataset utilizado. ",
         "https://www.kaggle.com/code/dollyagarwal/yolo-pothole-detection/notebook"),

        ("Gamma, E., Helm, R., Johnson, R., & Vlissides, J. (1994). Design "
         "Patterns: Elements of Reusable Object-Oriented Software. "
         "Addison-Wesley.",
         ""),

        ("Fowler, M. (2003). Patterns of Enterprise Application Architecture: "
         "Repository. ",
         "https://martinfowler.com/eaaCatalog/repository.html"),

        ("Pallets Projects. (2024). Flask Documentation. ",
         "https://flask.palletsprojects.com/"),

        ("Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of "
         "Software Tools. Documentación oficial: ",
         "https://docs.opencv.org/"),

        ("You, E. (2020). Vue.js — The Progressive JavaScript Framework. "
         "Documentación oficial: ",
         "https://vuejs.org/"),
    ]
    for i, (text, url) in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(f"[{i}] {text}")
        run.font.size = Pt(10)
        if url:
            urun = p.add_run(url)
            urun.font.size = Pt(10)
            urun.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
            urun.font.underline = True

    output = ROOT / "INFORME_AVANCES.docx"
    try:
        doc.save(output)
    except PermissionError:
        # El archivo está abierto en Word. Guardo con timestamp para no perder el trabajo.
        from datetime import datetime
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = ROOT / f"INFORME_AVANCES_{stamp}.docx"
        doc.save(output)
        print(f"[warn] INFORME_AVANCES.docx estaba bloqueado; guardado como {output.name}")
    return output


if __name__ == "__main__":
    out = build_report()
    print(f"Informe generado: {out}")
    print(f"Tamaño: {out.stat().st_size / 1024:.1f} KB")
    print("\nImágenes del modelo:")
    for name in ["results.png", "confusion_matrix.png", "BoxPR_curve.png", "val_batch0_pred.jpg"]:
        path = OUTPUTS_DIR / name
        print(f"  [{'OK' if path.exists() else 'FALTA'}] {name}")
    print("\nCapturas del prototipo:")
    for name in ["01-home.png", "02-image-result.png", "03-map.png", "04-video.png", "05-live.png"]:
        path = SCREENSHOTS_DIR / name
        print(f"  [{'OK' if path.exists() else 'PENDIENTE'}] {name}")
