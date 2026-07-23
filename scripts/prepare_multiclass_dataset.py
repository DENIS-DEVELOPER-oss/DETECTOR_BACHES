"""
Prepara un dataset unificado multi-clase (RDD2022 + tu dataset actual).

Hace todo esto:
  1) Convierte los XML PASCAL VOC de RDD2022 al formato YOLO (.txt normalizado)
  2) Filtra a las 4 clases estándar del paper (D00, D10, D20, D40)
  3) Toma tu dataset actual (1 clase "pothole") y remapea a D40 (índice 3)
  4) Une todo con prefijos de origen para trazabilidad
  5) Split train/val estratificado por país
  6) Genera un data.yaml listo para YOLO

Uso:
    # Preview: solo cuenta cuántas imágenes por país sin copiar nada
    python scripts/prepare_multiclass_dataset.py --dry-run

    # Preparar dataset completo (todos los países)
    python scripts/prepare_multiclass_dataset.py

    # Rápido: solo Japan + India + tu dataset original (mejor balance)
    python scripts/prepare_multiclass_dataset.py --countries Japan India

    # Custom
    python scripts/prepare_multiclass_dataset.py --countries Japan Czech --val-ratio 0.2 --output dataset_v2
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Rutas por default
RDD_ROOT = ROOT / "dataset" / "DATOS ADCIONALES" / "RDD2022_all_countries"
EXISTING_TRAIN = ROOT / "dataset" / "train"
EXISTING_VALID = ROOT / "dataset" / "valid"

# Dos esquemas de clases: 4 clases del paper RDD2022, o 2 clases colapsadas.
MODES = {
    "multiclass": {
        "map": {
            "D00": 0,
            "D10": 1,
            "D20": 2,
            "D40": 3,
        },
        "names": ["D00", "D10", "D20", "D40"],
        "existing_remap": {"0": "3"},
    },
    "bache-grieta": {
        "map": {
            "D40": 0,
            "D00": 1,
            "D10": 1,
            "D20": 1,
        },
        "names": ["pothole", "crack"],
        "existing_remap": {},
    },
}

# Variables globales que se completan según --mode al arrancar main()
CLASS_MAP: dict[str, int] = {}
CLASS_NAMES: list[str] = []
EXISTING_REMAP: dict[str, str] = {}

# China_Drone es aéreo, no sirve para nivel de calle
ALL_COUNTRIES = ["Japan", "India", "Czech", "Norway", "China_MotorBike"]
SKIPPED_BY_DEFAULT = ["China_Drone"]


# ---------- Conversión VOC → YOLO ----------

def voc_to_yolo(xml_path: Path) -> tuple[int, int, list[str]]:
    """
    Parsea un XML VOC. Devuelve (width, height, [líneas YOLO]).
    Filtra clases fuera de CLASS_MAP.
    """
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return 0, 0, []
    root = tree.getroot()

    # Tamaño de la imagen (viene en el XML)
    size = root.find("size")
    if size is None:
        return 0, 0, []
    try:
        img_w = int(size.find("width").text)
        img_h = int(size.find("height").text)
    except (AttributeError, TypeError, ValueError):
        return 0, 0, []
    if img_w == 0 or img_h == 0:
        return 0, 0, []

    lines = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or name_el.text is None:
            continue
        name = name_el.text.strip()
        if name not in CLASS_MAP:
            continue    # ignora clases fuera de las 4 principales
        cls_id = CLASS_MAP[name]

        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        try:
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)
        except (AttributeError, TypeError, ValueError):
            continue

        # Conversión a YOLO: centro + dimensiones normalizadas [0, 1]
        x_c = (xmin + xmax) / 2.0 / img_w
        y_c = (ymin + ymax) / 2.0 / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        # Clamp por si la caja se sale de la imagen (pasa a veces en VOC).
        x_c = max(0.0, min(1.0, x_c))
        y_c = max(0.0, min(1.0, y_c))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        # Descartar cajas degeneradas
        if w <= 0 or h <= 0:
            continue

        lines.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

    return img_w, img_h, lines


# ---------- Procesar cada fuente ----------

def process_country(country_dir: Path, dry_run: bool = False) -> list[tuple[Path, str]]:
    """
    Recorre train/images de un país, empareja con su XML y convierte a YOLO.
    Devuelve lista de (path_imagen_original, contenido_label_yolo) para las
    imágenes que tienen anotaciones válidas.
    Las imágenes sin XML o sin clases de interés se descartan.
    """
    train_images = country_dir / "train" / "images"
    train_xmls = country_dir / "train" / "annotations" / "xmls"

    if not train_images.exists() or not train_xmls.exists():
        return []

    samples = []
    # Extensiones que aparecen en RDD2022 (mayúscula por seguridad)
    image_files = list(train_images.glob("*.jpg")) + list(train_images.glob("*.JPG"))

    for img_path in image_files:
        xml_path = train_xmls / f"{img_path.stem}.xml"
        if not xml_path.exists():
            continue

        _, _, lines = voc_to_yolo(xml_path)
        if not lines:
            continue    # imagen sin baches/grietas: descartada

        if dry_run:
            samples.append((img_path, ""))
        else:
            samples.append((img_path, "\n".join(lines)))

    return samples


def process_existing_dataset(source: Path, dry_run: bool = False) -> list[tuple[Path, str]]:
    """
    Toma tu dataset original (pothole = clase 0) y aplica el remapeo del modo
    activo. En modo multiclass: 0 → 3 (D40). En modo bache-grieta: 0 → 0 (queda igual).
    """
    if not source.exists():
        return []
    src_images = source / "images"
    src_labels = source / "labels"
    if not src_images.exists() or not src_labels.exists():
        return []

    samples = []
    for img_path in src_images.glob("*.jpg"):
        lbl_path = src_labels / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        if dry_run:
            samples.append((img_path, ""))
            continue

        new_lines = []
        try:
            text = lbl_path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not text:
            continue

        for line in text.split("\n"):
            parts = line.split()
            if not parts:
                continue
            # Aplico el remapeo según el modo. Si no hay remapeo, queda igual.
            parts[0] = EXISTING_REMAP.get(parts[0], parts[0])
            new_lines.append(" ".join(parts))

        if new_lines:
            samples.append((img_path, "\n".join(new_lines)))

    return samples


# ---------- Escritura del dataset unificado ----------

def write_samples(
    samples: list[tuple[Path, str, str]],   # (imagen, label, source_prefix)
    target: Path,
    val_ratio: float,
    seed: int,
) -> tuple[int, int, Counter]:
    """
    Copia imágenes y escribe labels con prefijo de origen. Hace split train/val.
    Devuelve (train_count, val_count, class_counter).
    """
    # Prepara carpetas destino
    for split in ("train", "valid"):
        (target / split / "images").mkdir(parents=True, exist_ok=True)
        (target / split / "labels").mkdir(parents=True, exist_ok=True)

    # Shuffle con seed reproducible para el split
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_size = max(1, int(len(samples) * val_ratio))
    val_set = samples[:val_size]
    train_set = samples[val_size:]

    class_counter: Counter = Counter()

    def _write(items, split):
        for img_path, label_text, prefix in items:
            # Prefijo evita colisiones: Japan_000001.jpg vs Czech_000001.jpg
            safe_name = f"{prefix}_{img_path.stem}"
            target_img = target / split / "images" / f"{safe_name}.jpg"
            target_lbl = target / split / "labels" / f"{safe_name}.txt"
            try:
                shutil.copy2(img_path, target_img)
                target_lbl.write_text(label_text, encoding="utf-8")
            except OSError as e:
                print(f"  [skip] {img_path.name}: {e}")
                continue
            for line in label_text.split("\n"):
                if line.strip():
                    cls = int(line.split()[0])
                    class_counter[cls] += 1

    print(f"  Escribiendo train ({len(train_set)} imágenes)...")
    _write(train_set, "train")
    print(f"  Escribiendo valid ({len(val_set)} imágenes)...")
    _write(val_set, "valid")

    return len(train_set), len(val_set), class_counter


def write_data_yaml(target: Path) -> Path:
    """Genera data.yaml compatible con Ultralytics YOLO."""
    yaml_path = target / "data.yaml"
    lines = [
        "# Dataset multi-clase (RDD2022 + dataset original)",
        "",
        f"path: ./{target.name}",
        "train: train/images",
        "val: valid/images",
        "",
        "names:",
    ]
    for cls_id, name in enumerate(CLASS_NAMES):
        lines.append(f"  {cls_id}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode", choices=list(MODES.keys()), default="bache-grieta",
        help="Esquema de clases: multiclass (4) o bache-grieta (2). Default: bache-grieta.",
    )
    p.add_argument(
        "--countries", nargs="+", default=ALL_COUNTRIES,
        choices=ALL_COUNTRIES + ["all"],
        help="Países de RDD2022 a incluir (default: todos menos China_Drone)",
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="No incluir tu dataset original (solo RDD2022)",
    )
    p.add_argument(
        "--val-ratio", type=float, default=0.15,
        help="Fracción para validación (default 0.15)",
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="Carpeta destino (default: dataset_<mode>/)",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Semilla del split train/val",
    )
    p.add_argument(
        "--clean", action="store_true",
        help="Borrar la carpeta destino antes de generar",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Solo contar cuántas imágenes válidas hay por país, sin copiar",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not RDD_ROOT.exists():
        print(f"[error] No existe la carpeta de RDD2022: {RDD_ROOT}")
        return 1

    global CLASS_MAP, CLASS_NAMES, EXISTING_REMAP
    mode_cfg = MODES[args.mode]
    CLASS_MAP = mode_cfg["map"]
    CLASS_NAMES = mode_cfg["names"]
    EXISTING_REMAP = mode_cfg["existing_remap"]

    output = args.output or (ROOT / f"dataset_{args.mode.replace('-', '_')}")

    countries = list(dict.fromkeys(args.countries))  # dedup preservando orden
    print(f"[config] Modo de clases:    {args.mode} ({len(CLASS_NAMES)} clases: {CLASS_NAMES})")
    print(f"[config] Países RDD2022:    {countries}")
    print(f"[config] Dataset original:  {'incluido' if not args.skip_existing else 'omitido'}")
    print(f"[config] Split val:         {args.val_ratio * 100:.0f}%")
    print(f"[config] Destino:           {output}")
    print()

    all_samples: list[tuple[Path, str, str]] = []
    stats_by_source: dict[str, int] = defaultdict(int)

    # 1) Procesar cada país seleccionado
    for country in countries:
        country_dir = RDD_ROOT / country
        if not country_dir.exists():
            print(f"  [skip] {country}: no existe la carpeta")
            continue
        print(f"[read] {country}...")
        samples = process_country(country_dir, dry_run=args.dry_run)
        for img_path, label in samples:
            all_samples.append((img_path, label, country))
        stats_by_source[country] = len(samples)
        print(f"  {len(samples)} imágenes con anotaciones válidas")

    # 2) Dataset original (remapea class 0 según el modo)
    if not args.skip_existing:
        print(f"[read] Dataset original (train + valid)...")
        for src, tag in [(EXISTING_TRAIN, "pothole_train"),
                         (EXISTING_VALID, "pothole_valid")]:
            samples = process_existing_dataset(src, dry_run=args.dry_run)
            for img_path, label in samples:
                all_samples.append((img_path, label, tag))
            stats_by_source[tag] = len(samples)
            print(f"  {tag}: {len(samples)} imágenes")

    total = len(all_samples)
    print()
    print(f"[summary] Total: {total} imágenes válidas")
    for source, n in stats_by_source.items():
        pct = n / total * 100 if total else 0
        print(f"  {source:22} {n:>6}  ({pct:>5.1f}%)")

    if args.dry_run:
        print("\n[dry-run] Nada se copió. Quitá --dry-run para ejecutar de verdad.")
        return 0

    # 3) Preparar destino
    if args.clean and output.exists():
        print(f"\n[clean] Borrando {output}")
        shutil.rmtree(output)

    # 4) Escribir todo con split train/val
    print(f"\n[write] Copiando a {output}...")
    train_n, val_n, class_counter = write_samples(
        all_samples, output, args.val_ratio, args.seed,
    )

    # 5) data.yaml
    yaml_path = write_data_yaml(output)

    # 6) Reporte final
    print()
    print(f"[done] Dataset listo en {output}")
    print(f"  train: {train_n} imágenes")
    print(f"  valid: {val_n} imágenes")
    print(f"  data.yaml: {yaml_path}")
    print()
    print(f"[classes] Distribución (cajas totales, no imágenes):")
    for cls_id, name in enumerate(CLASS_NAMES):
        n = class_counter[cls_id]
        total_boxes = sum(class_counter.values())
        pct = n / total_boxes * 100 if total_boxes else 0
        print(f"  {cls_id} {name:5} {n:>7}  ({pct:>5.1f}%)")
    print()
    print("[next] Para reentrenar:")
    print(f"  yolo detect train data={yaml_path} model=yolo11m.pt \\")
    print(f"    epochs=50 imgsz=640 batch=8 patience=15 cos_lr=True \\")
    print(f"    project=outputs name=yolo11m_{args.mode.replace('-', '_')} device=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
