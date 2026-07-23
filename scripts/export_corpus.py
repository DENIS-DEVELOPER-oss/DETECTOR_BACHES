"""
Exporta el corpus a un dataset listo para entrenar con YOLO.

Layout de salida (formato Ultralytics):

    <output>/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── data.yaml

Uso:
    python scripts/export_corpus.py                    # solo revisadas → dataset_v2/
    python scripts/export_corpus.py --include-auto     # también auto-etiquetadas
    python scripts/export_corpus.py --val-ratio 0.15
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CORPUS_DIR  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=CORPUS_DIR,
                   help="Carpeta del corpus origen (default: corpus/)")
    p.add_argument("--output", type=Path, default=ROOT / "dataset_v2",
                   help="Carpeta destino (default: dataset_v2/)")
    p.add_argument("--val-ratio", type=float, default=0.2,
                   help="Fracción para validación (default: 0.2)")
    p.add_argument("--include-auto", action="store_true",
                   help="Incluir muestras auto-etiquetadas sin revisar")
    p.add_argument("--seed", type=int, default=42,
                   help="Semilla del split train/val")
    p.add_argument("--clean", action="store_true",
                   help="Borra la carpeta destino antes de exportar")
    return p.parse_args()


def load_metadata(corpus: Path) -> list[dict]:
    metadata_dir = corpus / "metadata"
    if not metadata_dir.exists():
        return []
    result = []
    for meta_file in metadata_dir.glob("*.json"):
        try:
            result.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            print(f"  [skip] {meta_file.name}: JSON inválido")
    return result


def eligible_samples(metas: list[dict], include_auto: bool) -> list[dict]:
    if include_auto:
        return [m for m in metas if m.get("review_status") != "rejected"]
    return [m for m in metas if m.get("review_status") == "reviewed"]


def make_yaml(output: Path) -> Path:
    yaml_path = output / "data.yaml"
    yaml_path.write_text(
        f"path: ./{output.name}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"names:\n"
        f"  0: pothole\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> int:
    args = parse_args()
    corpus = args.corpus
    output = args.output

    if not corpus.exists():
        print(f"[error] Corpus no existe: {corpus}")
        return 1

    if args.clean and output.exists():
        print(f"[clean] Borrando {output}")
        shutil.rmtree(output)

    for split in ("train", "valid"):
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)

    metas = load_metadata(corpus)
    print(f"[read] {len(metas)} muestras totales en el corpus")

    eligible = eligible_samples(metas, args.include_auto)
    print(f"[filter] {len(eligible)} elegibles "
          f"({'incluye auto' if args.include_auto else 'solo reviewed'})")

    if not eligible:
        print("[warn] Nada que exportar. Revisa/apruébalas primero desde el dashboard "
              "o corre con --include-auto.")
        return 0

    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    val_size = max(1, int(len(eligible) * args.val_ratio))
    val_set = eligible[:val_size]
    train_set = eligible[val_size:]

    print(f"[split] train={len(train_set)} · valid={len(val_set)}")

    def copy_sample(meta: dict, split: str) -> None:
        sample_id = meta["sample_id"]
        src_img = corpus / "images" / f"{sample_id}.jpg"
        src_lbl = corpus / "labels" / f"{sample_id}.txt"
        if not src_img.exists() or not src_lbl.exists():
            print(f"  [skip] {sample_id}: faltan archivos")
            return
        shutil.copy2(src_img, output / split / "images" / f"{sample_id}.jpg")
        shutil.copy2(src_lbl, output / split / "labels" / f"{sample_id}.txt")

    for m in train_set:
        copy_sample(m, "train")
    for m in val_set:
        copy_sample(m, "valid")

    yaml_path = make_yaml(output)
    print(f"[done] Dataset listo en {output}")
    print(f"       {yaml_path}")
    print(f"\nPara entrenar:")
    print(f"  yolo detect train data={yaml_path} model=yolov8m.pt epochs=50")
    return 0


if __name__ == "__main__":
    sys.exit(main())
