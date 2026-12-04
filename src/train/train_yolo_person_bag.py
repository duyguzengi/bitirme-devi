"""Fine-tune YOLOv11s on custom Person + Backpack + Handbag + Suitcase datasets (e.g. Roboflow)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, resolve_device


def fine_tune_yolo(
    data_yaml: Path,
    base_weights: Path = PROJECT_ROOT / "weights" / "yolo11s.pt",
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
) -> Path:
    """Fine-tune YOLOv11s and copy best weights to weights/yolo11s_person_bag_best.pt."""
    from ultralytics import YOLO

    device = resolve_device("auto")
    model = YOLO(str(base_weights) if base_weights.exists() else "yolo11s.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(PROJECT_ROOT / "runs"),
        name="yolo11s_person_bag",
        exist_ok=True,
    )

    best_src = Path(results.save_dir) / "weights" / "best.pt"
    dest = PROJECT_ROOT / "weights" / "yolo11s_person_bag_best.pt"
    if best_src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv11s on Person + Bag dataset")
    parser.add_argument("--data-yaml", required=True, help="Path to YOLO data.yaml (e.g. from Roboflow)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    out = fine_tune_yolo(Path(args.data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    print(f"Fine-tuned YOLO weights saved to: {out}")
