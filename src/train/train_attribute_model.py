"""Train PedestrianAttributeCNN on real street pedestrian crops + lighting/bag augmentations."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import COCO_BAG_CLASSES, COCO_PERSON_CLASS, OUTPUT_DIR, PROJECT_ROOT, resolve_device
from src.matching.attr_classifier import (
    COLOR_CLASSES,
    DEFAULT_ATTR_WEIGHTS,
    PedestrianAttributeCNN,
    preprocess_crop_tensor,
)
from src.matching.color_analyzer import dominant_color, extract_person_regions
from src.preprocessing.color_constancy import enhance_frame
from src.tracking.person_tracker import associate_bags_to_persons


STREET_DIR = PROJECT_ROOT / "data" / "street_cameras"
COLOR_TO_IDX = {c: i for i, c in enumerate(COLOR_CLASSES)}

# Distinct BGR prototypes for realistic bag overlay augmentation
AUG_BAG_COLORS_BGR = {
    "red": (28, 30, 215),
    "blue": (205, 75, 28),
    "black": (28, 28, 32),
    "white": (232, 232, 235),
    "green": (45, 165, 45),
    "yellow": (30, 210, 225),
    "brown": (42, 78, 125),
}


def _collect_street_crops(
    video_dir: Path,
    weights_path: Path,
    max_crops_per_video: int = 35,
) -> List[Tuple[np.ndarray, int, int, int, int]]:
    """Extract real pedestrian crops from street videos using YOLOv11s."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path) if weights_path.exists() else "yolo11s.pt")
    videos = sorted([p for p in video_dir.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")])
    samples: List[Tuple[np.ndarray, int, int, int, int]] = []

    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(8, total // 20) if total > 0 else 15
        collected = 0
        idx = 0

        while cap.isOpened() and collected < max_crops_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step != 0:
                idx += 1
                continue
            idx += 1

            enh = enhance_frame(frame)
            h, w = enh.shape[:2]
            res = model.predict(enh, classes=[COCO_PERSON_CLASS] + list(COCO_BAG_CLASSES.keys()), conf=0.30, verbose=False)
            if not res or res[0].boxes is None:
                continue

            p_boxes = {}
            b_dets = []
            for k, (box, cls_id, conf_v) in enumerate(
                zip(
                    res[0].boxes.xyxy.cpu().numpy(),
                    res[0].boxes.cls.cpu().numpy().astype(int),
                    res[0].boxes.conf.cpu().numpy(),
                )
            ):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 < 24 or y2 - y1 < 55:
                    continue
                if cls_id == COCO_PERSON_CLASS:
                    p_boxes[k] = (x1, y1, x2, y2)
                elif cls_id in COCO_BAG_CLASSES:
                    b_dets.append((COCO_BAG_CLASSES[cls_id], (x1, y1, x2, y2), float(conf_v)))

            bag_map = associate_bags_to_persons(p_boxes, b_dets)
            for pid, (px1, py1, px2, py2) in p_boxes.items():
                crop = enh[py1:py2, px1:px2].copy()
                regs = extract_person_regions(crop)
                u_col, _ = dominant_color(regs["upper"])
                l_col, _ = dominant_color(regs["lower"])
                u_idx = COLOR_TO_IDX[u_col]
                l_idx = COLOR_TO_IDX[l_col]

                if pid in bag_map:
                    _, (bx1, by1, bx2, by2), _ = bag_map[pid]
                    bcrop = enh[by1:by2, bx1:bx2]
                    b_col, _ = dominant_color(bcrop)
                    samples.append((crop, u_idx, l_idx, 1, COLOR_TO_IDX[b_col]))
                else:
                    samples.append((crop, u_idx, l_idx, 0, u_idx))
                collected += 1
                if collected >= max_crops_per_video:
                    break
        cap.release()
    return samples


def _augment_samples(
    raw_samples: List[Tuple[np.ndarray, int, int, int, int]],
    seed: int = 42,
) -> List[Tuple[np.ndarray, int, int, int, int]]:
    """Expand street crops with lighting, flip, and realistic bag-color augmentations."""
    rng = random.Random(seed)
    augmented: List[Tuple[np.ndarray, int, int, int, int]] = list(raw_samples)

    for crop, u_idx, l_idx, has_bag, b_idx in raw_samples:
        # 1) Horizontal flip + slight brightness jitter
        flipped = cv2.flip(crop, 1)
        alpha = rng.uniform(0.85, 1.15)
        jittered = np.clip(flipped.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        augmented.append((jittered, u_idx, l_idx, has_bag, b_idx))

        # 2) Synthesize carried backpack sample on real pedestrian crop for balanced bag training
        if has_bag == 0:
            bag_name = rng.choice(list(AUG_BAG_COLORS_BGR.keys()))
            bgr = AUG_BAG_COLORS_BGR[bag_name]
            with_bag = crop.copy()
            ch, cw = with_bag.shape[:2]
            bx1, bx2 = int(cw * 0.08), int(cw * 0.46)
            by1, by2 = int(ch * 0.24), int(ch * 0.54)
            cv2.rectangle(with_bag, (bx1, by1), (bx2, by2), bgr, -1)
            cv2.rectangle(with_bag, (bx1, by1), (bx2, by2), (25, 25, 25), 1)
            augmented.append((with_bag, u_idx, l_idx, 1, COLOR_TO_IDX[bag_name]))

    rng.shuffle(augmented)
    return augmented


def train_model(epochs: int = 25, batch_size: int = 32, lr: float = 1e-3) -> dict:
    device = resolve_device("auto")
    yolo_s = PROJECT_ROOT / "weights" / "yolo11s.pt"
    if not yolo_s.exists():
        from ultralytics import YOLO

        # Download yolo11s.pt directly into weights/
        yolo_s.parent.mkdir(parents=True, exist_ok=True)
        m = YOLO("yolo11s.pt")
        src_p = Path(m.ckpt_path)
        if src_p.exists():
            yolo_s.write_bytes(src_p.read_bytes())

    print(f"Extracting real street pedestrian crops from {STREET_DIR} using {yolo_s.name}...")
    raw_samples = _collect_street_crops(STREET_DIR, yolo_s, max_crops_per_video=40)
    if len(raw_samples) < 20:
        raise RuntimeError(f"Not enough pedestrian crops extracted ({len(raw_samples)}).")

    all_samples = _augment_samples(raw_samples)
    xs = torch.stack([preprocess_crop_tensor(s[0]) for s in all_samples])
    ys_u = torch.tensor([s[1] for s in all_samples], dtype=torch.long)
    ys_l = torch.tensor([s[2] for s in all_samples], dtype=torch.long)
    ys_bp = torch.tensor([s[3] for s in all_samples], dtype=torch.float32)
    ys_bc = torch.tensor([s[4] for s in all_samples], dtype=torch.long)

    n_total = len(all_samples)
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val

    train_ds = TensorDataset(xs[:n_train], ys_u[:n_train], ys_l[:n_train], ys_bp[:n_train], ys_bc[:n_train])
    val_ds = TensorDataset(xs[n_train:], ys_u[n_train:], ys_l[n_train:], ys_bp[n_train:], ys_bc[n_train:])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PedestrianAttributeCNN(num_colors=len(COLOR_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    best_val_acc = -1.0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, bu, bl, bbp, bbc in train_loader:
            bx, bu, bl, bbp, bbc = bx.to(device), bu.to(device), bl.to(device), bbp.to(device), bbc.to(device)
            opt.zero_grad()
            pu, pl, pbp, pbc = model(bx)
            loss = ce(pu, bu) + ce(pl, bl) + bce(pbp, bbp) + 0.8 * ce(pbc, bbc)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * bx.size(0)
        sched.step()

        model.eval()
        val_loss = 0.0
        u_ok = l_ok = bp_ok = bc_ok = 0
        with torch.no_grad():
            for bx, bu, bl, bbp, bbc in val_loader:
                bx, bu, bl, bbp, bbc = bx.to(device), bu.to(device), bl.to(device), bbp.to(device), bbc.to(device)
                pu, pl, pbp, pbc = model(bx)
                loss = ce(pu, bu) + ce(pl, bl) + bce(pbp, bbp) + 0.8 * ce(pbc, bbc)
                val_loss += float(loss.item()) * bx.size(0)
                u_ok += int((pu.argmax(dim=-1) == bu).sum().item())
                l_ok += int((pl.argmax(dim=-1) == bl).sum().item())
                bp_ok += int(((torch.sigmoid(pbp) >= 0.5).float() == bbp).sum().item())
                bc_ok += int((pbc.argmax(dim=-1) == bbc).sum().item())

        u_acc = u_ok / n_val
        l_acc = l_ok / n_val
        bp_acc = bp_ok / n_val
        bc_acc = bc_ok / n_val
        mean_acc = (u_acc + l_acc + bp_acc + bc_acc) / 4.0

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss / n_train, 4),
                "val_loss": round(val_loss / n_val, 4),
                "upper_acc": round(u_acc, 4),
                "lower_acc": round(l_acc, 4),
                "bag_present_acc": round(bp_acc, 4),
                "bag_color_acc": round(bc_acc, 4),
            }
        )

        if mean_acc > best_val_acc:
            best_val_acc = mean_acc
            DEFAULT_ATTR_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "color_classes": COLOR_CLASSES}, str(DEFAULT_ATTR_WEIGHTS))

    report = {
        "device": device,
        "detector_weights": str(yolo_s),
        "raw_street_crops": len(raw_samples),
        "augmented_total_samples": n_total,
        "train_samples": n_train,
        "val_samples": n_val,
        "epochs": epochs,
        "best_mean_val_acc": round(best_val_acc, 4),
        "final_epoch": history[-1],
        "weights_saved": str(DEFAULT_ATTR_WEIGHTS),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = train_model()
    print(json.dumps(res, indent=2))
