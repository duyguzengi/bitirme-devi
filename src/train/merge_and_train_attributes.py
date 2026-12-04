"""Multi-domain dataset merging & training (PA-100K + Street + Mall AVM).

Combines:
1. Optional PA-100K (real ground-truth gender, age group, and bag labels)
2. Street surveillance videos (data/street_cameras/)
3. Mall AVM videos (data/mall_cameras/, if present)

Uses domain-balanced WeightedRandomSampler and masked multi-task loss so large
datasets (PA-100K) do not overwhelm smaller domain-specific CCTV sets.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import OUTPUT_DIR, PROJECT_ROOT, resolve_device
from src.matching.attr_classifier import (
    AGE_CLASSES,
    COLOR_CLASSES,
    DEFAULT_MERGED_WEIGHTS,
    GENDER_CLASSES,
    MergedAttributeCNN,
    preprocess_crop_tensor,
)
from src.matching.color_analyzer import dominant_color, extract_person_regions
from src.train.train_attribute_model import _augment_samples, _collect_street_crops
from src.train.train_pa100k import PA100K_ATTRS, load_pa100k_mat


COLOR_TO_IDX = {c: i for i, c in enumerate(COLOR_CLASSES)}
ATTR_IDX = {name: i for i, name in enumerate(PA100K_ATTRS)}


@dataclass
class MergedSample:
    """Unified multi-domain training record with per-task supervision masks."""

    image_bgr: Optional[np.ndarray]
    image_path: Optional[Path]
    domain: str
    upper_color: int
    lower_color: int
    bag_present: float
    bag_color: int
    gender: int
    age_group: int
    has_bag_color: float
    has_demo: float


class UnifiedMergedDataset(Dataset):
    def __init__(self, samples: List[MergedSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        s = self.samples[idx]
        if s.image_bgr is not None:
            img = s.image_bgr
        elif s.image_path is not None:
            img = cv2.imread(str(s.image_path))
            if img is None:
                img = np.zeros((128, 64, 3), dtype=np.uint8)
        else:
            img = np.zeros((128, 64, 3), dtype=np.uint8)

        return (
            preprocess_crop_tensor(img),
            torch.tensor(s.upper_color, dtype=torch.long),
            torch.tensor(s.lower_color, dtype=torch.long),
            torch.tensor(s.bag_present, dtype=torch.float32),
            torch.tensor(s.bag_color, dtype=torch.long),
            torch.tensor(s.gender, dtype=torch.long),
            torch.tensor(s.age_group, dtype=torch.long),
            torch.tensor(s.has_bag_color, dtype=torch.float32),
            torch.tensor(s.has_demo, dtype=torch.float32),
        )


def _gather_video_domain(
    video_dir: Path,
    domain_name: str,
    weights_path: Path,
    max_crops_per_video: int = 35,
) -> List[MergedSample]:
    if not video_dir.exists():
        return []
    raw = _collect_street_crops(video_dir, weights_path, max_crops_per_video=max_crops_per_video)
    if not raw:
        return []
    aug = _augment_samples(raw)
    out: List[MergedSample] = []
    for crop, u_idx, l_idx, has_bag, b_idx in aug:
        out.append(
            MergedSample(
                image_bgr=crop,
                image_path=None,
                domain=domain_name,
                upper_color=u_idx,
                lower_color=l_idx,
                bag_present=float(has_bag),
                bag_color=b_idx,
                gender=0,
                age_group=1,
                has_bag_color=float(has_bag),
                has_demo=0.0,
            )
        )
    return out


def _gather_pa100k_domain(
    pa100k_dir: Path,
    ann_mat: Path,
    max_samples: int = 8000,
) -> List[MergedSample]:
    paths, labels = load_pa100k_mat(ann_mat, pa100k_dir, split="train")
    indices = list(range(len(paths)))
    random.Random(42).shuffle(indices)
    indices = indices[:max_samples]

    out: List[MergedSample] = []
    for idx in indices:
        p = paths[idx]
        lbl = labels[idx]
        img = cv2.imread(str(p))
        if img is None:
            continue
        regs = extract_person_regions(img)
        u_col, _ = dominant_color(regs["upper"])
        l_col, _ = dominant_color(regs["lower"])

        is_female = int(lbl[ATTR_IDX["Female"]] >= 0.5)
        gender_idx = 0 if is_female else 1

        if lbl[ATTR_IDX["AgeLess18"]] >= 0.5:
            age_idx = 0  # child/young-teen
        elif lbl[ATTR_IDX["AgeOver60"]] >= 0.5:
            age_idx = 2  # elderly
        else:
            age_idx = 1  # young/adult

        has_bag = float(
            lbl[ATTR_IDX["Backpack"]] >= 0.5
            or lbl[ATTR_IDX["HandBag"]] >= 0.5
            or lbl[ATTR_IDX["ShoulderBag"]] >= 0.5
        )
        out.append(
            MergedSample(
                image_bgr=None,
                image_path=p,
                domain="pa100k",
                upper_color=COLOR_TO_IDX[u_col],
                lower_color=COLOR_TO_IDX[l_col],
                bag_present=has_bag,
                bag_color=COLOR_TO_IDX[u_col],
                gender=gender_idx,
                age_group=age_idx,
                has_bag_color=0.0,
                has_demo=1.0,
            )
        )
    return out


def merge_and_train(
    video_dirs: List[Tuple[str, Path]],
    pa100k_dir: Optional[Path] = None,
    pa100k_mat: Optional[Path] = None,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_pa100k: int = 8000,
) -> Dict[str, object]:
    device = resolve_device("auto")
    yolo_w = PROJECT_ROOT / "weights" / "yolo11s.pt"

    all_samples: List[MergedSample] = []
    domain_counts: Dict[str, int] = {}

    for d_name, d_path in video_dirs:
        items = _gather_video_domain(d_path, d_name, yolo_w)
        if items:
            all_samples.extend(items)
            domain_counts[d_name] = len(items)

    if pa100k_dir and pa100k_mat and pa100k_mat.exists():
        pa_items = _gather_pa100k_domain(pa100k_dir, pa100k_mat, max_samples=max_pa100k)
        if pa_items:
            all_samples.extend(pa_items)
            domain_counts["pa100k"] = len(pa_items)

    if len(all_samples) < 20:
        raise RuntimeError(f"Insufficient merged samples ({len(all_samples)})")

    # Domain-stratified 80/20 split
    train_samples: List[MergedSample] = []
    val_samples: List[MergedSample] = []
    rng = random.Random(42)
    for d_name in domain_counts:
        d_items = [s for s in all_samples if s.domain == d_name]
        rng.shuffle(d_items)
        cut = max(1, int(0.8 * len(d_items)))
        train_samples.extend(d_items[:cut])
        val_samples.extend(d_items[cut:])

    # Inverse-frequency domain weighting so smaller CCTV sets aren't drowned out
    tr_domain_totals: Dict[str, int] = {}
    for s in train_samples:
        tr_domain_totals[s.domain] = tr_domain_totals.get(s.domain, 0) + 1
    sample_weights = [1.0 / float(tr_domain_totals[s.domain]) for s in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    tr_loader = DataLoader(UnifiedMergedDataset(train_samples), batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(UnifiedMergedDataset(val_samples), batch_size=batch_size, shuffle=False)

    model = MergedAttributeCNN(num_colors=len(COLOR_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ce = nn.CrossEntropyLoss(reduction="none")
    bce = nn.BCEWithLogitsLoss()

    best_score = -1.0
    final_metrics: Dict[str, float] = {}

    for _ in range(1, epochs + 1):
        model.train()
        for bx, bu, bl, bbp, bbc, bg, ba, m_bc, m_demo in tr_loader:
            bx = bx.to(device)
            bu, bl, bbp, bbc = bu.to(device), bl.to(device), bbp.to(device), bbc.to(device)
            bg, ba, m_bc, m_demo = bg.to(device), ba.to(device), m_bc.to(device), m_demo.to(device)

            opt.zero_grad()
            pu, pl, pbp, pbc, pg, pa = model(bx)
            loss_u = ce(pu, bu).mean()
            loss_l = ce(pl, bl).mean()
            loss_bp = bce(pbp, bbp)
            loss_bc = (ce(pbc, bbc) * m_bc).sum() / torch.clamp(m_bc.sum(), min=1.0)
            loss_g = (ce(pg, bg) * m_demo).sum() / torch.clamp(m_demo.sum(), min=1.0)
            loss_a = (ce(pa, ba) * m_demo).sum() / torch.clamp(m_demo.sum(), min=1.0)
            loss = loss_u + loss_l + loss_bp + 0.8 * loss_bc + 0.9 * (loss_g + loss_a)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        u_ok = l_ok = bp_ok = bc_ok = bc_tot = g_ok = a_ok = demo_tot = 0
        with torch.no_grad():
            for bx, bu, bl, bbp, bbc, bg, ba, m_bc, m_demo in val_loader:
                bx = bx.to(device)
                bu, bl, bbp, bbc = bu.to(device), bl.to(device), bbp.to(device), bbc.to(device)
                bg, ba, m_bc, m_demo = bg.to(device), ba.to(device), m_bc.to(device), m_demo.to(device)
                pu, pl, pbp, pbc, pg, pa = model(bx)

                u_ok += int((pu.argmax(dim=-1) == bu).sum().item())
                l_ok += int((pl.argmax(dim=-1) == bl).sum().item())
                bp_ok += int(((torch.sigmoid(pbp) >= 0.5).float() == bbp).sum().item())

                bc_mask = m_bc > 0.5
                if bc_mask.any():
                    bc_ok += int((pbc[bc_mask].argmax(dim=-1) == bbc[bc_mask]).sum().item())
                    bc_tot += int(bc_mask.sum().item())

                d_mask = m_demo > 0.5
                if d_mask.any():
                    g_ok += int((pg[d_mask].argmax(dim=-1) == bg[d_mask]).sum().item())
                    a_ok += int((pa[d_mask].argmax(dim=-1) == ba[d_mask]).sum().item())
                    demo_tot += int(d_mask.sum().item())

        n_val = max(1, len(val_samples))
        metrics = {
            "upper_acc": round(u_ok / n_val, 4),
            "lower_acc": round(l_ok / n_val, 4),
            "bag_present_acc": round(bp_ok / n_val, 4),
            "bag_color_acc": round(bc_ok / max(1, bc_tot), 4) if bc_tot else 0.0,
            "gender_acc": round(g_ok / max(1, demo_tot), 4) if demo_tot else 0.0,
            "age_acc": round(a_ok / max(1, demo_tot), 4) if demo_tot else 0.0,
        }
        core_avg = (metrics["upper_acc"] + metrics["lower_acc"] + metrics["bag_present_acc"]) / 3.0
        if core_avg > best_score:
            best_score = core_avg
            final_metrics = metrics
            DEFAULT_MERGED_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arch": "merged_6head",
                    "model_state": model.state_dict(),
                    "color_classes": COLOR_CLASSES,
                    "gender_classes": GENDER_CLASSES,
                    "age_classes": AGE_CLASSES,
                },
                str(DEFAULT_MERGED_WEIGHTS),
            )

    report = {
        "device": device,
        "domains": domain_counts,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "epochs": epochs,
        "best_metrics": final_metrics,
        "weights_saved": str(DEFAULT_MERGED_WEIGHTS),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "merged_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Street + Mall + PA-100K datasets and train 6-head model")
    parser.add_argument("--pa100k-dir", default=None, help="Optional PA-100K image root directory")
    parser.add_argument("--pa100k-mat", default=None, help="Optional PA-100K annotation.mat path")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    domains = [
        ("street", PROJECT_ROOT / "data" / "street_cameras"),
        ("mall", PROJECT_ROOT / "data" / "mall_cameras"),
    ]
    res = merge_and_train(
        domains,
        pa100k_dir=Path(args.pa100k_dir) if args.pa100k_dir else None,
        pa100k_mat=Path(args.pa100k_mat) if args.pa100k_mat else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2))
