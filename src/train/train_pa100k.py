"""Train multi-label pedestrian attribute model on real PA-100K annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import OUTPUT_DIR, PROJECT_ROOT, resolve_device
from src.matching.attr_classifier import preprocess_crop_tensor


# Standard 26 PA-100K attributes (gender, age, bag types, upper/lower styles)
PA100K_ATTRS: List[str] = [
    "Female", "AgeOver60", "Age18-60", "AgeLess18", "Front", "Side", "Back",
    "Hat", "Glasses", "HandBag", "ShoulderBag", "Backpack", "HoldObjectsInFront",
    "ShortSleeve", "LongSleeve", "UpperStride", "UpperLogo", "UpperPlaid",
    "UpperSplice", "LowerStripe", "LowerPattern", "LongCoat", "Trousers",
    "Shorts", "Skirt&Dress", "boots",
]


class PA100KDataset(Dataset):
    """Dataset loader for PA-100K images and 26-bit ground-truth attribute labels."""

    def __init__(self, image_paths: List[Path], labels: np.ndarray) -> None:
        self.image_paths = image_paths
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            img = np.zeros((128, 64, 3), dtype=np.uint8)
        return preprocess_crop_tensor(img), torch.from_numpy(self.labels[idx])


class PA100KNet(nn.Module):
    """26-attribute multi-label CNN for real gender, age, and bag recognition."""

    def __init__(self, num_attrs: int = len(PA100K_ATTRS)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_attrs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def load_pa100k_mat(annotation_mat: Path, data_dir: Path, split: str = "train") -> Tuple[List[Path], np.ndarray]:
    """Load PA-100K official annotation.mat (requires scipy.io.loadmat)."""
    from scipy.io import loadmat

    mat = loadmat(str(annotation_mat))
    img_names = [str(item[0][0]) for item in mat[f"{split}_images_name"]]
    labels = np.array(mat[f"{split}_label"], dtype=np.float32)
    paths = [data_dir / name for name in img_names]
    return paths, labels


def train_pa100k(
    data_dir: Path,
    annotation_mat: Path,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> dict:
    device = resolve_device("auto")
    tr_paths, tr_labels = load_pa100k_mat(annotation_mat, data_dir, "train")
    val_paths, val_labels = load_pa100k_mat(annotation_mat, data_dir, "val")

    tr_loader = DataLoader(PA100KDataset(tr_paths, tr_labels), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(PA100KDataset(val_paths, val_labels), batch_size=batch_size, shuffle=False, num_workers=2)

    model = PA100KNet(num_attrs=len(PA100K_ATTRS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    out_weights = PROJECT_ROOT / "weights" / "pa100k_attr_model.pt"

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = bce(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = (torch.sigmoid(model(bx)) >= 0.5).float()
                correct += int((preds == by).sum().item())
                total += int(by.numel())
        acc = correct / max(1, total)
        if acc > best_acc:
            best_acc = acc
            out_weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "attrs": PA100K_ATTRS}, str(out_weights))

    report = {"device": device, "epochs": epochs, "best_mean_attr_acc": round(best_acc, 4), "weights": str(out_weights)}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "pa100k_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PA100K multi-label pedestrian attribute model")
    parser.add_argument("--data-dir", required=True, help="Directory with PA-100K images")
    parser.add_argument("--ann-mat", required=True, help="Path to annotation.mat")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(train_pa100k(Path(args.data_dir), Path(args.ann_mat), epochs=args.epochs), indent=2))
