"""ESKI YONTEM (yalnizca karsilastirma icin): HSV kuralindan uretilen sahte etiketlerle
egitilmis CNN. Aramada KULLANILMIYOR; bkz. src/eval/market_benchmark.py ve
src/matching/clip_attributes.py."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import HSV_COLOR_RANGES, PROJECT_ROOT, resolve_device


COLOR_CLASSES: List[str] = list(HSV_COLOR_RANGES.keys())
GENDER_CLASSES: List[str] = ["female", "male"]
AGE_CLASSES: List[str] = ["child", "young", "elderly"]
DEFAULT_MERGED_WEIGHTS = PROJECT_ROOT / "weights" / "merged_attr_model.pt"
DEFAULT_ATTR_WEIGHTS = PROJECT_ROOT / "weights" / "pedestrian_attr_model.pt"


class PedestrianAttributeCNN(nn.Module):
    """Lightweight multi-head CNN for pedestrian upper/lower color & bag prediction."""

    def __init__(self, num_colors: int = len(COLOR_CLASSES)) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        feat_dim = 192 * 2
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.head_upper = nn.Linear(192, num_colors)
        self.head_lower = nn.Linear(192, num_colors)
        self.head_bag_present = nn.Linear(192, 1)
        self.head_bag_color = nn.Linear(192, num_colors)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.shared(self.backbone(x))
        return (
            self.head_upper(feat),
            self.head_lower(feat),
            self.head_bag_present(feat).squeeze(-1),
            self.head_bag_color(feat),
        )


class MergedAttributeCNN(nn.Module):
    """6-head multi-domain CNN: upper/lower/bag colors, bag presence, gender, age."""

    def __init__(self, num_colors: int = len(COLOR_CLASSES)) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.head_upper = nn.Linear(256, num_colors)
        self.head_lower = nn.Linear(256, num_colors)
        self.head_bag_present = nn.Linear(256, 1)
        self.head_bag_color = nn.Linear(256, num_colors)
        self.head_gender = nn.Linear(256, len(GENDER_CLASSES))
        self.head_age = nn.Linear(256, len(AGE_CLASSES))

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.shared(self.backbone(x))
        return (
            self.head_upper(feat),
            self.head_lower(feat),
            self.head_bag_present(feat).squeeze(-1),
            self.head_bag_color(feat),
            self.head_gender(feat),
            self.head_age(feat),
        )


def preprocess_crop_tensor(bgr_crop: np.ndarray) -> torch.Tensor:
    """Resize BGR pedestrian crop to 128x64 RGB float tensor [0, 1]."""
    resized = cv2.resize(bgr_crop, (64, 128), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb.transpose(2, 0, 1))


class PedestrianAttributePredictor:
    """Inference wrapper supporting both 4-head and 6-head merged checkpoints."""

    def __init__(self, weights_path: Optional[Path] = None, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.model: Optional[nn.Module] = None
        self.is_merged: bool = False

        chosen = weights_path
        if chosen is None:
            chosen = DEFAULT_MERGED_WEIGHTS if DEFAULT_MERGED_WEIGHTS.exists() else DEFAULT_ATTR_WEIGHTS

        if chosen is not None and chosen.exists():
            ckpt = torch.load(str(chosen), map_location=self.device)
            if ckpt.get("arch") == "merged_6head":
                model: nn.Module = MergedAttributeCNN(num_colors=len(COLOR_CLASSES))
                self.is_merged = True
            else:
                model = PedestrianAttributeCNN(num_colors=len(COLOR_CLASSES))
                self.is_merged = False
            model.load_state_dict(ckpt["model_state"])
            model.eval().to(self.device)
            self.model = model

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, person_crop_bgr: np.ndarray) -> Optional[Dict[str, object]]:
        if self.model is None or person_crop_bgr is None or person_crop_bgr.size == 0:
            return None
        tensor = preprocess_crop_tensor(person_crop_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            u_log, l_log, bag_log, bc_log = outputs[:4]
            u_probs = torch.softmax(u_log, dim=-1).squeeze(0).cpu().numpy()
            l_probs = torch.softmax(l_log, dim=-1).squeeze(0).cpu().numpy()
            bc_probs = torch.softmax(bc_log, dim=-1).squeeze(0).cpu().numpy()
            bag_prob = float(torch.sigmoid(bag_log).item())

            res: Dict[str, object] = {
                "upper_probs": {c: float(p) for c, p in zip(COLOR_CLASSES, u_probs)},
                "lower_probs": {c: float(p) for c, p in zip(COLOR_CLASSES, l_probs)},
                "bag_color_probs": {c: float(p) for c, p in zip(COLOR_CLASSES, bc_probs)},
                "bag_present_prob": bag_prob,
            }
            if self.is_merged and len(outputs) == 6:
                g_probs = torch.softmax(outputs[4], dim=-1).squeeze(0).cpu().numpy()
                a_probs = torch.softmax(outputs[5], dim=-1).squeeze(0).cpu().numpy()
                res["gender_probs"] = {g: float(p) for g, p in zip(GENDER_CLASSES, g_probs)}
                res["age_probs"] = {a: float(p) for a, p in zip(AGE_CLASSES, a_probs)}
            return res
