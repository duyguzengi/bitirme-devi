"""Visual Person Re-Identification (Re-ID) embedding & similarity scoring."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from src.matching.color_analyzer import compute_hsv_histogram, extract_person_regions


class VisualReIDEmbedder:
    """Computes L2-normalized person appearance vectors for cross-camera Re-ID.

    Combines a spatial multi-stripe HSV+CIELAB appearance descriptor (always
    available offline) with an optional pretrained TorchVision CNN backbone when
    weights are locally cached or loadable.
    """

    def __init__(self, use_cnn_backbone: bool = True, device: str = "cpu") -> None:
        self.device = device
        self._cnn_model = None
        self._cnn_available = False
        if use_cnn_backbone:
            self._try_init_cnn()

    def _try_init_cnn(self) -> None:
        try:
            import torch
            import torchvision.models as models

            # Only use cached weights if present locally so offline runs never hang
            weights_enum = models.MobileNet_V3_Small_Weights.DEFAULT
            from pathlib import Path

            hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
            expected_file = hub_dir / Path(weights_enum.url).name
            if not expected_file.exists():
                return

            backbone = models.mobilenet_v3_small(weights=weights_enum)
            backbone.classifier = torch.nn.Identity()
            backbone.eval().to(self.device)
            self._cnn_model = backbone
            self._cnn_available = True
        except Exception:
            self._cnn_model = None
            self._cnn_available = False

    def _stripe_descriptor(self, person_crop_bgr: np.ndarray) -> np.ndarray:
        """Build 3-part spatial color+gradient descriptor (upper, lower, full)."""
        regions = extract_person_regions(person_crop_bgr)
        upper_hist = compute_hsv_histogram(regions["upper"], bins=(18, 12))
        lower_hist = compute_hsv_histogram(regions["lower"], bins=(18, 12))
        full_hist = compute_hsv_histogram(person_crop_bgr, bins=(18, 12))

        # Horizontal edge orientation histogram (HOG-like coarse silhouette texture)
        resized = cv2.resize(person_crop_bgr, (48, 96), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
        edge_hist = np.zeros(8, dtype=np.float32)
        for b in range(8):
            edge_hist[b] = float(np.sum(mag[(ang >= b) & (ang < b + 1)]))
        edge_hist /= float(np.linalg.norm(edge_hist)) + 1e-8

        vec = np.concatenate([1.2 * upper_hist, 1.2 * lower_hist, 0.8 * full_hist, 0.7 * edge_hist])
        norm = float(np.linalg.norm(vec)) + 1e-8
        return (vec / norm).astype(np.float32)

    def _cnn_descriptor(self, person_crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self._cnn_available or self._cnn_model is None:
            return None
        try:
            import torch

            rgb = cv2.cvtColor(
                cv2.resize(person_crop_bgr, (128, 256), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            arr = rgb.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = self._cnn_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(feat)) + 1e-8
            return feat / norm
        except Exception:
            return None

    def embed(self, person_crop_bgr: np.ndarray) -> np.ndarray:
        """Generate an L2-normalized embedding for a pedestrian image crop."""
        stripe = self._stripe_descriptor(person_crop_bgr)
        cnn = self._cnn_descriptor(person_crop_bgr)
        if cnn is None:
            return stripe
        combined = np.concatenate([0.6 * stripe, 0.8 * cnn])
        norm = float(np.linalg.norm(combined)) + 1e-8
        return (combined / norm).astype(np.float32)

    @staticmethod
    def cosine_similarity(emb_a: Optional[np.ndarray], emb_b: Optional[np.ndarray]) -> float:
        """Compute bounded cosine similarity in [0, 1]."""
        if emb_a is None or emb_b is None or emb_a.shape != emb_b.shape:
            return 0.0
        sim = float(np.dot(emb_a, emb_b))
        return float(np.clip((sim + 1.0) * 0.5 if sim < 0 else sim, 0.0, 1.0))
