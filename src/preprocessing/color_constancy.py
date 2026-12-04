"""Classical color constancy, illumination enhancement, night-IR, and blur metrics."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def gray_world_white_balance(
    frame_bgr: np.ndarray,
    gain_bounds: Tuple[float, float] = (0.6, 1.65),
) -> np.ndarray:
    """Correct color casts (e.g. warm streetlamps) using bounded Gray World assumption."""
    if frame_bgr.size == 0:
        return frame_bgr

    img_f = frame_bgr.astype(np.float32)
    channel_means = img_f.mean(axis=(0, 1)) + 1e-6
    gray_mean = float(channel_means.mean())
    gains = np.clip(gray_mean / channel_means, gain_bounds[0], gain_bounds[1])
    balanced = np.clip(img_f * gains[None, None, :], 0, 255).astype(np.uint8)
    return balanced


def apply_lab_clahe(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast on the CIELAB L-channel without distorting hue."""
    if frame_bgr.size == 0:
        return frame_bgr

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_frame(
    frame_bgr: np.ndarray,
    enable_wb: bool = True,
    enable_clahe: bool = True,
) -> np.ndarray:
    """Run illumination and color-constancy enhancement pipeline on a BGR image."""
    out = frame_bgr
    if enable_wb:
        out = gray_world_white_balance(out)
    if enable_clahe:
        out = apply_lab_clahe(out)
    return out


def is_night_ir_frame(
    frame_bgr: np.ndarray,
    saturation_threshold: float = 28.0,
) -> Tuple[bool, float]:
    """Detect grayscale / infrared CCTV footage using 95th-percentile HSV saturation.

    Checking a high percentile avoids misclassifying neutral street scenes that
    still contain a small vivid object (e.g. a red backpack) as night-IR.
    """
    if frame_bgr.size == 0:
        return False, 0.0
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    p95_sat = float(np.percentile(hsv[:, :, 1], 95))
    return p95_sat < saturation_threshold, p95_sat


def compute_sharpness(frame_bgr: np.ndarray) -> float:
    """Measure image sharpness via Laplacian variance (higher means crisper)."""
    if frame_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
