"""Region-based HSV + CIELAB color scoring and pedestrian region slicing."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.config import HSV_COLOR_RANGES, LAB_COLOR_ANCHORS


def extract_person_regions(person_crop_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Slice a pedestrian bounding box into upper, lower, and torso-bag fallback ROIs."""
    h, w = person_crop_bgr.shape[:2]
    if h < 12 or w < 8:
        return {
            "upper": person_crop_bgr,
            "lower": person_crop_bgr,
            "torso_bag": person_crop_bgr,
        }

    # Trim outer margins slightly to minimize background bleed inside bounding boxes
    x_in1 = max(0, int(w * 0.16))
    x_in2 = min(w, int(w * 0.84))
    if x_in2 <= x_in1:
        x_in1, x_in2 = 0, w

    upper = person_crop_bgr[int(h * 0.14) : int(h * 0.48), x_in1:x_in2]
    lower = person_crop_bgr[int(h * 0.50) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)]
    torso_bag = person_crop_bgr[int(h * 0.20) : int(h * 0.62), int(w * 0.10) : int(w * 0.90)]

    return {
        "upper": upper if upper.size > 0 else person_crop_bgr,
        "lower": lower if lower.size > 0 else person_crop_bgr,
        "torso_bag": torso_bag if torso_bag.size > 0 else person_crop_bgr,
    }


def _center_crop(img: np.ndarray, ratio: float = 0.72) -> np.ndarray:
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return img
    dw = int(w * (1.0 - ratio) * 0.5)
    dh = int(h * (1.0 - ratio) * 0.5)
    cropped = img[dh : h - dh, dw : w - dw]
    return cropped if cropped.size > 0 else img


def score_region_colors(
    region_bgr: np.ndarray,
    center_focus: bool = True,
    fg_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute per-color likelihood scores [0, 1] combining HSV masks and CIELAB distance."""
    if region_bgr is None or region_bgr.size == 0:
        return {c: 0.0 for c in HSV_COLOR_RANGES}

    roi = _center_crop(region_bgr, 0.72) if (center_focus and fg_mask is None) else region_bgr
    roi_small = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)

    if fg_mask is not None and fg_mask.size > 0:
        mask_small = cv2.resize(fg_mask.astype(np.uint8), (48, 48), interpolation=cv2.INTER_NEAREST) > 0
        fg_count = int(np.count_nonzero(mask_small))
        if fg_count < 16:
            mask_small = np.ones((48, 48), dtype=bool)
            fg_count = 48 * 48
    else:
        mask_small = np.ones((48, 48), dtype=bool)
        fg_count = 48 * 48

    hsv = cv2.cvtColor(roi_small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_small, cv2.COLOR_BGR2LAB).astype(np.float32)

    total_px = float(fg_count)
    scores: Dict[str, float] = {}

    for color_name, ranges in HSV_COLOR_RANGES.items():
        mask = np.zeros(roi_small.shape[:2], dtype=np.uint8)
        for low, high in ranges:
            part = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
            mask = cv2.bitwise_or(mask, part)
        hsv_hits = np.logical_and(mask > 0, mask_small)
        hsv_ratio = float(np.count_nonzero(hsv_hits)) / total_px

        anchor = np.array(LAB_COLOR_ANCHORS[color_name], dtype=np.float32)
        if color_name in ("black", "white", "gray"):
            weights = np.array([1.2, 0.9, 0.9], dtype=np.float32)
        else:
            weights = np.array([0.45, 1.35, 1.35], dtype=np.float32)

        diff = (lab - anchor[None, None, :]) * weights[None, None, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        lab_close_ratio = float(np.mean(np.exp(-dist[mask_small] / 42.0)))

        scores[color_name] = float(np.clip(0.68 * hsv_ratio + 0.32 * lab_close_ratio, 0.0, 1.0))

    return scores


def dominant_color(region_bgr: np.ndarray) -> Tuple[str, float]:
    """Return the highest-scoring canonical color name and confidence."""
    scores = score_region_colors(region_bgr)
    best_name = max(scores, key=scores.get)
    return best_name, scores[best_name]


def score_localized_patch_color(
    region_bgr: np.ndarray,
    target_color: str,
    grid_size: int = 3,
) -> float:
    """Detect localized color patches (e.g. a backpack on part of the torso).

    Splits the ROI into a grid and averages the top-2 strongest cells so a
    smaller carried bag is not diluted by the surrounding jacket color.
    """
    if region_bgr is None or region_bgr.size == 0:
        return 0.0
    h, w = region_bgr.shape[:2]
    if h < grid_size * 4 or w < grid_size * 4:
        return score_region_colors(region_bgr, center_focus=False).get(target_color, 0.0)

    cell_scores = []
    step_y = max(1, h // grid_size)
    step_x = max(1, w // grid_size)
    for r in range(grid_size):
        for c in range(grid_size):
            y1, y2 = r * step_y, (h if r == grid_size - 1 else (r + 1) * step_y)
            x1, x2 = c * step_x, (w if c == grid_size - 1 else (c + 1) * step_x)
            cell = region_bgr[y1:y2, x1:x2]
            if cell.size > 0:
                s = score_region_colors(cell, center_focus=False).get(target_color, 0.0)
                cell_scores.append(s)

    if not cell_scores:
        return 0.0
    cell_scores.sort(reverse=True)
    top_k = cell_scores[:2]
    return float(sum(top_k) / len(top_k))


def compute_hsv_histogram(bgr_img: np.ndarray, bins: Tuple[int, int] = (18, 12)) -> np.ndarray:
    """Compute an L2-normalized 2D Hue-Saturation histogram for visual Re-ID."""
    if bgr_img is None or bgr_img.size == 0:
        return np.zeros(bins[0] * bins[1], dtype=np.float32)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins[0], bins[1]], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist)) + 1e-8
    return (hist / norm).astype(np.float32)
