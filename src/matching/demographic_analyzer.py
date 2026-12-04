"""ESKI YONTEM (yalnizca karsilastirma icin): renk doygunlugu / boy oranina dayali
cinsiyet-yas-sac sezgileri. Market-1501 olcumunde sans duzeyinde kaldigi icin aramada
KULLANILMIYOR; yerine CLIP kullaniliyor (src/matching/clip_attributes.py)."""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np


def _head_roi(person_crop_bgr: np.ndarray) -> np.ndarray:
    h, w = person_crop_bgr.shape[:2]
    if h < 16 or w < 10:
        return person_crop_bgr
    y1, y2 = int(h * 0.02), max(4, int(h * 0.19))
    x1, x2 = int(w * 0.24), max(6, int(w * 0.76))
    roi = person_crop_bgr[y1:y2, x1:x2]
    return roi if roi.size > 0 else person_crop_bgr


def analyze_hair_tone(person_crop_bgr: np.ndarray) -> Dict[str, float]:
    """Estimate blonde vs dark/brunette hair tone from the upper head ROI."""
    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return {"blonde": 0.0, "dark": 0.0}

    head = _head_roi(person_crop_bgr)
    hsv = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(head, cv2.COLOR_BGR2LAB).astype(np.float32)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    l_ch = lab[:, :, 0]
    b_ch = lab[:, :, 2]

    # Blonde: bright (high L/V) with warm/golden hue or moderate saturation
    blonde_mask = ((h_ch >= 14) & (h_ch <= 38) & (v_ch >= 115) & (s_ch >= 35)) | (
        (l_ch >= 150) & (b_ch >= 134)
    )
    blonde_ratio = float(np.mean(blonde_mask))

    # Dark/brunette: low luminance on head ROI
    dark_mask = (v_ch <= 95) | (l_ch <= 90)
    dark_ratio = float(np.mean(dark_mask))

    return {
        "blonde": float(np.clip(blonde_ratio * 1.6, 0.0, 1.0)),
        "dark": float(np.clip(dark_ratio * 1.25, 0.0, 1.0)),
    }


def analyze_age_group(
    person_crop_bgr: np.ndarray,
    person_box_height: Optional[int] = None,
    median_video_height: Optional[float] = None,
) -> Dict[str, float]:
    """Estimate child / young / elderly cues from relative height and visual texture."""
    scores = {"child": 0.25, "young": 0.55, "elderly": 0.35}
    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return scores

    # 1) Relative height cue for children in surveillance footage
    if person_box_height and median_video_height and median_video_height > 20:
        ratio = float(person_box_height) / float(median_video_height)
        if ratio <= 0.68:
            scores["child"] = float(np.clip(0.95 - (ratio - 0.45), 0.55, 0.95))
            scores["young"] = 0.35
            scores["elderly"] = 0.15
        elif ratio >= 0.85:
            scores["child"] = 0.12

    # 2) Head brightness / gray-white hair cue + clothing saturation for elderly vs young
    head = _head_roi(person_crop_bgr)
    hsv_head = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)
    gray_white_hair = float(np.mean((hsv_head[:, :, 1] < 45) & (hsv_head[:, :, 2] > 160)))

    hsv_body = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2HSV)
    body_sat = float(np.mean(hsv_body[:, :, 1])) / 255.0

    scores["elderly"] = float(np.clip(0.25 + 0.65 * gray_white_hair + (0.15 if body_sat < 0.20 else 0.0), 0.1, 0.95))
    if scores["child"] < 0.5:
        scores["young"] = float(np.clip(0.50 + 0.35 * body_sat - 0.35 * gray_white_hair, 0.15, 0.92))

    return scores


def analyze_gender_cues(person_crop_bgr: np.ndarray) -> Dict[str, float]:
    """Lightweight visual cue scoring for female/male silhouettes in street CCTV."""
    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return {"female": 0.5, "male": 0.5}

    h, w = person_crop_bgr.shape[:2]
    aspect = w / max(1.0, float(h))
    # Shoulder-to-hip width ratio + upper/lower hue & hair-length cues
    upper_w_slice = person_crop_bgr[int(h * 0.16) : int(h * 0.30), :]
    hsv_up = cv2.cvtColor(upper_w_slice, cv2.COLOR_BGR2HSV) if upper_w_slice.size > 0 else None
    sat_mean = float(np.mean(hsv_up[:, :, 1])) / 255.0 if hsv_up is not None else 0.2

    # Subtle silhouette & chroma balance around 0.5 baseline so color/bag still dominate
    female_score = float(np.clip(0.46 + 0.18 * sat_mean + (0.08 if aspect < 0.36 else 0.0), 0.25, 0.78))
    male_score = float(np.clip(1.0 - female_score + 0.12, 0.25, 0.78))
    return {"female": female_score, "male": male_score}


def analyze_demographics(
    person_crop_bgr: np.ndarray,
    person_box_height: Optional[int] = None,
    median_video_height: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """Return combined hair_tone, age_group, and gender likelihoods."""
    return {
        "hair_tone": analyze_hair_tone(person_crop_bgr),
        "age_group": analyze_age_group(person_crop_bgr, person_box_height, median_video_height),
        "gender": analyze_gender_cues(person_crop_bgr),
    }
