"""Motion gating using MOG2 background subtraction and morphological filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class MotionResult:
    """Output of a single frame's motion-gate evaluation."""

    has_motion: bool
    motion_ratio: float
    mask: np.ndarray


class MotionGate:
    """Filters out static empty frames using MOG2 + morphological denoising.

    Using motion gating before deep detection avoids running YOLO/tracking on
    idle surveillance intervals while preserving crisp foreground masks.
    """

    def __init__(
        self,
        min_area_ratio: float = 0.0025,
        warmup_frames: int = 8,
        history: int = 120,
        var_threshold: float = 28.0,
    ) -> None:
        self.min_area_ratio = min_area_ratio
        self.warmup_frames = warmup_frames
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=True,
        )
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._frame_count = 0

    def reset(self) -> None:
        """Reset internal background model for a new video stream."""
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=120,
            varThreshold=28.0,
            detectShadows=True,
        )
        self._frame_count = 0

    def evaluate(self, frame_bgr: np.ndarray) -> MotionResult:
        """Evaluate whether a frame contains meaningful foreground motion."""
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]
        # Downscale for fast background modeling without losing person-scale blobs
        scale = min(1.0, 320.0 / max(w, 1))
        small = (
            cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
            if scale < 1.0
            else frame_bgr
        )

        raw_mask = self._bg_sub.apply(small)
        # MOG2 encodes shadows as 127 and foreground as 255; keep only strong foreground
        fg_binary = np.where(raw_mask == 255, 255, 0).astype(np.uint8)
        cleaned = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, self._open_kernel)
        cleaned = cv2.dilate(cleaned, self._dilate_kernel, iterations=1)

        total_pixels = max(1, cleaned.shape[0] * cleaned.shape[1])
        motion_ratio = float(np.count_nonzero(cleaned)) / total_pixels

        if self._frame_count <= self.warmup_frames:
            return MotionResult(has_motion=True, motion_ratio=motion_ratio, mask=cleaned)

        return MotionResult(
            has_motion=motion_ratio >= self.min_area_ratio,
            motion_ratio=motion_ratio,
            mask=cleaned,
        )
