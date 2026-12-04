"""Generate realistic multi-camera CCTV demo videos for testing & ablation."""

from __future__ import annotations

import pathlib
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import ultralytics

from src.config import DEMO_DIR, DEFAULT_WEIGHTS_PATH


def _extract_person_crops() -> List[np.ndarray]:
    """Extract real pedestrian crops from bundled Ultralytics sample images."""
    from ultralytics import YOLO

    assets_dir = pathlib.Path(ultralytics.__file__).parent / "assets"
    weights = str(DEFAULT_WEIGHTS_PATH) if DEFAULT_WEIGHTS_PATH.exists() else "yolo11n.pt"
    model = YOLO(weights)

    crops: List[np.ndarray] = []
    for img_name in ("bus.jpg", "zidane.jpg"):
        img_path = assets_dir / img_name
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        res = model.predict(img, classes=[0], conf=0.45, verbose=False)
        if not res or res[0].boxes is None:
            continue
        for box in res[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            if (y2 - y1) >= 120 and (x2 - x1) >= 45:
                crop = img[max(0, y1) : y2, max(0, x1) : x2].copy()
                crops.append(crop)

    if not crops:
        # Fallback textured silhouette if assets are unavailable
        fallback = np.zeros((220, 90, 3), dtype=np.uint8)
        fallback[10:45, 28:62] = (180, 195, 220)
        fallback[45:130, 18:72] = (35, 35, 45)
        fallback[130:215, 22:68] = (130, 75, 40)
        crops.append(fallback)
    return crops


def _style_person_with_outfit(
    base_crop: np.ndarray,
    upper_bgr: Tuple[int, int, int],
    lower_bgr: Tuple[int, int, int],
    bag_bgr: Tuple[int, int, int] | None,
    target_height: int = 210,
) -> np.ndarray:
    """Resize a real person crop and tint upper/lower outfit + optional backpack."""
    h, w = base_crop.shape[:2]
    new_w = max(56, int(round(w * (target_height / float(h)))))
    person = cv2.resize(base_crop, (new_w, target_height), interpolation=cv2.INTER_AREA)

    # Subtle color tint on torso (upper) and legs (lower) while keeping real texture
    upper_slice = person[int(target_height * 0.18) : int(target_height * 0.48), :]
    tint_u = np.full_like(upper_slice, upper_bgr)
    person[int(target_height * 0.18) : int(target_height * 0.48), :] = cv2.addWeighted(
        upper_slice, 0.40, tint_u, 0.60, 0
    )

    lower_slice = person[int(target_height * 0.50) : int(target_height * 0.88), :]
    tint_l = np.full_like(lower_slice, lower_bgr)
    person[int(target_height * 0.50) : int(target_height * 0.88), :] = cv2.addWeighted(
        lower_slice, 0.42, tint_l, 0.58, 0
    )

    if bag_bgr is not None:
        bx1 = int(new_w * 0.04)
        bx2 = int(new_w * 0.42)
        by1 = int(target_height * 0.22)
        by2 = int(target_height * 0.52)
        cv2.rectangle(person, (bx1, by1), (bx2, by2), bag_bgr, -1)
        cv2.rectangle(person, (bx1, by1), (bx2, by2), (20, 20, 20), 2)
        # Backpack strap hint
        cv2.line(person, (bx2 - 6, by1), (bx2 - 2, int(target_height * 0.18)), (25, 25, 25), 3)

    return person


def _make_cctv_background(width: int = 640, height: int = 360, warm_cast: bool = False, night_ir: bool = False) -> np.ndarray:
    bg = np.full((height, width, 3), (175, 178, 182), dtype=np.uint8)
    # Sky/wall upper band & sidewalk lower band
    bg[:140, :] = (205, 195, 185)
    bg[140:210, :] = (165, 165, 170)
    bg[210:, :] = (135, 138, 142)
    # Building pillars / windows for realistic background texture
    for x in range(40, width, 150):
        cv2.rectangle(bg, (x, 20), (x + 70, 140), (150, 145, 140), -1)
        cv2.rectangle(bg, (x + 12, 36), (x + 58, 95), (215, 220, 225), -1)
    cv2.line(bg, (0, 210), (width, 210), (105, 105, 110), 2)

    if warm_cast:
        # Simulate yellow-orange streetlamp cast
        cast = np.full_like(bg, (45, 165, 235))
        bg = cv2.addWeighted(bg, 0.58, cast, 0.42, 0)
    if night_ir:
        gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        bg = cv2.cvtColor((gray * 0.72).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return bg


def _write_camera_clip(
    out_path: Path,
    bg_template: np.ndarray,
    actors: List[Tuple[np.ndarray, float, float, int, int]],
    duration_sec: float = 8.0,
    fps: float = 15.0,
    warm_cast: bool = False,
    night_ir: bool = False,
    cam_label: str = "CAM",
) -> None:
    """actors: list of (sprite_bgr, start_sec, end_sec, x_start, x_end)."""
    h, w = bg_template.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    total_frames = int(round(duration_sec * fps))

    for f_idx in range(total_frames):
        t = f_idx / fps
        frame = bg_template.copy()

        for sprite, t0, t1, x0, x1 in actors:
            if t0 <= t <= t1:
                alpha = (t - t0) / max(1e-6, t1 - t0)
                sh, sw = sprite.shape[:2]
                cx = int(round(x0 + alpha * (x1 - x0)))
                cy = h - sh - 24
                px1 = max(0, cx)
                py1 = max(0, cy)
                px2 = min(w, cx + sw)
                py2 = min(h, cy + sh)
                if px2 > px1 and py2 > py1:
                    sx1 = px1 - cx
                    sy1 = py1 - cy
                    patch = sprite[sy1 : sy1 + (py2 - py1), sx1 : sx1 + (px2 - px1)].copy()
                    if warm_cast:
                        cast = np.full_like(patch, (35, 155, 225))
                        patch = cv2.addWeighted(patch, 0.62, cast, 0.38, 0)
                    if night_ir:
                        g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                        patch = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                    frame[py1:py2, px1:px2] = patch

        cv2.putText(
            frame,
            f"{cam_label} | {t:05.2f}s",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
        )
        writer.write(frame)

    writer.release()


def generate_demo_suite(output_dir: Path = DEMO_DIR) -> List[Path]:
    """Create 3 multi-camera demo clips + 1 target reference image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crops = _extract_person_crops()
    target_base = crops[0]
    distractor_base = crops[1] if len(crops) > 1 else crops[0]

    # Target: Black jacket, blue pants, RED backpack
    target_with_bag = _style_person_with_outfit(
        target_base,
        upper_bgr=(28, 28, 32),
        lower_bgr=(155, 70, 35),
        bag_bgr=(25, 28, 220),
    )
    # Same target person in Camera 3 without visible bag (tests Re-ID)
    target_no_bag = _style_person_with_outfit(
        target_base,
        upper_bgr=(28, 28, 32),
        lower_bgr=(155, 70, 35),
        bag_bgr=None,
    )
    # Distractor: White top, black pants, BLUE bag
    distractor_blue_bag = _style_person_with_outfit(
        distractor_base,
        upper_bgr=(230, 230, 230),
        lower_bgr=(30, 30, 35),
        bag_bgr=(215, 75, 30),
    )

    ref_path = output_dir / "target_reference.jpg"
    cv2.imwrite(str(ref_path), target_with_bag)

    cam1 = output_dir / "Camera_01_Meydan_Gunduz.mp4"
    cam2 = output_dir / "Camera_02_Sokak_SariIsik.mp4"
    cam3 = output_dir / "Camera_03_Istasyon_GeceIR.mp4"

    _write_camera_clip(
        cam1,
        _make_cctv_background(warm_cast=False, night_ir=False),
        actors=[
            (distractor_blue_bag, 2.2, 4.8, 40, 480),
            (target_with_bag, 4.5, 7.8, 520, 60),
        ],
        duration_sec=10.0,
        cam_label="CAM-01 MEYDAN",
    )

    _write_camera_clip(
        cam2,
        _make_cctv_background(warm_cast=True, night_ir=False),
        actors=[
            (target_with_bag, 3.0, 6.8, 60, 520),
        ],
        duration_sec=10.0,
        warm_cast=True,
        cam_label="CAM-02 SOKAK (SARI ISIK)",
    )

    _write_camera_clip(
        cam3,
        _make_cctv_background(warm_cast=False, night_ir=True),
        actors=[
            (distractor_blue_bag, 2.0, 4.2, 500, 120),
            (target_no_bag, 4.8, 8.0, 80, 510),
        ],
        duration_sec=10.0,
        night_ir=True,
        cam_label="CAM-03 ISTASYON (GECE IR)",
    )

    return [cam1, cam2, cam3, ref_path]


if __name__ == "__main__":
    created = generate_demo_suite()
    for p in created:
        print(f"Generated: {p}")
