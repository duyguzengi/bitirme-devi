"""Person & bag detection, spatial association, and ByteTrack tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import COCO_BAG_CLASSES, COCO_PERSON_CLASS, PipelineConfig, resolve_device
from src.preprocessing.color_constancy import (
    compute_sharpness,
    enhance_frame,
    is_night_ir_frame,
)
from src.preprocessing.motion_gate import MotionGate


Box = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class BagObservation:
    """Single-frame bag detection linked to a tracked person."""

    timestamp_sec: float
    bag_class: str
    bag_box: Box
    confidence: float
    crop_raw: np.ndarray
    crop_enhanced: np.ndarray
    sharpness: float


@dataclass
class TrackedPerson:
    """Aggregated temporal record for a single tracked pedestrian in one video."""

    track_id: int
    camera_name: str
    video_path: str
    start_sec: float
    end_sec: float
    total_observations: int = 0
    best_frame_sec: float = 0.0
    best_sharpness: float = -1.0
    best_person_box: Optional[Box] = None
    best_person_crop_raw: Optional[np.ndarray] = None
    best_person_crop_enhanced: Optional[np.ndarray] = None
    best_bag_box: Optional[Box] = None
    best_bag_class: Optional[str] = None
    best_bag_crop_raw: Optional[np.ndarray] = None
    best_bag_crop_enhanced: Optional[np.ndarray] = None
    best_bag_sharpness: float = -1.0
    best_frame_annotated: Optional[np.ndarray] = None
    best_frame_raw: Optional[np.ndarray] = None
    best_frame_enhanced: Optional[np.ndarray] = None
    bag_observations: List[BagObservation] = field(default_factory=list)
    # (keskinlik, iyilestirilmis kesit, segmentasyon maskesi, ham kesit)
    top_k_person_crops: List[Tuple[float, np.ndarray, Optional[np.ndarray], np.ndarray]] = field(default_factory=list)
    top_k_bag_crops: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    night_ir_frames: int = 0
    bag_source: Optional[str] = None  # "track" (tam kare YOLO) veya "zoom" (ikinci asama)
    clip_embedding: Optional[np.ndarray] = None  # arama oncesi MultiCameraSearcher doldurur
    clip_person: Optional[np.ndarray] = None  # [tum, ust, alt] CLIP vektoru (1536), oznitelik probe'lari icin
    reid_embedding: Optional[np.ndarray] = None  # ogrenilmis Re-ID alt uzayi (LDA izdusumu)

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def has_explicit_bag(self) -> bool:
        return len(self.bag_observations) > 0

    @property
    def bag_ratio(self) -> float:
        if self.total_observations <= 0:
            return 0.0
        return len(self.bag_observations) / float(self.total_observations)

    @property
    def is_night_ir(self) -> bool:
        if self.total_observations <= 0:
            return False
        return (self.night_ir_frames / float(self.total_observations)) >= 0.5


@dataclass
class VideoIndexStats:
    """Processing statistics for motion-gate and speed reporting."""

    video_path: str
    camera_name: str
    video_fps: float
    total_video_frames: int
    sampled_frames: int
    motion_passed_frames: int
    motion_skipped_frames: int
    tracks_kept: int
    processing_seconds: float
    duration_sec: float


def _clip_box(box: Tuple[float, float, float, float], width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    return (
        max(0, min(width - 1, int(round(x1)))),
        max(0, min(height - 1, int(round(y1)))),
        max(1, min(width, int(round(x2)))),
        max(1, min(height, int(round(y2)))),
    )


def _occlusion_ratios(boxes: Dict[int, Tuple[int, int, int, int]]) -> Dict[int, float]:
    """Her kutu icin: baska bir kisi kutusuyla kesisim alani / kendi alani (en buyugu)."""
    out: Dict[int, float] = {}
    items = list(boxes.items())
    for tid, (x1, y1, x2, y2) in items:
        area = max(1, (x2 - x1) * (y2 - y1))
        worst = 0.0
        for oid, (a1, b1, a2, b2) in items:
            if oid == tid:
                continue
            iw, ih = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
            if iw > 0 and ih > 0:
                worst = max(worst, iw * ih / area)
        out[tid] = worst
    return out


def _crop_safe(img: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return img[y1:y2, x1:x2].copy()


def associate_bags_to_persons(
    person_boxes: Dict[int, Box],
    bag_detections: List[Tuple[str, Box, float]],
    max_dist_ratio: float = 0.45,
) -> Dict[int, Tuple[str, Box, float]]:
    """Assign each detected bag to its most plausible owner person track.

    Uses spatial containment / intersection over bag area plus normalized center
    distance so stray bags on the ground are not misattributed to distant people.
    """
    assignments: Dict[int, Tuple[str, Box, float]] = {}
    if not person_boxes or not bag_detections:
        return assignments

    for bag_cls, b_box, b_conf in bag_detections:
        bx1, by1, bx2, by2 = b_box
        bag_area = max(1, (bx2 - bx1) * (by2 - by1))
        bcx = 0.5 * (bx1 + bx2)
        bcy = 0.5 * (by1 + by2)

        best_tid: Optional[int] = None
        best_score = -1.0

        for tid, p_box in person_boxes.items():
            px1, py1, px2, py2 = p_box
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            pcx = 0.5 * (px1 + px2)
            pcy = 0.5 * (py1 + py2)

            ix1 = max(px1, bx1)
            iy1 = max(py1, by1)
            ix2 = min(px2, bx2)
            iy2 = min(py2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            overlap_bag = inter / float(bag_area)

            center_inside = (px1 - 0.15 * pw <= bcx <= px2 + 0.15 * pw) and (
                py1 - 0.05 * ph <= bcy <= py2 + 0.05 * ph
            )
            norm_dist = np.hypot(bcx - pcx, bcy - pcy) / max(float(pw), 1.0)

            if overlap_bag >= 0.20 or (center_inside and norm_dist <= max_dist_ratio * 2.2):
                score = overlap_bag + max(0.0, 1.0 - 0.35 * norm_dist) + 0.1 * b_conf
                if score > best_score:
                    best_score = score
                    best_tid = tid

        if best_tid is not None:
            prev = assignments.get(best_tid)
            if prev is None or b_conf > prev[2]:
                assignments[best_tid] = (bag_cls, b_box, b_conf)

    return assignments


class PersonBagTracker:
    """Extracts person tracks and carried bag observations from a video file."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.device = resolve_device(self.config.device)
        self._model = None
        self._zoom_model = None

    def _get_zoom_model(self):
        # Ayri bir YOLO ornegi: takip (track) durumunu bozmadan tekil tahmin yapmak icin
        if self._zoom_model is None:
            from ultralytics import YOLO

            weights = Path(self.config.weights_path)
            self._zoom_model = YOLO(str(weights) if weights.exists() else "yolo11n.pt")
        return self._zoom_model

    def zoom_bag_detection(self, track: "TrackedPerson") -> bool:
        """Ikinci asama: kisinin cevresini kirp, buyut, cantayi yakindan ara.

        CCTV'de kisi 60-120 piksel boyunda oldugunda canta 10-20 piksele duser ve
        tam karede YOLO onu kacirir. Kisiyi yanlardan %35 genisleterek kirpip
        320 piksele buyuttugumuzde canta ~3 kat buyur.
        """
        if track.best_frame_raw is None or track.best_person_box is None:
            return False
        frame = track.best_frame_raw
        fh, fw = frame.shape[:2]
        px1, py1, px2, py2 = track.best_person_box
        pw, ph = px2 - px1, py2 - py1
        if pw < 8 or ph < 16:
            return False
        cx1, cy1 = max(0, int(px1 - 0.35 * pw)), max(0, int(py1 - 0.08 * ph))
        cx2, cy2 = min(fw, int(px2 + 0.35 * pw)), min(fh, int(py2 + 0.08 * ph))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return False
        res = self._get_zoom_model().predict(
            crop, classes=list(COCO_BAG_CLASSES.keys()), conf=self.config.zoom_bag_conf,
            imgsz=320, device=self.device, verbose=False,
        )
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return False
        best = None
        for (bx1, by1, bx2, by2), cls_id, conf in zip(
            res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.cls.cpu().numpy().astype(int), res[0].boxes.conf.cpu().numpy()
        ):
            # kirpma koordinatlarindan kare koordinatlarina geri don
            box = _clip_box((bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1), fw, fh)
            bcx = 0.5 * (box[0] + box[2])
            bcy = 0.5 * (box[1] + box[3])
            # canta merkezi kisi kutusunun (yanlardan %25 genisletilmis) icinde olmali
            if px1 - 0.25 * pw <= bcx <= px2 + 0.25 * pw and py1 <= bcy <= py2:
                if best is None or conf > best[2]:
                    best = (COCO_BAG_CLASSES[int(cls_id)], box, float(conf))
        if best is None:
            return False
        b_cls, b_box, b_conf = best
        b_raw = _crop_safe(frame, b_box)
        enh = track.best_frame_enhanced if track.best_frame_enhanced is not None else frame
        b_enh = _crop_safe(enh, b_box)
        track.bag_observations.append(
            BagObservation(track.best_frame_sec, b_cls, b_box, b_conf, b_raw, b_enh, compute_sharpness(b_enh))
        )
        track.best_bag_class, track.best_bag_box = b_cls, b_box
        track.best_bag_crop_raw, track.best_bag_crop_enhanced = b_raw, b_enh
        track.top_k_bag_crops.append((compute_sharpness(b_enh), b_enh))
        track.bag_source = "zoom"
        return True

    def _get_model(self):
        if self._model is None:
            from ultralytics import YOLO

            weights = Path(self.config.weights_path)
            model_ref = str(weights) if weights.exists() else "yolo11n.pt"
            self._model = YOLO(model_ref)
        return self._model

    def process_video(
        self,
        video_path: str,
        camera_name: Optional[str] = None,
    ) -> Tuple[List[TrackedPerson], VideoIndexStats]:
        """Run motion gating, enhancement, YOLO detection, and ByteTrack on a video."""
        import time

        t0 = time.perf_counter()
        path_obj = Path(video_path)
        cam_label = camera_name or path_obj.stem

        cap = cv2.VideoCapture(str(path_obj))
        if not cap.isOpened():
            raise FileNotFoundError(f"Video could not be opened: {video_path}")

        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if video_fps <= 1e-3:
            video_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = total_frames / video_fps if total_frames > 0 else 0.0
        frame_step = max(1, int(round(video_fps / max(0.5, self.config.sample_fps))))

        motion_gate = (
            MotionGate(
                min_area_ratio=self.config.motion_min_area_ratio,
                warmup_frames=self.config.motion_warmup_frames,
            )
            if self.config.motion_gate_enabled
            else None
        )

        # Fresh model predictor/tracker state per video stream
        model = self._get_model()
        model.predictor = None

        tracks: Dict[int, TrackedPerson] = {}
        sampled_frames = 0
        motion_passed = 0
        motion_skipped = 0
        frame_idx = 0

        classes_to_detect = [COCO_PERSON_CLASS] + list(COCO_BAG_CLASSES.keys())
        min_conf = min(self.config.detection_conf, self.config.bag_conf)

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            sampled_frames += 1
            timestamp_sec = frame_idx / video_fps

            if motion_gate is not None:
                motion_res = motion_gate.evaluate(frame_bgr)
                if not motion_res.has_motion:
                    motion_skipped += 1
                    frame_idx += 1
                    continue

            motion_passed += 1
            h0, w0 = frame_bgr.shape[:2]
            if w0 > 720:
                scale = 720.0 / float(w0)
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (720, max(1, int(round(h0 * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            h, w = frame_bgr.shape[:2]

            night_ir, _ = is_night_ir_frame(
                frame_bgr, saturation_threshold=self.config.night_saturation_threshold
            )
            enhanced_bgr = (
                enhance_frame(frame_bgr, enable_wb=not night_ir, enable_clahe=True)
                if self.config.color_constancy_enabled
                else frame_bgr
            )

            results = model.track(
                enhanced_bgr,
                persist=True,
                tracker="bytetrack.yaml",
                classes=classes_to_detect,
                conf=min_conf,
                imgsz=480,
                device=self.device,
                verbose=False,
            )

            person_boxes: Dict[int, Box] = {}
            person_masks: Dict[int, Optional[np.ndarray]] = {}
            bag_detections: List[Tuple[str, Box, float]] = []

            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                # ByteTrack bu karede kimlik atayamadiysa (ornegin ilk kareler) kimlik
                # UYDURMUYORUZ: eskiden 10000+i veriliyordu ve farkli kisiler ayni ize
                # karisiyordu. Kimliksiz kisi tespitleri bu karede atlanir.
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                raw_masks = (
                    results[0].masks.data.cpu().numpy()
                    if (self.config.use_segmentation_mask and results[0].masks is not None)
                    else None
                )

                id_list = ids if ids is not None else [-1] * len(xyxy)
                for det_i, (raw_box, cls_id, conf_val, tid) in enumerate(zip(xyxy, clss, confs, id_list)):
                    clipped = _clip_box(tuple(raw_box), w, h)
                    if cls_id == COCO_PERSON_CLASS and conf_val >= self.config.detection_conf and ids is not None:
                        t_int = int(tid)
                        person_boxes[t_int] = clipped
                        if raw_masks is not None and det_i < len(raw_masks):
                            full_m = cv2.resize(raw_masks[det_i], (w, h), interpolation=cv2.INTER_NEAREST)
                            x1, y1, x2, y2 = clipped
                            person_masks[t_int] = (full_m[y1:y2, x1:x2] > 0.5).astype(np.uint8)
                        else:
                            person_masks[t_int] = None
                    elif cls_id in COCO_BAG_CLASSES and conf_val >= self.config.bag_conf:
                        bag_detections.append((COCO_BAG_CLASSES[cls_id], clipped, float(conf_val)))

            bag_map = associate_bags_to_persons(
                person_boxes,
                bag_detections,
                max_dist_ratio=self.config.association_max_dist_ratio,
            )

            annotated_frame = enhanced_bgr.copy()
            for tid, p_box in person_boxes.items():
                px1, py1, px2, py2 = p_box
                cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (40, 220, 120), 2)
                cv2.putText(
                    annotated_frame,
                    f"ID #{tid}",
                    (px1, max(16, py1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (40, 220, 120),
                    2,
                )
                if tid in bag_map:
                    b_cls, (bx1, by1, bx2, by2), _ = bag_map[tid]
                    cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), (0, 140, 255), 2)
                    cv2.putText(
                        annotated_frame,
                        b_cls,
                        (bx1, max(16, by1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 140, 255),
                        2,
                    )

            occlusion = _occlusion_ratios(person_boxes)
            for tid, p_box in person_boxes.items():
                p_crop_raw = _crop_safe(frame_bgr, p_box)
                p_crop_enh = _crop_safe(enhanced_bgr, p_box)
                sharpness = compute_sharpness(p_crop_enh)
                # Ortusme farkindaligi: baska bir kisinin kutusu bu kutunun belirgin kismini
                # kapliyorsa kesit "kirli"dir (iki kisinin renkleri karisir). Bu kesitler en iyi
                # kesitler arasina ancak temiz kesit yoksa girer (keskinligi 100 kat dusurulur).
                if occlusion.get(tid, 0.0) > self.config.occlusion_overlap_max:
                    sharpness *= 0.01

                if tid not in tracks:
                    tracks[tid] = TrackedPerson(
                        track_id=tid,
                        camera_name=cam_label,
                        video_path=str(path_obj),
                        start_sec=timestamp_sec,
                        end_sec=timestamp_sec,
                    )

                rec = tracks[tid]
                rec.end_sec = max(rec.end_sec, timestamp_sec)
                rec.total_observations += 1
                if night_ir:
                    rec.night_ir_frames += 1

                if sharpness > rec.best_sharpness:
                    rec.best_sharpness = sharpness
                    rec.best_frame_sec = timestamp_sec
                    rec.best_person_box = p_box
                    rec.best_person_crop_raw = p_crop_raw
                    rec.best_person_crop_enhanced = p_crop_enh
                    rec.best_frame_annotated = annotated_frame.copy()
                    rec.best_frame_raw = frame_bgr.copy()
                    rec.best_frame_enhanced = enhanced_bgr.copy()

                # Maintain Top-K sharpest crops (+ optional segmentation mask) for temporal aggregation
                p_mask = person_masks.get(tid)
                rec.top_k_person_crops.append((sharpness, p_crop_enh, p_mask, p_crop_raw))
                rec.top_k_person_crops.sort(key=lambda item: item[0], reverse=True)
                if len(rec.top_k_person_crops) > self.config.top_k_frames:
                    rec.top_k_person_crops.pop()

                if tid in bag_map:
                    b_cls, b_box, b_conf = bag_map[tid]
                    b_crop_raw = _crop_safe(frame_bgr, b_box)
                    b_crop_enh = _crop_safe(enhanced_bgr, b_box)
                    b_sharp = compute_sharpness(b_crop_enh)
                    rec.bag_observations.append(
                        BagObservation(
                            timestamp_sec=timestamp_sec,
                            bag_class=b_cls,
                            bag_box=b_box,
                            confidence=b_conf,
                            crop_raw=b_crop_raw,
                            crop_enhanced=b_crop_enh,
                            sharpness=b_sharp,
                        )
                    )
                    rec.bag_source = "track"
                    if b_sharp > rec.best_bag_sharpness:
                        rec.best_bag_sharpness = b_sharp
                        rec.best_bag_box = b_box
                        rec.best_bag_class = b_cls
                        rec.best_bag_crop_raw = b_crop_raw
                        rec.best_bag_crop_enhanced = b_crop_enh
                    rec.top_k_bag_crops.append((b_sharp, b_crop_enh))
                    rec.top_k_bag_crops.sort(key=lambda item: item[0], reverse=True)
                    if len(rec.top_k_bag_crops) > self.config.top_k_frames:
                        rec.top_k_bag_crops.pop()

            frame_idx += 1

        cap.release()

        kept = [
            tr
            for tr in tracks.values()
            if tr.duration_sec >= self.config.min_track_duration_sec or tr.total_observations >= 2
        ]
        kept.sort(key=lambda t: t.start_sec)

        if self.config.zoom_bag_enabled:
            for tr in kept:
                if not tr.has_explicit_bag:
                    self.zoom_bag_detection(tr)

        elapsed = time.perf_counter() - t0
        stats = VideoIndexStats(
            video_path=str(path_obj),
            camera_name=cam_label,
            video_fps=video_fps,
            total_video_frames=total_frames,
            sampled_frames=sampled_frames,
            motion_passed_frames=motion_passed,
            motion_skipped_frames=motion_skipped,
            tracks_kept=len(kept),
            processing_seconds=elapsed,
            duration_sec=duration_sec,
        )
        return kept, stats
