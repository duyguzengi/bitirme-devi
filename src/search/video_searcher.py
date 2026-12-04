"""Multi-camera video indexing, multi-attribute scoring, and route reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import PipelineConfig, resolve_device
from src.matching.attr_classifier import PedestrianAttributePredictor
from src.matching.clip_matcher import CLIPSemanticMatcher
from src.matching.color_analyzer import (
    dominant_color,
    extract_person_regions,
    score_localized_patch_color,
    score_region_colors,
)
from src.matching.demographic_analyzer import analyze_demographics
from src.matching.query_parser import SearchQuery, parse_search_query
from src.matching.reid_embedder import VisualReIDEmbedder
from src.preprocessing.color_constancy import enhance_frame
from src.tracking.person_tracker import PersonBagTracker, TrackedPerson, VideoIndexStats


@dataclass
class VideoSource:
    """Metadata describing an uploaded or local surveillance video feed."""

    video_path: str
    camera_name: str
    start_time: Optional[datetime] = None


@dataclass
class SearchMatch:
    """Ranked candidate match returned by multi-camera person retrieval."""

    camera_name: str
    video_path: str
    track_id: int
    start_sec: float
    end_sec: float
    best_frame_sec: float
    total_score: float
    score_breakdown: Dict[str, float]
    reasons: List[str]
    detected_bag_class: Optional[str]
    detected_bag_color: Optional[str]
    detected_upper_color: Optional[str]
    detected_lower_color: Optional[str]
    is_night_ir: bool
    absolute_start_time: Optional[datetime] = None
    absolute_end_time: Optional[datetime] = None
    person_crop_raw: Optional[np.ndarray] = None
    person_crop_enhanced: Optional[np.ndarray] = None
    bag_crop_enhanced: Optional[np.ndarray] = None
    frame_annotated: Optional[np.ndarray] = None
    frame_raw: Optional[np.ndarray] = None
    frame_enhanced: Optional[np.ndarray] = None


@dataclass
class SearchReport:
    """Complete multi-camera search output including stats and chronological route."""

    query: SearchQuery
    matches: List[SearchMatch]
    video_stats: List[VideoIndexStats]
    route_timeline: List[SearchMatch] = field(default_factory=list)


def _aggregate_region_colors(
    crops_and_masks: List[Tuple[np.ndarray, Optional[np.ndarray]]],
    region_key: str,
) -> Dict[str, float]:
    """Average region color scores across Top-K sharpest frames (with optional fg mask)."""
    acc: Dict[str, float] = {}
    count = 0
    for crop, mask in crops_and_masks:
        if crop is None or crop.size == 0:
            continue
        regions = extract_person_regions(crop)
        reg = regions.get(region_key)
        reg_mask = None
        if mask is not None and mask.size > 0 and reg is not None:
            h, w = crop.shape[:2]
            if region_key == "upper":
                reg_mask = mask[int(h * 0.14) : int(h * 0.48), max(0, int(w * 0.16)) : min(w, int(w * 0.84))]
            elif region_key == "lower":
                reg_mask = mask[int(h * 0.50) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)]
            else:
                reg_mask = mask[int(h * 0.20) : int(h * 0.62), int(w * 0.10) : int(w * 0.90)]
        sc = score_region_colors(reg, fg_mask=reg_mask)
        for k, v in sc.items():
            acc[k] = acc.get(k, 0.0) + v
        count += 1
    if count == 0:
        return {}
    return {k: v / float(count) for k, v in acc.items()}


def score_track(
    track: TrackedPerson,
    query: SearchQuery,
    reid_embedder: Optional[VisualReIDEmbedder] = None,
    ref_embedding: Optional[np.ndarray] = None,
    attr_predictor: Optional[PedestrianAttributePredictor] = None,
    clip_matcher: Optional[CLIPSemanticMatcher] = None,
    median_video_height: Optional[float] = None,
    use_enhanced: bool = True,
) -> SearchMatch:
    """Score a single TrackedPerson using Top-K temporal aggregation, masks, and CLIP/Re-ID."""
    p_crop = (
        track.best_person_crop_enhanced
        if (use_enhanced and track.best_person_crop_enhanced is not None)
        else track.best_person_crop_raw
    )
    b_crop = (
        track.best_bag_crop_enhanced
        if (use_enhanced and track.best_bag_crop_enhanced is not None)
        else track.best_bag_crop_raw
    )

    if use_enhanced and track.top_k_person_crops:
        crops_and_masks = [(c, m) for _, c, m in track.top_k_person_crops]
    elif p_crop is not None:
        crops_and_masks = [(p_crop, None)]
    else:
        crops_and_masks = []

    top_person_crops = [c for c, _ in crops_and_masks if c is not None and c.size > 0]
    regions = extract_person_regions(p_crop) if p_crop is not None else {}

    upper_scores = _aggregate_region_colors(crops_and_masks, "upper") if crops_and_masks else {}
    lower_scores = _aggregate_region_colors(crops_and_masks, "lower") if crops_and_masks else {}
    if use_enhanced and track.top_k_bag_crops:
        bag_score_list = [score_region_colors(bc) for _, bc in track.top_k_bag_crops]
        bag_scores = {
            k: float(np.mean([s.get(k, 0.0) for s in bag_score_list]))
            for k in bag_score_list[0]
        }
    elif b_crop is not None:
        bag_scores = score_region_colors(b_crop)
    else:
        bag_scores = _aggregate_region_colors(crops_and_masks, "torso_bag") if crops_and_masks else {}

    det_bag_color, _ = dominant_color(b_crop) if b_crop is not None else (None, 0.0)
    det_upper_color, _ = dominant_color(regions["upper"]) if "upper" in regions else (None, 0.0)
    det_lower_color, _ = dominant_color(regions["lower"]) if "lower" in regions else (None, 0.0)

    weighted_terms: List[Tuple[float, float]] = []  # (score, weight)
    breakdown: Dict[str, float] = {}
    reasons: List[str] = []

    night_ir = track.is_night_ir

    # 1) Bag type & explicit bag detection score (with localized torso-bag fallback)
    localized_bag_hit = 0.0
    if query.bag_color is not None and not night_ir and regions:
        localized_bag_hit = score_localized_patch_color(regions.get("torso_bag"), query.bag_color)

    if query.bag_type is not None:
        if track.has_explicit_bag:
            if query.bag_type == "any" or track.best_bag_class == query.bag_type:
                bag_type_score = min(1.0, 0.65 + 0.35 * track.bag_ratio)
                reasons.append(f"Canta tespiti: {track.best_bag_class}")
            else:
                bag_type_score = 0.45
                reasons.append(f"Farkli canta tipi ({track.best_bag_class})")
        elif localized_bag_hit >= 0.45:
            bag_type_score = 0.55
            reasons.append("Sirt/omuz bolgesinde olasi canta rengi")
        else:
            bag_type_score = 0.12
        weighted_terms.append((bag_type_score, 1.1))
        breakdown["bag_presence"] = round(bag_type_score, 3)

    # 2) Bag color score (down-weighted if night-IR grayscale footage)
    if query.bag_color is not None:
        if night_ir:
            b_col_score = 0.50
            reasons.append("Gece IR modu (renk kisiti esnetildi)")
            weighted_terms.append((b_col_score, 0.35))
        else:
            if track.has_explicit_bag:
                b_col_score = bag_scores.get(query.bag_color, 0.0)
            else:
                b_col_score = 0.85 * localized_bag_hit
            if b_col_score >= 0.40:
                reasons.append(f"Canta rengi uyumu ({query.bag_color}: {b_col_score:.0%})")
            weighted_terms.append((b_col_score, 2.2))
        breakdown["bag_color"] = round(b_col_score, 3)

    # 3) Upper & lower clothing color scores
    if query.upper_color is not None:
        if night_ir:
            u_score = 0.50
            weighted_terms.append((u_score, 0.25))
        else:
            u_score = upper_scores.get(query.upper_color, 0.0)
            if u_score >= 0.38:
                reasons.append(f"Ust giyim uyumu ({query.upper_color}: {u_score:.0%})")
            weighted_terms.append((u_score, 1.4))
        breakdown["upper_color"] = round(u_score, 3)

    if query.lower_color is not None:
        if night_ir:
            l_score = 0.50
            weighted_terms.append((l_score, 0.25))
        else:
            l_score = lower_scores.get(query.lower_color, 0.0)
            if l_score >= 0.38:
                reasons.append(f"Alt giyim uyumu ({query.lower_color}: {l_score:.0%})")
            weighted_terms.append((l_score, 1.2))
        breakdown["lower_color"] = round(l_score, 3)

    # 4) General unattached color hints (e.g., "kirmizi giyimli")
    if query.general_colors and not night_ir:
        g_scores = [
            max(
                upper_scores.get(gc, 0.0),
                lower_scores.get(gc, 0.0),
                bag_scores.get(gc, 0.0),
            )
            for gc in query.general_colors
        ]
        avg_g = float(np.mean(g_scores))
        weighted_terms.append((avg_g, 1.2))
        breakdown["general_color"] = round(avg_g, 3)

    # 5) Trained Neural Attribute Classifier boost (averaged over Top-K crops)
    neural_gender_prob: Optional[float] = None
    neural_age_prob: Optional[float] = None
    if attr_predictor is not None and attr_predictor.is_ready and top_person_crops and not night_ir:
        neural_terms = []
        g_preds = []
        a_preds = []
        for c_img in top_person_crops[:3]:
            pred = attr_predictor.predict(c_img)
            if pred is None:
                continue
            per_frame = []
            if query.bag_type is not None:
                per_frame.append(float(pred["bag_present_prob"]))
            if query.bag_color is not None:
                per_frame.append(float(pred["bag_color_probs"].get(query.bag_color, 0.0)))
            if query.upper_color is not None:
                per_frame.append(float(pred["upper_probs"].get(query.upper_color, 0.0)))
            if query.lower_color is not None:
                per_frame.append(float(pred["lower_probs"].get(query.lower_color, 0.0)))
            if per_frame:
                neural_terms.append(float(np.mean(per_frame)))
            if query.gender is not None and "gender_probs" in pred:
                g_preds.append(float(pred["gender_probs"].get(query.gender, 0.5)))
            if query.age_group is not None and "age_probs" in pred:
                a_preds.append(float(pred["age_probs"].get(query.age_group, 0.33)))
        if neural_terms:
            n_score = float(np.mean(neural_terms))
            weighted_terms.append((n_score, 1.3))
            breakdown["neural_attr"] = round(n_score, 3)
        if g_preds:
            neural_gender_prob = float(np.mean(g_preds))
        if a_preds:
            neural_age_prob = float(np.mean(a_preds))

    # 6) Demographic & Hair/Complexion Filters (averaged across Top-K crops)
    if top_person_crops and any([query.gender, query.age_group, query.hair_tone]):
        p_h = (
            (track.best_person_box[3] - track.best_person_box[1])
            if track.best_person_box is not None
            else top_person_crops[0].shape[0]
        )
        demo_list = [
            analyze_demographics(c_img, person_box_height=p_h, median_video_height=median_video_height)
            for c_img in top_person_crops[:3]
        ]
        if query.hair_tone is not None and not night_ir:
            h_score = float(np.mean([d["hair_tone"].get(query.hair_tone, 0.0) for d in demo_list]))
            weighted_terms.append((h_score, 1.3))
            breakdown["hair_tone"] = round(h_score, 3)
            if h_score >= 0.45:
                reasons.append(f"Sac/ten uyumu ({query.hair_tone}: {h_score:.0%})")
        if query.age_group is not None:
            heur_a = float(np.mean([d["age_group"].get(query.age_group, 0.0) for d in demo_list]))
            a_score = (0.65 * neural_age_prob + 0.35 * heur_a) if neural_age_prob is not None else heur_a
            weighted_terms.append((a_score, 1.1))
            breakdown["age_group"] = round(a_score, 3)
            if a_score >= 0.55:
                reasons.append(f"Yas grubu uyumu ({query.age_group}: {a_score:.0%})")
        if query.gender is not None:
            heur_g = float(np.mean([d["gender"].get(query.gender, 0.5) for d in demo_list]))
            g_score = (0.75 * neural_gender_prob + 0.25 * heur_g) if neural_gender_prob is not None else heur_g
            weighted_terms.append((g_score, 0.9))
            breakdown["gender"] = round(g_score, 3)
            if g_score >= 0.55:
                reasons.append(f"Cinsiyet ipucu ({query.gender}: {g_score:.0%})")

    # 7) OpenCLIP zero-shot semantic match across Top-K crops (when available)
    if clip_matcher is not None and clip_matcher.is_ready and top_person_crops and query.has_structured_constraints():
        clip_score = clip_matcher.score_crops(top_person_crops[:3], query)
        weighted_terms.append((clip_score, 1.8))
        breakdown["clip_semantic"] = round(clip_score, 3)
        if clip_score >= 0.62:
            reasons.append(f"CLIP anlamsal eslesme ({clip_score:.0%})")

    # 8) Visual Re-ID score against reference person photo (averaged over Top-K crops)
    if ref_embedding is not None and reid_embedder is not None and top_person_crops:
        sims = [reid_embedder.cosine_similarity(ref_embedding, reid_embedder.embed(c_img)) for c_img in top_person_crops[:3]]
        reid_sim = float(np.mean(sims))
        weighted_terms.append((reid_sim, 2.0))
        breakdown["reid_similarity"] = round(reid_sim, 3)
        if reid_sim >= 0.65:
            reasons.append(f"Gorsel Re-ID benzerligi ({reid_sim:.0%})")

    if weighted_terms:
        total_w = sum(w for _, w in weighted_terms)
        total_score = sum(s * w for s, w in weighted_terms) / max(1e-6, total_w)
    else:
        total_score = 0.5

    return SearchMatch(
        camera_name=track.camera_name,
        video_path=track.video_path,
        track_id=track.track_id,
        start_sec=track.start_sec,
        end_sec=track.end_sec,
        best_frame_sec=track.best_frame_sec,
        total_score=float(np.clip(total_score, 0.0, 1.0)),
        score_breakdown=breakdown,
        reasons=reasons or ["Genel kisi takibi"],
        detected_bag_class=track.best_bag_class,
        detected_bag_color=det_bag_color,
        detected_upper_color=det_upper_color,
        detected_lower_color=det_lower_color,
        is_night_ir=night_ir,
        person_crop_raw=track.best_person_crop_raw,
        person_crop_enhanced=track.best_person_crop_enhanced,
        bag_crop_enhanced=track.best_bag_crop_enhanced,
        frame_annotated=track.best_frame_annotated,
        frame_raw=track.best_frame_raw,
        frame_enhanced=track.best_frame_enhanced,
    )


class MultiCameraSearcher:
    """Indexes multiple camera videos and retrieves ranked matches + route timeline."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.tracker = PersonBagTracker(self.config)
        self.reid = (
            VisualReIDEmbedder(use_cnn_backbone=True, device=resolve_device(self.config.device))
            if self.config.reid_enabled
            else None
        )
        self.attr_predictor = PedestrianAttributePredictor(device=resolve_device(self.config.device))
        self.clip_matcher = (
            CLIPSemanticMatcher(device=resolve_device(self.config.device))
            if self.config.clip_enabled
            else None
        )

    def index_videos(
        self, sources: List[VideoSource]
    ) -> Tuple[List[Tuple[VideoSource, TrackedPerson]], List[VideoIndexStats]]:
        """Process and index all camera streams once so multiple queries run instantly."""
        indexed_tracks: List[Tuple[VideoSource, TrackedPerson]] = []
        all_stats: List[VideoIndexStats] = []

        for src in sources:
            tracks, stats = self.tracker.process_video(src.video_path, camera_name=src.camera_name)
            all_stats.append(stats)
            for tr in tracks:
                indexed_tracks.append((src, tr))

        return indexed_tracks, all_stats

    def search(
        self,
        indexed_tracks: List[Tuple[VideoSource, TrackedPerson]],
        video_stats: List[VideoIndexStats],
        query_text: str,
        reference_image_bgr: Optional[np.ndarray] = None,
        min_score: float = 0.35,
        cross_camera_reid_propagation: bool = True,
    ) -> SearchReport:
        """Score indexed tracks and optionally propagate top Re-ID across bagless cameras."""
        parsed_query = parse_search_query(query_text)
        ref_emb: Optional[np.ndarray] = None
        if reference_image_bgr is not None and self.reid is not None:
            enh_ref = enhance_frame(reference_image_bgr) if self.config.color_constancy_enabled else reference_image_bgr
            ref_emb = self.reid.embed(enh_ref)

        # Compute median pedestrian height per video for child/adult scale cue
        heights_by_cam: Dict[str, List[int]] = {}
        for src, tr in indexed_tracks:
            if tr.best_person_box is not None:
                heights_by_cam.setdefault(src.video_path, []).append(
                    tr.best_person_box[3] - tr.best_person_box[1]
                )
        median_heights = {
            vp: float(np.median(hs)) for vp, hs in heights_by_cam.items() if hs
        }

        # First-pass scoring
        prelim: List[Tuple[VideoSource, TrackedPerson, SearchMatch]] = []
        for src, tr in indexed_tracks:
            m = score_track(
                tr,
                parsed_query,
                reid_embedder=self.reid,
                ref_embedding=ref_emb,
                attr_predictor=self.attr_predictor,
                clip_matcher=self.clip_matcher,
                median_video_height=median_heights.get(src.video_path),
                use_enhanced=self.config.color_constancy_enabled,
            )
            if src.start_time is not None:
                m.absolute_start_time = src.start_time + timedelta(seconds=m.start_sec)
                m.absolute_end_time = src.start_time + timedelta(seconds=m.end_sec)
            prelim.append((src, tr, m))

        # Cross-camera Re-ID propagation: if no reference image was provided, use the
        # strongest visual hit (>0.65) to discover the same person in cameras where
        # they might have removed or hidden the bag.
        if (
            cross_camera_reid_propagation
            and ref_emb is None
            and self.reid is not None
            and prelim
        ):
            top_src, top_tr, top_match = max(prelim, key=lambda x: x[2].total_score)
            if top_match.total_score >= 0.62 and top_tr.best_person_crop_enhanced is not None:
                anchor_emb = self.reid.embed(top_tr.best_person_crop_enhanced)
                updated: List[Tuple[VideoSource, TrackedPerson, SearchMatch]] = []
                for src, tr, m in prelim:
                    if (
                        tr.best_person_crop_enhanced is not None
                        and not (src.video_path == top_src.video_path and tr.track_id == top_tr.track_id)
                    ):
                        tr_emb = self.reid.embed(tr.best_person_crop_enhanced)
                        cross_sim = self.reid.cosine_similarity(anchor_emb, tr_emb)
                        if cross_sim >= 0.72:
                            boosted_score = float(np.clip(0.55 * m.total_score + 0.45 * cross_sim, 0.0, 1.0))
                            if boosted_score > m.total_score:
                                m.total_score = boosted_score
                                m.score_breakdown["cross_cam_reid"] = round(cross_sim, 3)
                                m.reasons.append(
                                    f"Kameralar arasi Re-ID eslesmesi ({top_src.camera_name} -> {cross_sim:.0%})"
                                )
                    updated.append((src, tr, m))
                prelim = updated

        matches = [m for _, _, m in prelim if m.total_score >= min_score]
        matches.sort(key=lambda m: m.total_score, reverse=True)

        # Build chronological movement route from high-confidence matches
        route = [m for m in matches if m.total_score >= max(min_score, 0.50)]
        route.sort(
            key=lambda m: (
                m.absolute_start_time.timestamp() if m.absolute_start_time is not None else m.start_sec,
                m.camera_name,
            )
        )

        return SearchReport(
            query=parsed_query,
            matches=matches,
            video_stats=video_stats,
            route_timeline=route,
        )
