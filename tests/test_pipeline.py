"""Unit tests for preprocessing, query parsing, color analysis, association, and Re-ID."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PipelineConfig
from src.matching.clip_attributes import letterbox_rgb
from src.matching.color_analyzer import dominant_color, extract_person_regions, score_region_colors
from src.matching.query_parser import parse_search_query
from src.matching.reid_embedder import VisualReIDEmbedder
from src.preprocessing.color_constancy import (
    compute_sharpness,
    enhance_frame,
    gray_world_white_balance,
    is_night_ir_frame,
)
from src.preprocessing.motion_gate import MotionGate
from src.search.video_searcher import SearchMatch, score_track, select_route
from src.tracking.person_tracker import TrackedPerson, associate_bags_to_persons


class TestPreprocessing(unittest.TestCase):
    def test_motion_gate_skips_static_frames(self) -> None:
        gate = MotionGate(min_area_ratio=0.003, warmup_frames=4)
        bg = np.full((180, 320, 3), 120, dtype=np.uint8)
        for _ in range(6):
            res = gate.evaluate(bg)
        self.assertFalse(res.has_motion)

        moving = bg.copy()
        cv2.rectangle(moving, (100, 40), (160, 150), (20, 30, 220), -1)
        res_move = gate.evaluate(moving)
        self.assertTrue(res_move.has_motion)
        self.assertGreater(res_move.motion_ratio, 0.003)

    def test_night_ir_detection(self) -> None:
        gray_img = np.full((120, 160, 3), 110, dtype=np.uint8)
        is_ir, p95 = is_night_ir_frame(gray_img, saturation_threshold=28.0)
        self.assertTrue(is_ir)
        self.assertLess(p95, 5.0)

        color_img = gray_img.copy()
        cv2.rectangle(color_img, (40, 30), (90, 90), (20, 20, 230), -1)
        is_ir_col, p95_col = is_night_ir_frame(color_img, saturation_threshold=28.0)
        self.assertFalse(is_ir_col)
        self.assertGreater(p95_col, 100.0)

    def test_white_balance_and_sharpness(self) -> None:
        sharp = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(sharp, (20, 20), (80, 80), (255, 255, 255), 3)
        blurred = cv2.GaussianBlur(sharp, (15, 15), 5.0)
        self.assertGreater(compute_sharpness(sharp), compute_sharpness(blurred))

        warm = np.full((100, 100, 3), (60, 140, 220), dtype=np.uint8)
        balanced = gray_world_white_balance(warm)
        enh = enhance_frame(warm)
        self.assertEqual(balanced.shape, warm.shape)
        self.assertEqual(enh.shape, warm.shape)
        # Blue channel should be boosted relative to raw warm cast
        self.assertGreater(float(balanced[:, :, 0].mean()), float(warm[:, :, 0].mean()))


class TestQueryAndMatching(unittest.TestCase):
    def test_turkish_query_parser(self) -> None:
        q = parse_search_query("kırmızı sırt çantalı, siyah ceketli ve mavi kot pantolonlu kişi")
        self.assertEqual(q.bag_type, "backpack")
        self.assertEqual(q.bag_color, "red")
        self.assertEqual(q.upper_color, "black")
        self.assertEqual(q.lower_color, "blue")

    def test_english_query_parser(self) -> None:
        q = parse_search_query("red backpack black jacket blue jeans")
        self.assertEqual(q.bag_type, "backpack")
        self.assertEqual(q.bag_color, "red")
        self.assertEqual(q.upper_color, "black")
        self.assertEqual(q.lower_color, "blue")

    def test_color_analyzer_detects_red_and_blue(self) -> None:
        red_patch = np.full((64, 64, 3), (20, 20, 225), dtype=np.uint8)
        blue_patch = np.full((64, 64, 3), (210, 60, 20), dtype=np.uint8)
        self.assertEqual(dominant_color(red_patch)[0], "red")
        self.assertEqual(dominant_color(blue_patch)[0], "blue")
        self.assertGreater(score_region_colors(red_patch)["red"], 0.7)

    def test_person_region_slicing_and_reid(self) -> None:
        person = np.zeros((200, 90, 3), dtype=np.uint8)
        person[25:95, :] = (25, 25, 30)      # black jacket
        person[95:185, :] = (180, 75, 30)    # blue pants
        regions = extract_person_regions(person)
        self.assertEqual(dominant_color(regions["upper"])[0], "black")
        self.assertEqual(dominant_color(regions["lower"])[0], "blue")

        reid = VisualReIDEmbedder(use_cnn_backbone=False)
        emb1 = reid.embed(person)
        emb2 = reid.embed(cv2.GaussianBlur(person, (3, 3), 0.5))
        other = np.full((200, 90, 3), (220, 220, 220), dtype=np.uint8)
        emb_other = reid.embed(other)
        self.assertGreater(reid.cosine_similarity(emb1, emb2), reid.cosine_similarity(emb1, emb_other))

    def test_turkish_demographic_query_and_analyzer(self) -> None:
        q1 = parse_search_query("kırmızı tişörtlü sarışın genç kadın")
        self.assertEqual(q1.upper_color, "red")
        self.assertEqual(q1.hair_tone, "blonde")
        self.assertEqual(q1.age_group, "young")
        self.assertEqual(q1.gender, "female")

        q2 = parse_search_query("yaşlı esmer erkek")
        self.assertEqual(q2.age_group, "elderly")
        self.assertEqual(q2.hair_tone, "dark")
        self.assertEqual(q2.gender, "male")

        q3 = parse_search_query("mavi çantalı çocuk")
        self.assertEqual(q3.age_group, "child")
        self.assertEqual(q3.bag_color, "blue")

    def test_segmentation_mask_excludes_background_and_clip_prompt(self) -> None:
        # Image is mostly green background, with a pure red foreground person mask in center
        img = np.full((64, 64, 3), (30, 200, 30), dtype=np.uint8)
        img[16:48, 20:44] = (20, 20, 225)
        fg_mask = np.zeros((64, 64), dtype=np.uint8)
        fg_mask[16:48, 20:44] = 1

        masked_scores = score_region_colors(img, center_focus=False, fg_mask=fg_mask)
        self.assertGreater(masked_scores["red"], 0.75)
        self.assertLess(masked_scores["green"], 0.25)

    def test_bag_person_association(self) -> None:
        persons = {1: (50, 40, 130, 240), 2: (300, 40, 380, 240)}
        bags = [
            ("backpack", (58, 85, 105, 145), 0.85),   # belongs to person 1
            ("suitcase", (450, 180, 510, 245), 0.90), # stray bag far away
        ]
        assigned = associate_bags_to_persons(persons, bags)
        self.assertIn(1, assigned)
        self.assertNotIn(2, assigned)
        self.assertEqual(assigned[1][0], "backpack")


def _synthetic_track(upper_bgr, lower_bgr) -> TrackedPerson:
    person = np.full((200, 90, 3), 128, dtype=np.uint8)
    person[25:95, :] = upper_bgr
    person[95:185, :] = lower_bgr
    tr = TrackedPerson(track_id=1, camera_name="cam", video_path="x.mp4", start_sec=0.0, end_sec=2.0)
    tr.total_observations = 3
    tr.best_person_crop_raw = person
    tr.best_person_crop_enhanced = person
    tr.top_k_person_crops = [(1.0, person, None, person)]
    return tr


class TestScoring(unittest.TestCase):
    def test_geometric_mean_rewards_full_match(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)
        tr = _synthetic_track((25, 25, 30), (180, 75, 30))  # siyah ust, mavi alt
        good = score_track(tr, parse_search_query("siyah ceketli, mavi pantolonlu"), None, cfg)
        half = score_track(tr, parse_search_query("siyah ceketli, kırmızı pantolonlu"), None, cfg)
        bad = score_track(tr, parse_search_query("beyaz ceketli, kırmızı pantolonlu"), None, cfg)
        self.assertGreater(good.total_score, half.total_score)
        self.assertGreater(half.total_score, bad.total_score)
        self.assertEqual(good.detected_upper_color, "black")
        self.assertEqual(good.detected_lower_color, "blue")

    def test_night_ir_ignores_colors(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)
        tr = _synthetic_track((25, 25, 30), (180, 75, 30))
        tr.night_ir_frames = 3
        m = score_track(tr, parse_search_query("kırmızı ceketli"), None, cfg)
        self.assertNotIn("upper_color", m.score_breakdown)
        # renk silinmez, "dogrulanamadi" olarak notr 0.5 girer (skor sisirilmesin)
        self.assertEqual(m.score_breakdown["upper_color_ir_bilinmiyor"], 0.5)

    def test_letterbox_keeps_whole_person(self) -> None:
        tall = np.full((128, 64, 3), 255, dtype=np.uint8)
        out = letterbox_rgb(tall, 224)
        self.assertEqual(out.shape, (224, 224, 3))
        # ust ve alt satirlar kisiye ait (beyaz) olmali -> bas/ayak kirpilmamis
        self.assertEqual(int(out[0, 112, 0]), 255)
        self.assertEqual(int(out[223, 112, 0]), 255)
        # yanlar dolgu (gri) olmali
        self.assertEqual(int(out[112, 0, 0]), 124)

    def test_parser_new_clothing_fields(self) -> None:
        q = parse_search_query("uzun saçlı, kısa kollu beyaz tişörtlü, siyah etekli kadın")
        self.assertEqual((q.upper_color, q.lower_color, q.gender), ("white", "black", "female"))
        self.assertEqual((q.lower_type, q.sleeve, q.hair_length), ("skirt", "short", "long"))
        q = parse_search_query("kırmızı şapkalı, gri şortlu, beyaz ayakkabılı erkek")
        self.assertEqual((q.hat, q.hat_color, q.lower_type), (True, "red", "shorts"))
        self.assertEqual((q.lower_color, q.shoe_color, q.gender), ("gray", "white", "male"))
        self.assertIsNone(parse_search_query("siyah ceketli kişi").lower_type)

    def test_parser_suffix_aware_aliases(self) -> None:
        # "beyaz" "bey" ile baslar ama erkek demek degildir; "eteksiz" etek YOK demektir
        self.assertIsNone(parse_search_query("beyaz üstlü kişi").gender)
        self.assertEqual(parse_search_query("bayan").gender, "female")
        self.assertIsNone(parse_search_query("eteksiz kadın").lower_type)
        self.assertEqual(parse_search_query("bermudalı yaşlı erkek").lower_type, "shorts")

    def test_sentence_term_enters_score(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)
        tr = _synthetic_track((25, 25, 30), (180, 75, 30))
        q = parse_search_query("siyah ceketli")
        hi = score_track(tr, q, None, cfg, sentence_p=0.9)
        lo = score_track(tr, q, None, cfg, sentence_p=0.1)
        self.assertIn("sentence_match", hi.score_breakdown)
        self.assertGreater(hi.total_score, lo.total_score)


def _match(cam: str, score: float, start: float, track_id: int = 1) -> SearchMatch:
    return SearchMatch(
        camera_name=cam, video_path=f"{cam}.mp4", track_id=track_id, start_sec=start, end_sec=start + 5,
        best_frame_sec=start, total_score=score, score_breakdown={}, reasons=[], detected_bag_class=None,
        detected_bag_color=None, detected_upper_color=None, detected_lower_color=None, is_night_ir=False,
    )


class TestRoute(unittest.TestCase):
    def test_route_keeps_best_per_camera_in_time_order(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)
        ms = [_match("Cam2", 0.80, 30.0), _match("Cam1", 0.75, 10.0), _match("Cam1", 0.70, 50.0, track_id=2)]
        route = select_route(ms, 0.30, cfg)
        self.assertEqual([(m.camera_name, m.start_sec) for m in route], [("Cam1", 10.0), ("Cam2", 30.0)])

    def test_route_drops_weak_camera_relative_to_best(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)  # route_rel_to_best = 0.70
        # Cam3 adayi mutlak esigi (0.45) geciyor ama en iyinin %70'inin (0.63) altinda -> rotada yok
        ms = [_match("Cam1", 0.90, 5.0), _match("Cam3", 0.55, 20.0)]
        self.assertEqual([m.camera_name for m in select_route(ms, 0.30, cfg)], ["Cam1"])

    def test_route_keeps_weak_camera_if_same_person(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)
        ms = [_match("Cam1", 0.90, 5.0), _match("Cam3", 0.55, 20.0)]
        # tarif zayif ama ogrenilmis Re-ID "ayni kisi" diyorsa rotaya girer
        route = select_route(ms, 0.30, cfg, same_person=lambda a, b: 0.8)
        self.assertEqual([m.camera_name for m in route], ["Cam1", "Cam3"])
        route = select_route(ms, 0.30, cfg, same_person=lambda a, b: 0.1)
        self.assertEqual([m.camera_name for m in route], ["Cam1"])
        # kimligi dogrulanan aday mutlak 0.45 esiginin altinda olsa da (min_score ustunde) girer
        ms = [_match("Cam1", 0.70, 5.0), _match("Cam2", 0.40, 15.0)]
        self.assertEqual(len(select_route(ms, 0.30, cfg, same_person=lambda a, b: 0.9)), 2)
        self.assertEqual(len(select_route(ms, 0.30, cfg, same_person=lambda a, b: 0.2)), 1)

    def test_route_absolute_floor_and_empty(self) -> None:
        cfg = PipelineConfig(clip_enabled=False)  # route_min_score = 0.45
        self.assertEqual(select_route([_match("Cam1", 0.40, 0.0)], 0.30, cfg), [])
        self.assertEqual(select_route([], 0.30, cfg), [])



class TestPersonVectors(unittest.TestCase):
    def test_mean_person_normalizes_each_block(self) -> None:
        from src.matching.clip_attributes import CLIPAttributeModel

        rng = np.random.default_rng(0)
        feats = rng.normal(size=(5, 1536)).astype(np.float32)
        v = CLIPAttributeModel.mean_person(feats)
        self.assertEqual(v.shape, (1536,))
        for k in range(3):  # tum / ust / alt bloklarinin her biri birim uzunlukta
            self.assertAlmostEqual(float(np.linalg.norm(v[k * 512 : (k + 1) * 512])), 1.0, places=4)

    def test_reid_thresholds_fall_back_to_config(self) -> None:
        from src.search.video_searcher import appearance_vectors, reid_thresholds

        cfg = PipelineConfig(clip_enabled=False)
        self.assertEqual(reid_thresholds(None, cfg), (cfg.reid_sim_low, cfg.reid_sim_high, cfg.cross_cam_min_sim))
        tr = _synthetic_track((25, 25, 30), (180, 75, 30))
        tr.clip_embedding = np.ones(512, dtype=np.float32)
        self.assertEqual(appearance_vectors(tr).shape, (512,))
        tr.reid_embedding = np.ones(128, dtype=np.float32)
        self.assertEqual(appearance_vectors(tr).shape, (128,))  # ogrenilmis Re-ID varsa o kullanilir


if __name__ == "__main__":
    unittest.main()
