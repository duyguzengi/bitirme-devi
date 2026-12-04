"""Ablation benchmark evaluating Motion Gate, Color Constancy, and Multi-Attribute+ReID."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.generate_demo_videos import generate_demo_suite
from src.config import DEMO_DIR, OUTPUT_DIR, PipelineConfig
from src.search.video_searcher import MultiCameraSearcher, VideoSource


def run_ablation_suite() -> Dict[str, object]:
    """Run controlled ablations on the 3-camera demo benchmark."""
    if not (DEMO_DIR / "Camera_01_Meydan_Gunduz.mp4").exists():
        generate_demo_suite(DEMO_DIR)

    cam1 = DEMO_DIR / "Camera_01_Meydan_Gunduz.mp4"
    cam2 = DEMO_DIR / "Camera_02_Sokak_SariIsik.mp4"
    cam3 = DEMO_DIR / "Camera_03_Istasyon_GeceIR.mp4"
    sources = [
        VideoSource(str(cam1), "Camera_01_Meydan"),
        VideoSource(str(cam2), "Camera_02_Sokak_SariIsik"),
        VideoSource(str(cam3), "Camera_03_Istasyon_GeceIR"),
    ]

    # 1. Motion Gate Ablation (OFF vs ON)
    cfg_no_gate = PipelineConfig(motion_gate_enabled=False, color_constancy_enabled=True, sample_fps=4.0)
    searcher_no_gate = MultiCameraSearcher(cfg_no_gate)
    _, stats_no_gate = searcher_no_gate.index_videos(sources)

    cfg_gate = PipelineConfig(motion_gate_enabled=True, color_constancy_enabled=True, sample_fps=4.0)
    searcher_gate = MultiCameraSearcher(cfg_gate)
    indexed_gate, stats_gate = searcher_gate.index_videos(sources)

    # 2. Color Constancy Ablation on warm-lit Camera 2 (OFF vs ON)
    cfg_no_cc = PipelineConfig(motion_gate_enabled=True, color_constancy_enabled=False, sample_fps=4.0)
    searcher_no_cc = MultiCameraSearcher(cfg_no_cc)
    indexed_no_cc, stats_no_cc = searcher_no_cc.index_videos([sources[1]])
    rep_no_cc = searcher_no_cc.search(
        indexed_no_cc, stats_no_cc, query_text="kırmızı sırt çantalı, siyah ceketli kişi", min_score=0.0
    )

    rep_with_cc = searcher_gate.search(
        [item for item in indexed_gate if item[0].camera_name == "Camera_02_Sokak_SariIsik"],
        [stats_gate[1]],
        query_text="kırmızı sırt çantalı, siyah ceketli kişi",
        min_score=0.0,
    )

    # 3. Multi-Attribute + Cross-Camera Re-ID across all 3 cameras
    rep_full = searcher_gate.search(
        indexed_gate,
        stats_gate,
        query_text="kırmızı sırt çantalı, siyah ceketli, mavi pantolonlu kişi",
        min_score=0.35,
        cross_camera_reid_propagation=True,
    )

    total_sampled = sum(s.sampled_frames for s in stats_gate)
    total_skipped = sum(s.motion_skipped_frames for s in stats_gate)
    time_no_gate = sum(s.processing_seconds for s in stats_no_gate)
    time_gate = sum(s.processing_seconds for s in stats_gate)

    results = {
        "ablation_1_motion_gate": {
            "total_sampled_frames": total_sampled,
            "motion_skipped_frames": total_skipped,
            "skip_ratio_pct": round((total_skipped / max(1, total_sampled)) * 100.0, 2),
            "time_without_gate_sec": round(time_no_gate, 3),
            "time_with_gate_sec": round(time_gate, 3),
        },
        "ablation_2_color_constancy_cam2": {
            "top_score_without_constancy": round(rep_no_cc.matches[0].total_score, 3) if rep_no_cc.matches else 0.0,
            "top_score_with_constancy": round(rep_with_cc.matches[0].total_score, 3) if rep_with_cc.matches else 0.0,
        },
        "ablation_3_full_multicamera_search": {
            "total_matches": len(rep_full.matches),
            "cameras_matched": sorted({m.camera_name for m in rep_full.matches}),
            "matches": [
                {
                    "camera": m.camera_name,
                    "track_id": m.track_id,
                    "interval_sec": [round(m.start_sec, 2), round(m.end_sec, 2)],
                    "score": round(m.total_score, 3),
                    "night_ir": m.is_night_ir,
                    "reasons": m.reasons,
                }
                for m in rep_full.matches
            ],
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / "ablation_report.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_ablation_suite()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
