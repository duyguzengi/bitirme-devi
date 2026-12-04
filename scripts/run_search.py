"""CLI runner for multi-camera missing-person search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, PipelineConfig
from src.search.video_searcher import MultiCameraSearcher, VideoSource


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-camera missing person video search")
    parser.add_argument("--videos", nargs="+", required=True, help="Video file paths")
    parser.add_argument("--query", required=True, help="Natural language description (TR/EN)")
    parser.add_argument("--ref-image", default=None, help="Optional reference person image path")
    parser.add_argument("--min-score", type=float, default=0.35, help="Minimum match score [0..1]")
    parser.add_argument("--out-json", default=str(OUTPUT_DIR / "search_report.json"))
    args = parser.parse_args()

    cfg = PipelineConfig()
    searcher = MultiCameraSearcher(cfg)
    sources = [VideoSource(video_path=v, camera_name=Path(v).stem) for v in args.videos]

    print(f"Indexing {len(sources)} video(s)...")
    indexed, stats = searcher.index_videos(sources)

    ref_img = cv2.imread(args.ref_image) if args.ref_image else None
    report = searcher.search(
        indexed,
        stats,
        query_text=args.query,
        reference_image_bgr=ref_img,
        min_score=args.min_score,
    )

    payload = {
        "query": {
            "raw_text": report.query.raw_text,
            "bag_type": report.query.bag_type,
            "bag_color": report.query.bag_color,
            "upper_color": report.query.upper_color,
            "lower_color": report.query.lower_color,
        },
        "video_stats": [
            {
                "camera_name": s.camera_name,
                "sampled_frames": s.sampled_frames,
                "motion_passed_frames": s.motion_passed_frames,
                "motion_skipped_frames": s.motion_skipped_frames,
                "tracks_kept": s.tracks_kept,
                "processing_seconds": round(s.processing_seconds, 2),
            }
            for s in report.video_stats
        ],
        "matches": [
            {
                "camera_name": m.camera_name,
                "track_id": m.track_id,
                "start_sec": round(m.start_sec, 2),
                "end_sec": round(m.end_sec, 2),
                "total_score": round(m.total_score, 3),
                "score_breakdown": m.score_breakdown,
                "reasons": m.reasons,
                "is_night_ir": m.is_night_ir,
            }
            for m in report.matches
        ],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Found {len(report.matches)} match(es). Saved report to {out_path}")
    for m in report.matches[:10]:
        print(
            f"  - [{m.camera_name}] Track #{m.track_id} | {m.start_sec:.1f}s - {m.end_sec:.1f}s | "
            f"Score: {m.total_score:.1%} | {', '.join(m.reasons)}"
        )


if __name__ == "__main__":
    main()
