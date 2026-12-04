"""Convert Mall Crowd Dataset sequential frames (seq_*.jpg) into CCTV MP4 video segments."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import cv2


def _natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.stem)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def find_mall_frames(input_dir: Path) -> List[Path]:
    """Locate sequential Mall Dataset JPEG frames recursively."""
    frames = [p for p in input_dir.rglob("*.jpg") if "seq_" in p.name.lower()]
    if not frames:
        frames = list(input_dir.rglob("*.jpg"))
    frames.sort(key=_natural_sort_key)
    return frames


def frames_to_videos(
    frames: List[Path],
    output_dir: Path,
    fps: float = 4.0,
    segments: int = 2,
) -> List[Path]:
    """Write ordered frames into N continuous MP4 video segments."""
    if not frames:
        raise FileNotFoundError("No JPEG frames found in the provided Mall Dataset directory.")

    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f"Could not read frame: {frames[0]}")
    h, w = first.shape[:2]

    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = max(1, (len(frames) + segments - 1) // segments)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    created: List[Path] = []

    for seg_idx in range(segments):
        chunk = frames[seg_idx * chunk_size : (seg_idx + 1) * chunk_size]
        if not chunk:
            continue
        out_path = output_dir / f"Mall_AVM_Koridor_{seg_idx + 1:02d}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        for fp in chunk:
            img = cv2.imread(str(fp))
            if img is not None:
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                writer.write(img)
        writer.release()
        created.append(out_path)
        print(f"Created {out_path} ({len(chunk)} frames @ {fps} FPS)")

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Mall Dataset JPG frames to MP4 videos")
    parser.add_argument("--input-dir", required=True, help="Directory containing Mall Dataset frames")
    parser.add_argument("--output-dir", default="data/mall_cameras", help="Output directory for MP4s")
    parser.add_argument("--fps", type=float, default=4.0, help="Output video FPS")
    parser.add_argument("--segments", type=int, default=2, help="Number of camera segments")
    args = parser.parse_args()

    frames = find_mall_frames(Path(args.input_dir))
    print(f"Found {len(frames)} Mall Dataset frames.")
    frames_to_videos(frames, Path(args.output_dir), fps=args.fps, segments=args.segments)


if __name__ == "__main__":
    main()
