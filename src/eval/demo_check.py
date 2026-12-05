"""Demo videolarinda uctan uca dogrulama: sistemin buldugu, bilinen dogru cevapla ayni mi?

data/demo_cameras/ground_truth.json hangi kisinin hangi kamerada hangi saniyelerde
yurudugunu bilir (scripts/generate_demo_videos.py uretir). Bir iz, zaman araligi hedefin
araligiyla en cok ortusen kisiye atanir. Olculenler:
  - kamera basina: o kameradaki en yuksek skorlu iz hedef mi?
  - rota: rotadaki kameralar ve sirasi dogru mu, rotadaki izler hedef mi?

Calistirma: python3 src/eval/demo_check.py ["tarif"]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEMO_DIR, OUTPUT_DIR
from src.search.video_searcher import MultiCameraSearcher, SearchMatch, VideoSource


def who_is(m: SearchMatch, people: List[dict]) -> str:
    """Izi, zaman araligi en cok ortusen gercek kisiye ata."""
    def overlap(p: dict) -> float:
        return max(0.0, min(m.end_sec, p["end_sec"]) - max(m.start_sec, p["start_sec"]))

    best = max(people, key=overlap)
    return best["person_id"] if overlap(best) > 0 else "?"


def main() -> None:
    gt = json.loads((DEMO_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    query = sys.argv[1] if len(sys.argv) > 1 else gt["target_description"]
    target = gt["target_id"]
    cams = sorted(gt["cameras"].items(), key=lambda kv: kv[1]["order"])
    base = datetime(2026, 12, 5, 14, 0)
    sources = [VideoSource(str(DEMO_DIR / f"{name}.mp4"), name, base + timedelta(minutes=10 * c["order"]))
               for name, c in cams]
    searcher = MultiCameraSearcher()
    indexed, stats = searcher.index_videos(sources)
    ref = cv2.imread(str(DEMO_DIR / "target_reference.jpg"))

    report: Dict[str, object] = {"query": query, "target_id": target, "tracks": len(indexed)}
    for mode, ref_img in (("tarif", None), ("tarif+referans_foto", ref)):
        r = searcher.search(indexed, stats, query, reference_image_bgr=ref_img, min_score=0.0)
        per_cam = {}
        for name, c in cams:
            ms = [m for m in r.matches if m.camera_name == name]
            top = ms[0] if ms else None
            per_cam[name] = {
                "top": who_is(top, c["people"]) if top else None,
                "top_score": round(top.total_score, 3) if top else None,
                "ranking": [(who_is(m, c["people"]), round(m.total_score, 3)) for m in ms],
            }
        route = [(m.camera_name, who_is(m, gt["cameras"][m.camera_name]["people"])) for m in r.route_timeline]
        expected = [name for name, c in cams if any(p["is_target"] for p in c["people"])]
        right = sum(p == target for _, p in route)
        report[mode] = {
            "cameras_top1_correct": f"{sum(v['top'] == target for v in per_cam.values())}/{len(cams)}",
            "route": route,
            # kesinlik: rotadaki adimlarin kaci gercekten hedef; kapsama: hedefin goruldugu kameralarin kaci rotada
            "route_precision": f"{right}/{len(route)}",
            "route_recall": f"{right}/{len(expected)}",
            "per_camera": per_cam,
        }
        print(f"== {mode}: kamera top-1 {report[mode]['cameras_top1_correct']} | rota kesinligi "
              f"{report[mode]['route_precision']}, kapsama {report[mode]['route_recall']}: {route}")
        for name, v in per_cam.items():
            print(f"   {name:26s} {v['ranking']}")
    out = OUTPUT_DIR / "demo_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
