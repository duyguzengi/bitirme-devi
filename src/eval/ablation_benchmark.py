"""Ablasyon: MOG2 hareket kapisi ve renk sabitligi (Gray World + CLAHE) acik/kapali.

Market-1501 kisilerinden uretilen 3 kamerali demo (data/demo_cameras, dogru cevap
ground_truth.json'da) uzerinde olculur:
  1. Hareket kapisi: atlanan kare orani ve indeksleme suresi.
  2. Renk sabitligi (sari isikli kamera): hedef kisinin skoru, sirasi ve en guclu
     yanlis adaya karsi farki (marj). Marj > 0 ise hedef o kamerada ilk sirada.

Calistirma: python3 src/eval/ablation_benchmark.py
Uctan uca arama/rota dogrulugu icin: python3 src/eval/demo_check.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEMO_DIR, OUTPUT_DIR, PipelineConfig
from src.eval.demo_check import who_is
from src.search.video_searcher import MultiCameraSearcher, VideoSource

SODIUM_LIGHT = "sodium"


def _target_stats(report, cam_name: str, people: List[dict], target: str) -> Dict[str, object]:
    ms = [m for m in report.matches if m.camera_name == cam_name]
    ranked: List[Tuple[str, float]] = [(who_is(m, people), m.total_score) for m in ms]
    t_scores = [s for p, s in ranked if p == target]
    o_scores = [s for p, s in ranked if p != target]
    t = max(t_scores, default=0.0)
    rank = 1 + sum(s > t for _, s in ranked) if t_scores else None
    return {
        "target_score": round(t, 3),
        "target_rank": rank,
        "best_other_score": round(max(o_scores, default=0.0), 3),
        "margin": round(t - max(o_scores, default=0.0), 3),
    }


def run_ablation_suite() -> Dict[str, object]:
    gt = json.loads((DEMO_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    target, query = gt["target_id"], gt["target_description"]
    cams = sorted(gt["cameras"].items(), key=lambda kv: kv[1]["order"])
    base = datetime(2026, 12, 5, 14, 0)
    sources = [VideoSource(str(DEMO_DIR / f"{n}.mp4"), n, base + timedelta(minutes=10 * c["order"])) for n, c in cams]

    # 1. Hareket kapisi. Once bir isinma turu: ilk calisan model yukleme/derleme suresini
    # ustlenir, yoksa sure farki kapidan degil siradan gelir (olculdu: sira degisince fark tersine donuyor).
    MultiCameraSearcher(PipelineConfig()).index_videos(sources[:1])
    s_on = MultiCameraSearcher(PipelineConfig(motion_gate_enabled=True))
    idx_on, st_on = s_on.index_videos(sources)
    s_off = MultiCameraSearcher(PipelineConfig(motion_gate_enabled=False))
    idx_off, st_off = s_off.index_videos(sources)
    sampled = sum(s.sampled_frames for s in st_on)
    skipped = sum(s.motion_skipped_frames for s in st_on)

    # 2. Renk sabitligi: 3 kameranin hepsi indekslenip aranir (gercek kullanimdaki gibi),
    # yalniz sari (sodyum) isikli kameradaki hedef sonucu raporlanir.
    cc_name, cc_cam = next((n, c) for n, c in cams if c.get("light") == SODIUM_LIGHT)
    cc: Dict[str, object] = {"camera": cc_name, "query": query, "target_id": target}
    for label, enabled in (("without_constancy", False), ("with_constancy", True)):
        if enabled:
            s, idx, st = s_on, idx_on, st_on
        else:
            s = MultiCameraSearcher(PipelineConfig(color_constancy_enabled=False))
            idx, st = s.index_videos(sources)
        rep = s.search(idx, st, query, min_score=0.0)
        cc[label] = _target_stats(rep, cc_name, cc_cam["people"], target)

    results = {
        "dataset": "data/demo_cameras (Market-1501 kisileri, ground_truth.json)",
        "ablation_1_motion_gate": {
            "total_sampled_frames": sampled,
            "motion_skipped_frames": skipped,
            "skip_ratio_pct": round(100.0 * skipped / max(1, sampled), 2),
            "time_without_gate_sec": round(sum(s.processing_seconds for s in st_off), 3),
            "time_with_gate_sec": round(sum(s.processing_seconds for s in st_on), 3),
            "tracks_without_gate": len(idx_off),
            "tracks_with_gate": len(idx_on),
        },
        "ablation_2_color_constancy": cc,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "ablation_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_ablation_suite(), indent=2, ensure_ascii=False))
