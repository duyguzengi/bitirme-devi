"""Streamlit web interface for Multi-Camera Missing Person Forensic Search."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import List

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DEMO_DIR, PROJECT_ROOT, PipelineConfig
from src.search.video_searcher import MultiCameraSearcher, VideoSource

CHARADES_DIR = PROJECT_ROOT / "data" / "charades_v1_480"
STREET_DIR = PROJECT_ROOT / "data" / "street_cameras"


st.set_page_config(
    page_title="Kayıp Kişi Çoklu Kamera Arama Sistemi",
    page_icon="🎥",
    layout="wide",
)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _clock(minutes_after_14: int) -> datetime:
    """Bugun 14:00 + verilen dakika (60'i asinca saate tasar; sira bozulmaz)."""
    return datetime.combine(datetime.today().date(), dt_time(14, 0)) + timedelta(minutes=minutes_after_14)


MAX_SHOWN = 25  # ekranda gosterilen en fazla aday (her birinde video oynatici var)


def main() -> None:
    st.title("🎥 Kayıp Kişi Çoklu Kamera Video Arama & Rota Analizi")
    from src.matching.clip_attributes import default_model_tag

    model_txt = (
        "Çok dilli CLIP (Türkçe tam cümle eşleştirme açık)"
        if default_model_tag() == "mclip"
        else "CLIP ViT-B/32"
    )
    st.caption(
        f"MOG2 Hareket Kapısı + Gray World & CLAHE + YOLO11s & ByteTrack + {model_txt} "
        "(Market-1501 ile eğitilmiş kıyafet/kişi başlıkları) + HSV füzyonu + öğrenilmiş Re-ID"
    )

    with st.sidebar:
        st.header("1. Kamera Kayıtları")
        mode = st.radio(
            "Veri Kaynağı",
            [
                "Gerçek Sokak Kameraları (CCTV)",
                "Charades_v1_480 (AllenAI)",
                "Demo Kameraları Kullan",
                "Kendi Videolarımı Yükle",
            ],
        )

        sources: List[VideoSource] = []
        if mode == "Gerçek Sokak Kameraları (CCTV)":
            street_videos = sorted(
                [p for p in STREET_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")]
            )
            if not street_videos:
                st.info("Gerçek sokak CCTV örnek videoları (~20 MB) henüz indirilmemiş.")
                if st.button("Gerçek Sokak Videolarını İndir"):
                    import subprocess

                    subprocess.run(
                        [sys.executable, str(PROJECT_ROOT / "scripts" / "download_street_videos.py")],
                        check=True,
                    )
                    st.rerun()
            else:
                st.success(f"{len(street_videos)} gerçek sokak kamerası hazır")
                for idx, vp in enumerate(street_videos):
                    sources.append(
                        VideoSource(
                            video_path=str(vp),
                            camera_name=vp.stem,
                            start_time=_clock(idx * 8),
                        )
                    )
        elif mode == "Charades_v1_480 (AllenAI)":
            charades_videos = sorted(CHARADES_DIR.glob("*.mp4"))
            if not charades_videos:
                st.info("AllenAI Charades_v1_480.zip içinden örnek videolar henüz indirilmemiş.")
                if st.button("AllenAI Charades Örneklerini İndir (8 Video)"):
                    import subprocess

                    subprocess.run(
                        [sys.executable, str(PROJECT_ROOT / "scripts" / "download_charades.py"), "--limit", "8"],
                        check=True,
                    )
                    st.rerun()
            else:
                st.success(f"{len(charades_videos)} Charades 480p videosu hazır")
                for idx, vp in enumerate(charades_videos):
                    sources.append(
                        VideoSource(
                            video_path=str(vp),
                            camera_name=f"Charades_{vp.stem}",
                            start_time=_clock(idx * 5),
                        )
                    )
        elif mode == "Demo Kameraları Kullan":
            demo_videos = sorted(DEMO_DIR.glob("*.mp4"))
            if not demo_videos:
                if st.button("Demo Kameralarını Oluştur"):
                    from scripts.generate_demo_videos import generate_demo_suite

                    generate_demo_suite(DEMO_DIR)
                    st.rerun()
            else:
                base_times = [dt_time(14, 5), dt_time(14, 15), dt_time(14, 30)]
                for idx, vp in enumerate(demo_videos):
                    st.success(f"Hazır: {vp.name}")
                    t_val = base_times[idx] if idx < len(base_times) else dt_time(14, 0)
                    sources.append(
                        VideoSource(
                            video_path=str(vp),
                            camera_name=vp.stem,
                            start_time=datetime.combine(datetime.today().date(), t_val),
                        )
                    )
        else:
            uploaded_videos = st.file_uploader(
                "Kamera videolarını seçin (MP4/AVI/MOV)",
                type=["mp4", "avi", "mov", "mkv"],
                accept_multiple_files=True,
            )
            if uploaded_videos:
                tmp_dir = Path(tempfile.gettempdir()) / "missing_person_uploads"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                for idx, uf in enumerate(uploaded_videos):
                    out_p = tmp_dir / uf.name
                    out_p.write_bytes(uf.read())
                    cam_name = st.text_input(f"Kamera Adı ({uf.name})", value=Path(uf.name).stem, key=f"cam_{idx}")
                    cam_time = st.time_input(
                        f"Başlangıç Saati ({uf.name})", value=_clock(idx * 10).time(), key=f"time_{idx}"
                    )
                    sources.append(
                        VideoSource(
                            video_path=str(out_p),
                            camera_name=cam_name,
                            start_time=datetime.combine(datetime.today().date(), cam_time),
                        )
                    )

        st.divider()
        st.header("2. Arama Tarifi & Fotoğraf")
        query_text = st.text_input(
            "Kişi Tarifi (TR / EN)",
            value="uzun saçlı, beyaz tişörtlü, siyah pantolonlu kadın",
        )
        ref_file = st.file_uploader("Opsiyonel Referans Fotoğraf", type=["jpg", "jpeg", "png"])
        ref_bgr = None
        if ref_file is not None:
            file_bytes = np.frombuffer(ref_file.read(), np.uint8)
            ref_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if ref_bgr is not None:
                st.image(_bgr_to_rgb(ref_bgr), caption="Referans Kişi", width=150)

        st.divider()
        st.header("3. Görüntü İşleme Ayarları")
        sample_fps = st.slider("Örnekleme FPS", 2.0, 15.0, 8.0, 1.0)
        motion_gate = st.checkbox("MOG2 Hareket Kapısı (Boş Kare Eleme)", value=True)
        color_constancy = st.checkbox("Gray World + LAB CLAHE Renk Sabitliği", value=True)
        cross_reid = st.checkbox("Kameralar Arası Re-ID Yayılımı", value=True)
        min_score = st.slider("Minimum Eşleşme Skoru", 0.05, 0.85, 0.30, 0.05)

        run_btn = st.button("🔍 Videoları Tara ve Ara", type="primary", width="stretch")

    if run_btn:
        if not sources:
            st.warning("Lütfen önce en az bir video yükleyin veya demo kameralarını oluşturun.")
            return

        cfg = PipelineConfig(
            sample_fps=sample_fps,
            motion_gate_enabled=motion_gate,
            color_constancy_enabled=color_constancy,
            reid_enabled=True,
        )
        searcher = st.session_state.get("searcher")
        if searcher is None or searcher.config != cfg:
            with st.spinner("Modeller yükleniyor (YOLO + CLIP)..."):
                searcher = MultiCameraSearcher(cfg)
            st.session_state["searcher"] = searcher
        cache_key = (
            tuple(s.video_path for s in sources),
            sample_fps,
            motion_gate,
            color_constancy,
        )

        cache = st.session_state.setdefault("index_cache", {})
        if cache_key in cache:
            indexed, stats = cache[cache_key]
            st.toast("Önbellekten anında yüklendi!", icon="⚡")
        else:
            prog = st.progress(0, text="Kamera kayıtları indeksleniyor...")
            indexed = []
            stats = []
            for i, src in enumerate(sources):
                prog.progress(
                    i / max(1, len(sources)),
                    text=f"Kamera {i + 1}/{len(sources)} taranıyor: {src.camera_name}",
                )
                tr_list, st_item = searcher.index_video(src)
                stats.append(st_item)
                for tr in tr_list:
                    indexed.append((src, tr))
            prog.progress(1.0, text="İndeksleme tamamlandı!")
            cache[cache_key] = (indexed, stats)

        report = searcher.search(
            indexed,
            stats,
            query_text=query_text,
            reference_image_bgr=ref_bgr,
            min_score=min_score,
            cross_camera_reid_propagation=cross_reid,
        )
        st.session_state["last_report"] = report

    report = st.session_state.get("last_report")
    if report is None:
        st.info("Soldaki panelden videoları ve tarifi seçip **Videoları Tara ve Ara** butonuna basın.")
        return

    tab_results, tab_route, tab_stats = st.tabs(
        ["🎯 Eşleşme Sonuçları", "🗺️ Olası Hareket Rotası", "📊 Ön İşleme & Hız İstatistikleri"]
    )

    with tab_results:
        st.subheader(f"Bulunan Adaylar ({len(report.matches)})")
        q = report.query
        st.caption(
            f"Çözümlenen Sorgu → Çanta: `{q.bag_type or '-'}` (`{q.bag_color or '-'}`) | "
            f"Üst: `{q.upper_color or '-'}` | Alt: `{q.lower_color or '-'}` | "
            f"Alt tipi: `{q.lower_type or '-'}` | Kol: `{q.sleeve or '-'}` | Saç boyu: `{q.hair_length or '-'}` | "
            f"Şapka: `{'-' if q.hat is None else ('var' if q.hat else 'yok')}` (`{q.hat_color or '-'}`) | "
            f"Ayakkabı: `{q.shoe_color or '-'}` | "
            f"Cinsiyet: `{q.gender or '-'}` | Yaş: `{q.age_group or '-'}` | Saç/Ten: `{q.hair_tone or '-'}`"
        )

        if not report.matches:
            st.warning("Eşik değerin üzerinde eşleşme bulunamadı. Minimum skoru düşürmeyi deneyin.")
        elif len(report.matches) > MAX_SHOWN:
            st.caption(f"En iyi {MAX_SHOWN} aday gösteriliyor (toplam {len(report.matches)}).")
        for idx, m in enumerate(report.matches[:MAX_SHOWN]):
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.2, 2.0, 2.2])
                with c1:
                    if m.person_crop_enhanced is not None:
                        st.image(
                            _bgr_to_rgb(m.person_crop_enhanced),
                            caption=f"Track #{m.track_id} ({m.total_score:.0%})",
                            width="stretch",
                        )
                with c2:
                    st.markdown(f"### {idx + 1}. {m.camera_name}")
                    st.write(
                        f"**Zaman Aralığı:** `{m.start_sec:.1f}s – {m.end_sec:.1f}s` "
                        f"(En net kare: `{m.best_frame_sec:.1f}s`)"
                    )
                    if m.absolute_start_time is not None:
                        st.write(
                            f"**Saat:** `{m.absolute_start_time.strftime('%H:%M:%S')} – "
                            f"{m.absolute_end_time.strftime('%H:%M:%S')}`"
                        )
                    st.write(f"**Gece IR Modu:** `{'Evet' if m.is_night_ir else 'Hayır'}`")
                    st.write("**Nedenler:** " + " • ".join(m.reasons))
                    st.json(m.score_breakdown, expanded=False)
                with c3:
                    if m.frame_annotated is not None:
                        st.image(
                            _bgr_to_rgb(m.frame_annotated),
                            caption=f"Tespit Karesi ({m.best_frame_sec:.1f}s)",
                            width="stretch",
                        )
                    st.video(m.video_path, start_time=int(max(0, m.start_sec)))
                    if m.frame_raw is not None and m.frame_enhanced is not None:
                        with st.expander("Ön İşleme Karşılaştırması (Ham vs. White Balance + CLAHE)"):
                            p1, p2 = st.columns(2)
                            p1.image(_bgr_to_rgb(m.frame_raw), caption="Ham Kare", width="stretch")
                            p2.image(_bgr_to_rgb(m.frame_enhanced), caption="İyileştirilmiş Kare", width="stretch")

    with tab_route:
        st.subheader("Kronolojik Hareket Zaman Çizelgesi")
        if not report.route_timeline:
            st.info("Rota oluşturmak için yeterli güvenilirlikte çoklu kamera eşleşmesi yok.")
        else:
            for step_i, step in enumerate(report.route_timeline, start=1):
                time_str = (
                    step.absolute_start_time.strftime("%H:%M:%S")
                    if step.absolute_start_time
                    else f"{step.start_sec:.1f}s"
                )
                st.markdown(
                    f"**Adım {step_i}:** `{time_str}` → **{step.camera_name}** "
                    f"(Track #{step.track_id}, Skor: `{step.total_score:.0%}`, "
                    f"Süre: `{step.start_sec:.1f}s–{step.end_sec:.1f}s`)"
                )

    with tab_stats:
        st.subheader("Video Bazlı Hareket Kapısı ve Tarama Performansı")
        rows = []
        for s in report.video_stats:
            skip_pct = (s.motion_skipped_frames / max(1, s.sampled_frames)) * 100.0
            rows.append(
                {
                    "Kamera": s.camera_name,
                    "Video Süresi (sn)": round(s.duration_sec, 1),
                    "Örneklenen Kare": s.sampled_frames,
                    "İşlenen Kare": s.motion_passed_frames,
                    "Atlanan Boş Kare": s.motion_skipped_frames,
                    "Boş Kare Tasarrufu (%)": round(skip_pct, 1),
                    "Bulunan Kişi İzi": s.tracks_kept,
                    "İşlem Süresi (sn)": round(s.processing_seconds, 2),
                }
            )
        st.dataframe(rows, width="stretch")


if __name__ == "__main__":
    main()
