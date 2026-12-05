"""Gercek verilerden 3 kameralik demo uretir (kontrollu deney + bilinen dogru cevap).

Neden boyle:
  - Kisiler: Market-1501'in GERCEK yaya kesitleri. Her kisinin ozellikleri insan eliyle
    etiketli oldugu icin dogru cevap bilinir. Hedef kisi her kamerada AYNI kisinin FARKLI
    bir gercek kamera goruntusuyle yurur -> Re-ID gercekten sinanir.
  - Zor celdiriciler: hedefe cok benzeyen kisiler (ayni ust renk, ayni canta vb.) eklenir;
    sistem yalniz renkle degil alt giyim tipi, cinsiyet, canta ve Re-ID ile ayirt etmelidir.
  - Kisiyi Market kesitinin kendi arka planindan ayirmak icin GrabCut (graf kesme tabanli
    klasik bolutleme) kullanilir; maske kenarlari yumusatilarak sahneye harmanlanir.
  - Arka planlar: gercek sokak videolarinin ZAMANSAL MEDYANI. Yuruyen insanlar her
    pikselde kisa sure bulundugu icin medyanda kaybolur, bos sahne kalir (klasik yontem).
  - Kameralar: gunduz, sari sodyum lambasi (renk kaymasi), gece IR (siyah-beyaz + gurultu).

Cikti: data/demo_cameras/*.mp4, target_reference.jpg, ground_truth.json

Calistirma: python3 scripts/generate_demo_videos.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEMO_DIR, PROJECT_ROOT

MARKET_TEST = PROJECT_ROOT / "data" / "market1501" / "bounding_box_test"
STREET = PROJECT_ROOT / "data" / "street_cameras"
W, H, FPS, DURATION = 960, 540, 15, 10.0
PERSON_H = 250  # piksel; Market kesiti 128x64 -> yaklasik 2x buyutulur

TARGET = "0075"  # kadin, kirmizi tisort, siyah pantolon, siyah sirt cantasi, kisa sac
TARGET_TEXT = "kırmızı tişörtlü, siyah pantolonlu, sırt çantalı kadın"
# kamera -> (arka plan videosu, isik, [(kimlik, Market kamera no, giris sn, cikis sn, yon, derinlik)])
# derinlik: "yakin" (alt, buyuk) / "uzak" (ust, kucuk). Farkli derinlikteki kisiler kesisirken
# tamamen ust uste binmez; gercek sahnede de insanlar farkli uzakliklardan gecer.
CAMERAS: Dict[str, Tuple[str, str, List[Tuple[str, int, float, float, int, str]]]] = {
    "Kamera_1_DisAlan_Gunduz": ("Street_01_TownCentre_CCTV.avi", "day", [
        ("0004", 2, 0.5, 5.0, +1, "uzak"),   # celdirici: kirmizi ust + sirt cantasi ama ERKEK ve SORTLU
        (TARGET, "0075_c1s1_011526_01", 3.5, 8.8, -1, "yakin"),
        ("0001", 1, 6.0, 9.8, +1, "uzak"),   # celdirici: beyaz ust, beyaz alt
    ]),
    "Kamera_2_Depo_SariIsik": ("Street_09_Worker_Zone.mp4", "sodium", [
        ("0192", 2, 0.3, 4.6, -1, "uzak"),   # celdirici: kirmizi ust, siyah pantolon, kadin ama CANTASIZ
        (TARGET, "0075_c5s1_011751_01", 3.0, 8.0, +1, "yakin"),
        ("0366", 1, 5.5, 9.8, -1, "uzak"),   # celdirici: sari ust, siyah sort
    ]),
    "Kamera_3_Koridor_GeceIR": ("Street_02_Pedestrian_Corridor.mp4", "ir", [
        ("0004", 3, 0.4, 4.4, -1, "uzak"),
        (TARGET, "0075_c4s1_011976_01", 4.6, 9.6, -1, "yakin"),  # sagdan girer (celdirici solda cikar)
    ]),
}
DEPTH = {"yakin": (0.97, 1.0), "uzak": (0.74, 0.70)}  # (ayak hizasi / H, boy carpani)
# Hedefin goruntuleri, tarifte gecen kiyafetin (kirmizi ust, sirt cantasi) GORUNDUGU acilardan
# secildi: tanik da gordugunu tarif eder. Referans foto videolarda KULLANILMAYAN kameradan (c2).
REFERENCE_IMAGE = "0075_c2s1_010726_01"


def market_image(pid: str, cam) -> np.ndarray:
    """Belirli bir dosya adi (str) ya da kimligin o kameradaki en buyuk dosyali kesiti (int)."""
    if isinstance(cam, str):
        return cv2.imread(str(MARKET_TEST / f"{cam}.jpg"))
    paths = sorted(MARKET_TEST.glob(f"{pid}_c{cam}s*.jpg"), key=lambda p: -p.stat().st_size)
    if not paths:
        paths = sorted(MARKET_TEST.glob(f"{pid}_c*.jpg"), key=lambda p: -p.stat().st_size)
    return cv2.imread(str(paths[0]))


def median_background(video: Path, n: int = 40) -> np.ndarray:
    """Videodan esit aralikli n kare al, piksel bazinda medyan -> yuruyenlerden arinmis arka plan."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    frames = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.resize(f, (W, H)))
    cap.release()
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def person_mask(img: np.ndarray) -> np.ndarray:
    """GrabCut ile kisiyi kesitin arka planindan ayir, kenarlari yumusat (alfa maskesi 0..1).

    GrabCut: kutunun disi kesin arka plan kabul edilir; renk dagilimlari (Gauss karisimlari)
    ve komsu pikseller arasi benzerlikten kurulan grafta en kucuk kesim ile on plan bulunur.
    """
    h, w = img.shape[:2]
    # On bilgi: kenar seritleri kesin arka plan, govde ekseni boyunca ince elips kesin kisi,
    # gerisi "muhtemel". Dusuk cozunurlukte koyu pantolon arka plana benzediginde bile
    # bacaklar govde ekseniyle birlikte kalir.
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.40), int(h * 0.49)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    core = np.zeros((h, w), np.uint8)
    cv2.ellipse(core, (w // 2, int(h * 0.52)), (int(w * 0.13), int(h * 0.44)), 0, 0, 360, 1, -1)
    mask[core == 1] = cv2.GC_FGD
    edge = max(2, int(w * 0.04))
    mask[:, :edge] = cv2.GC_BGD
    mask[:, -edge:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # kucuk delikleri kapat
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # kopuk lekeleri sil
    return cv2.GaussianBlur(fg, (7, 7), 0)[..., None]


def apply_light(frame: np.ndarray, light: str, rng: np.random.Generator) -> np.ndarray:
    if light == "sodium":  # sari sokak lambasi: mavi kanal bastirilir, kirmizi/yesil yukselir
        f = frame.astype(np.float32) * np.array([0.55, 0.92, 1.18], np.float32)
        return np.clip(f * 0.85, 0, 255).astype(np.uint8)
    if light == "ir":  # gece IR: renk yok, kontrast dusuk, sensor gurultusu var
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = 0.65 * g + 40 + rng.normal(0, 6, g.shape)
        return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return frame


def render_camera(name: str, bg: np.ndarray, light: str, actors, out_dir: Path) -> List[dict]:
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    sprites = []
    for pid, cam, t0, t1, direction, depth in actors:
        img = market_image(pid, cam)
        foot, size = DEPTH[depth]
        ph = int(PERSON_H * size)
        img = cv2.resize(img, (int(img.shape[1] * ph / img.shape[0]), ph), interpolation=cv2.INTER_CUBIC)
        if direction < 0:
            img = cv2.flip(img, 1)  # sola yuruyen kisi sola baksin
        sprites.append((pid, img, person_mask(img), t0, t1, direction, int(H * foot)))
    sprites.sort(key=lambda sp: sp[-1])  # once uzaktakiler cizilir, yakindakiler onlarin onune

    path = out_dir / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for fi in range(int(DURATION * FPS)):
        t = fi / FPS
        frame = bg.astype(np.float32).copy()
        for pid, img, mask, t0, t1, direction, base_y in sprites:
            if not (t0 <= t <= t1):
                continue
            u = (t - t0) / (t1 - t0)
            x_start, x_end = (-img.shape[1] * 0.3, W - img.shape[1] * 0.7) if direction > 0 else (W - img.shape[1] * 0.7, -img.shape[1] * 0.3)
            x = int(x_start + u * (x_end - x_start))
            y = base_y - img.shape[0] + int(3 * np.sin(t * 9))  # adim ritmiyle hafif sallanma
            x0, x1 = max(0, x), min(W, x + img.shape[1])
            if x1 <= x0:
                continue
            sx0 = x0 - x
            region = frame[y : y + img.shape[0], x0:x1]
            a = mask[:, sx0 : sx0 + (x1 - x0)]
            region[:] = a * img[:, sx0 : sx0 + (x1 - x0)] + (1 - a) * region
        out = apply_light(frame.astype(np.uint8), light, rng)
        cv2.putText(out, f"{name.replace('_', ' ')}  {t:05.2f}s", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (235, 235, 235), 2)
        writer.write(out)
    writer.release()
    return [{"person_id": pid, "start_sec": t0, "end_sec": t1, "is_target": pid == TARGET}
            for pid, _, _, t0, t1, _, _ in sprites]


def generate_demo_suite(output_dir: Path = DEMO_DIR) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.mp4"):
        old.unlink()  # eski sentetik demo videolari
    gt = {"target_id": TARGET, "target_description": TARGET_TEXT, "cameras": {}}
    paths: List[Path] = []
    for i, (name, (video, light, actors)) in enumerate(CAMERAS.items()):
        bg = median_background(STREET / video)
        gt["cameras"][name] = {"order": i, "light": light, "people": render_camera(name, bg, light, actors, output_dir)}
        paths.append(output_dir / f"{name}.mp4")
    ref = market_image(TARGET, REFERENCE_IMAGE)
    cv2.imwrite(str(output_dir / "target_reference.jpg"), ref)
    (output_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths + [output_dir / "target_reference.jpg"]


if __name__ == "__main__":
    for p in generate_demo_suite():
        print("Uretildi:", p)
