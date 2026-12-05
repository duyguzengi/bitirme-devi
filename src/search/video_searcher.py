"""Coklu kamera indeksleme, olasiliksal oznitelik skorlama ve rota cikarimi.

Skorlama mantigi (her aday iz / track icin):
  1. Sorgudaki her kisit icin bir OLASILIK hesaplanir:
       ust/alt renk : alpha * CLIP + (1 - alpha) * HSV        (fuzyon)
       canta        : CLIP linear probe, YOLO canta kaniti varsa yukari cekilir
       canta rengi  : CLIP sifir-atis (+ canta kesiti varsa HSV)
       alt giyim tipi (pantolon/sort/etek), kol boyu, sac boyu, sapka,
       cinsiyet     : CLIP linear probe (Market-1501 gercek etiketleriyle egitildi)
       ayakkabi/sapka rengi, yas : CLIP sifir-atis
       TAM CUMLE    : cok dilli CLIP, Turkce tarifin tamami tek vektor; adaylar
                      arasinda z-skoruna cevrilip sigmoid ile olasiliga donusur
       referans foto: CLIP gomulesi kosinus benzerligi -> [0,1]
     Agirliklar ATTR_WEIGHTS'te: kiyafet ve kisi ozellikleri canta kadar (ya da
     daha cok) onemlidir; canta tarifin yalnizca bir parcasidir.
  2. Toplam skor = agirlikli GEOMETRIK ortalama = exp( sum w*log p / sum w ).
     Bu bir "yumusak VE"dir: bir kisit kesin uyusmuyorsa (p~0.02) toplam skor
     dusuk kalir; aritmetik ortalamadaki gibi baska bir yuksek terim onu
     telafi edemez.
  3. Gece IR (siyah-beyaz) goruntude renk kisitlari hesaba katilmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import PipelineConfig, resolve_device
from src.matching.clip_attributes import COLOR_CLASSES, CLIPAttributeModel
from src.matching.color_analyzer import dominant_color, extract_person_regions, score_region_colors
from src.matching.query_parser import SearchQuery, parse_search_query
from src.tracking.person_tracker import PersonBagTracker, TrackedPerson, VideoIndexStats


# Her kisitin geometrik ortalamadaki agirligi. Market-1501 testinde olculen
# dogruluklarla uyumlu: guvenilir ozellik -> yuksek agirlik.
ATTR_WEIGHTS: Dict[str, float] = {
    "upper_color": 1.0, "lower_color": 1.0, "general_color": 0.8,
    "lower_type": 0.9, "gender": 0.8, "hat": 0.8, "hair_length": 0.7, "sleeve": 0.6,
    "bag": 0.8, "bag_color": 0.6, "shoe_color": 0.5, "hat_color": 0.5,
    "age_group": 0.5, "hair_tone": 0.5, "reid_similarity": 1.5,
}
_TR_ATTR = {
    "pants": "pantolon", "shorts": "şort", "skirt": "etek", "long": "uzun", "short": "kısa",
    "male": "erkek", "female": "kadın",
}
_SENTENCE_DECOYS = [
    "siyah montlu, mavi kot pantolonlu erkek", "beyaz tişörtlü, siyah etekli kadın",
    "kırmızı üstlü, gri şortlu kişi", "sırt çantalı, uzun saçlı kadın",
    "şapkalı, yeşil ceketli erkek", "sarı elbiseli kadın", "lacivert takım elbiseli adam",
    "pembe kazaklı, beyaz pantolonlu kız",
]


def sentence_probabilities(
    clip: Optional[CLIPAttributeModel], query_text: str, tracks: List[TrackedPerson], z_scale: float
) -> Dict[int, float]:
    """Tam Turkce cumle <-> iz gomulesi benzerligini adaylar arasinda olasiliga cevir.

    Ham kosinus degerleri (~0.1-0.3) tek basina anlamsizdir; onemli olan bir izin
    DIGERLERINE gore cumleye ne kadar daha yakin oldugudur. Bu yuzden z-skoru
    alinir: p = sigmoid(z_scale * z). Az iz varsa dagilim, ayni izlerin rastgele
    baska tariflere benzerlikleriyle genisletilir.
    """
    if clip is None or not clip.is_ready or not clip.multilingual or not query_text.strip():
        return {}
    embs = [(id(t), t.clip_embedding) for t in tracks if t.clip_embedding is not None]
    if not embs:
        return {}
    E = np.stack([e for _, e in embs])
    sims = E @ clip.encode_text([query_text])[0]
    ref = sims
    if len(sims) < 8:
        ref = np.concatenate([sims, (E @ clip.encode_text(_SENTENCE_DECOYS).T).ravel()])
    z = (sims - ref.mean()) / (ref.std() + 1e-6)
    p = 1.0 / (1.0 + np.exp(-z_scale * z))
    return {k: float(v) for (k, _), v in zip(embs, p)}


@dataclass
class VideoSource:
    """Bir kamera kaydinin yolu, adi ve (varsa) gercek baslangic saati."""

    video_path: str
    camera_name: str
    start_time: Optional[datetime] = None


@dataclass
class SearchMatch:
    """Siralanmis aday eslesme."""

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
    """Arama ciktisi: tum adaylar, video istatistikleri, kronolojik rota."""

    query: SearchQuery
    matches: List[SearchMatch]
    video_stats: List[VideoIndexStats]
    route_timeline: List[SearchMatch] = field(default_factory=list)


_EPS = 1e-4
_TR = {
    "black": "siyah", "white": "beyaz", "red": "kirmizi", "purple": "mor", "yellow": "sari", "gray": "gri",
    "blue": "mavi", "green": "yesil", "brown": "kahverengi", "pink": "pembe", "orange": "turuncu",
}


def _hsv_probs(crops_and_masks: List[Tuple[np.ndarray, Optional[np.ndarray]]], region: str) -> Dict[str, float]:
    """Top-K kesitte klasik HSV+LAB renk skorlarinin ortalamasi, olasiliga normalize."""
    acc = np.zeros(len(COLOR_CLASSES), dtype=np.float64)
    n = 0
    for crop, mask in crops_and_masks:
        if crop is None or crop.size == 0:
            continue
        reg = extract_person_regions(crop)[region]
        reg_mask = None
        if mask is not None and mask.size > 0:
            h, w = crop.shape[:2]
            reg_mask = (
                mask[int(h * 0.14) : int(h * 0.48), int(w * 0.16) : int(w * 0.84)]
                if region == "upper"
                else mask[int(h * 0.50) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)]
            )
        sc = score_region_colors(reg, fg_mask=reg_mask)
        acc += np.array([sc[c] for c in COLOR_CLASSES])
        n += 1
    if n == 0:
        return {c: 1.0 / len(COLOR_CLASSES) for c in COLOR_CLASSES}
    v = acc / n + _EPS
    v /= v.sum()
    return dict(zip(COLOR_CLASSES, v.tolist()))


def compute_track_embedding(track: TrackedPerson, clip: CLIPAttributeModel) -> None:
    """Izin Top-K HAM kesitlerini CLIP'ten gecir, ortalama vektoru izde sakla."""
    if not clip.is_ready or track.clip_embedding is not None:
        return
    raws = [item[3] for item in track.top_k_person_crops if item[3] is not None and item[3].size > 0]
    if not raws and track.best_person_crop_raw is not None:
        raws = [track.best_person_crop_raw]
    track.clip_embedding = clip.mean_embedding(clip.encode_images(raws)) if raws else None


def score_track(
    track: TrackedPerson,
    query: SearchQuery,
    clip: Optional[CLIPAttributeModel],
    cfg: PipelineConfig,
    ref_embedding: Optional[np.ndarray] = None,
    use_enhanced: bool = True,
    sentence_p: Optional[float] = None,
) -> SearchMatch:
    """Tek bir izi sorguya gore olasiliksal olarak skorla."""
    terms: List[Tuple[str, float, float]] = []  # (ad, olasilik, agirlik)
    reasons: List[str] = []
    night_ir = track.is_night_ir

    crops_and_masks = (
        [(c, m) for _, c, m, _ in track.top_k_person_crops]
        if use_enhanced
        else [(r, m) for _, _, m, r in track.top_k_person_crops]
    )
    emb = track.clip_embedding[None, :] if (clip is not None and track.clip_embedding is not None) else None

    def clip_group(group: str) -> Optional[Dict[str, float]]:
        return clip.best_probs(emb, group)[0] if emb is not None else None

    # ---- 1) Ust / alt giyim rengi: CLIP + HSV fuzyonu
    upper_p, lower_p = None, None
    for key, region, label in (("upper_color", "upper", "Ust giyim"), ("lower_color", "lower", "Alt giyim")):
        hsv = _hsv_probs(crops_and_masks, region)
        cp = clip_group(key)
        learned = clip.fusion_alpha(key) if clip is not None else None
        a = (learned if learned is not None else cfg.color_fusion_alpha) if cp is not None else 0.0
        fused = {c: a * (cp.get(c, 0.0) if cp else 0.0) + (1 - a) * hsv[c] for c in COLOR_CLASSES}
        if key == "upper_color":
            upper_p = fused
        else:
            lower_p = fused
        target = getattr(query, key)
        if target is None:
            continue
        if night_ir:
            reasons.append(f"Gece IR: {label.lower()} rengi degerlendirilmedi")
            continue
        p = fused[target]
        terms.append((key, p, ATTR_WEIGHTS[key]))
        if p >= 0.35:
            reasons.append(f"{label} {_TR.get(target, target)} ({p:.0%})")

    # ---- 2) Canta varligi: CLIP + YOLO kaniti
    if query.bag_type is not None:
        group = "backpack" if query.bag_type == "backpack" else "bag_any"
        cp = clip_group(group)
        p = cp["yes"] if cp else 0.5
        if track.has_explicit_bag:
            yolo_p = 0.6 + 0.4 * min(1.0, track.bag_ratio * 2) if track.bag_source == "track" else 0.7
            if query.bag_type not in ("any", track.best_bag_class):
                yolo_p *= 0.6  # farkli tur canta
            p = max(p, yolo_p)
            src = "yakinlastirma" if track.bag_source == "zoom" else "takip"
            reasons.append(f"YOLO canta: {track.best_bag_class} ({src})")
        terms.append(("bag_presence", p, ATTR_WEIGHTS["bag"]))
        if p >= 0.5 and not track.has_explicit_bag:
            reasons.append(f"CLIP canta olasiligi ({p:.0%})")

    # ---- 3) Canta rengi
    if query.bag_color is not None and not night_ir:
        cp = clip_group("bag_color")
        p = cp[query.bag_color] if cp else 1.0 / len(COLOR_CLASSES)
        if track.best_bag_crop_enhanced is not None:
            hsv_bag = score_region_colors(track.best_bag_crop_enhanced)
            v = np.array([hsv_bag[c] for c in COLOR_CLASSES]) + _EPS
            p = 0.5 * p + 0.5 * float(v[COLOR_CLASSES.index(query.bag_color)] / v.sum())
        terms.append(("bag_color", p, ATTR_WEIGHTS["bag_color"]))
        if p >= 0.35:
            reasons.append(f"Canta rengi {_TR.get(query.bag_color, query.bag_color)} ({p:.0%})")

    # ---- 4) Rolu belirsiz renkler ("kirmizi giyimli"): ust veya alttan buyugu
    if query.general_colors and not night_ir and upper_p and lower_p:
        for gc in query.general_colors:
            terms.append((f"general_{gc}", max(upper_p[gc], lower_p[gc]), ATTR_WEIGHTS["general_color"]))

    # ---- 5) Kiyafet tipi ve kisi ozellikleri: CLIP (probe varsa probe)
    hat_target = None if query.hat is None else ("yes" if query.hat else "no")
    if query.hat_color is not None:
        hat_target = "yes"  # "kirmizi sapkali" sapka varligini da ima eder
    person_attrs = (
        ("lower_type", "lower_type", query.lower_type, "Alt giyim tipi"),
        ("sleeve", "sleeve", query.sleeve, "Kol boyu"),
        ("hair_length", "hair_length", query.hair_length, "Saç boyu"),
        ("hat", "hat", hat_target, "Şapka"),
        ("gender", "gender", query.gender, "Cinsiyet"),
        ("age_group", "age", query.age_group, "Yaş"),
        ("hair_tone", "hair", query.hair_tone, "Saç rengi"),
    )
    for name, group, target, label in person_attrs:
        cp = clip_group(group)
        if target is None or cp is None or target not in cp:
            continue
        p = cp[target]
        terms.append((name, p, ATTR_WEIGHTS[name]))
        if p >= 0.6:
            reasons.append(f"{label}: {_TR_ATTR.get(target, target)} ({p:.0%})")

    # ---- 5b) Ayakkabi / sapka rengi: CLIP sifir-atis (kucuk bolgeler, dusuk agirlik)
    for name, group, target, label in (("shoe_color", "shoe_color", query.shoe_color, "Ayakkabı"),
                                       ("hat_color", "hat_color", query.hat_color, "Şapka rengi")):
        cp = clip_group(group)
        if target is None or cp is None or night_ir or target not in cp:
            continue
        p = cp[target]
        terms.append((name, p, ATTR_WEIGHTS[name]))
        if p >= 0.35:
            reasons.append(f"{label} {_TR.get(target, target)} ({p:.0%})")

    # ---- 5c) Tam cumle eslestirme (cok dilli CLIP)
    if sentence_p is not None and cfg.sentence_match_enabled and cfg.sentence_weight > 0:
        terms.append(("sentence_match", sentence_p, cfg.sentence_weight))
        if sentence_p >= 0.7:
            reasons.append(f"Tarifin tamamı görüntüyle uyumlu ({sentence_p:.0%})")

    # ---- 6) Referans fotograf: CLIP gomulesi kosinus benzerligi
    if ref_embedding is not None and track.clip_embedding is not None:
        sim = float(np.dot(ref_embedding, track.clip_embedding))
        p = float(np.clip((sim - cfg.reid_sim_low) / (cfg.reid_sim_high - cfg.reid_sim_low), 0.0, 1.0))
        terms.append(("reid_similarity", p, ATTR_WEIGHTS["reid_similarity"]))
        if p >= 0.6:
            reasons.append(f"Referans fotograf benzerligi (cos={sim:.2f})")

    if terms:
        tw = sum(w for _, _, w in terms)
        total = float(np.exp(sum(w * np.log(max(p, _EPS)) for _, p, w in terms) / tw))
    else:
        total = 0.0

    det_upper = max(upper_p, key=upper_p.get) if upper_p else None
    det_lower = max(lower_p, key=lower_p.get) if lower_p else None
    det_bag_color = dominant_color(track.best_bag_crop_enhanced)[0] if track.best_bag_crop_enhanced is not None else None

    return SearchMatch(
        camera_name=track.camera_name,
        video_path=track.video_path,
        track_id=track.track_id,
        start_sec=track.start_sec,
        end_sec=track.end_sec,
        best_frame_sec=track.best_frame_sec,
        total_score=float(np.clip(total, 0.0, 1.0)),
        score_breakdown={name: round(p, 3) for name, p, _ in terms},
        reasons=reasons or ["Genel kisi takibi"],
        detected_bag_class=track.best_bag_class,
        detected_bag_color=det_bag_color,
        detected_upper_color=det_upper,
        detected_lower_color=det_lower,
        is_night_ir=night_ir,
        person_crop_raw=track.best_person_crop_raw,
        person_crop_enhanced=track.best_person_crop_enhanced,
        bag_crop_enhanced=track.best_bag_crop_enhanced,
        frame_annotated=track.best_frame_annotated,
        frame_raw=track.best_frame_raw,
        frame_enhanced=track.best_frame_enhanced,
    )


class MultiCameraSearcher:
    """Kameralari bir kez indeksler; her yeni sorgu aninda calisir."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.tracker = PersonBagTracker(self.config)
        self.clip = CLIPAttributeModel(device=resolve_device(self.config.device)) if self.config.clip_enabled else None

    def index_video(self, src: VideoSource) -> Tuple[List[TrackedPerson], VideoIndexStats]:
        """Tek kamerayi isle: takip + canta + her iz icin CLIP gomulesi."""
        tracks, stats = self.tracker.process_video(src.video_path, camera_name=src.camera_name)
        if self.clip is not None and self.clip.is_ready:
            for tr in tracks:
                compute_track_embedding(tr, self.clip)
        return tracks, stats

    def index_videos(
        self, sources: List[VideoSource]
    ) -> Tuple[List[Tuple[VideoSource, TrackedPerson]], List[VideoIndexStats]]:
        indexed: List[Tuple[VideoSource, TrackedPerson]] = []
        all_stats: List[VideoIndexStats] = []
        for src in sources:
            tracks, stats = self.index_video(src)
            all_stats.append(stats)
            indexed.extend((src, tr) for tr in tracks)
        return indexed, all_stats

    def search(
        self,
        indexed_tracks: List[Tuple[VideoSource, TrackedPerson]],
        video_stats: List[VideoIndexStats],
        query_text: str,
        reference_image_bgr: Optional[np.ndarray] = None,
        min_score: float = 0.30,
        cross_camera_reid_propagation: bool = True,
    ) -> SearchReport:
        """Tum izleri skorla, kameralar arasi Re-ID ile genislet, rotayi cikar."""
        query = parse_search_query(query_text)
        ref_emb = None
        if reference_image_bgr is not None and self.clip is not None and self.clip.is_ready:
            ref_emb = self.clip.mean_embedding(self.clip.encode_images([reference_image_bgr]))

        if self.clip is not None and self.clip.is_ready:
            for _, tr in indexed_tracks:
                compute_track_embedding(tr, self.clip)
        sent_p = (
            sentence_probabilities(self.clip, query_text, [tr for _, tr in indexed_tracks], self.config.sentence_z_scale)
            if self.config.sentence_match_enabled
            else {}
        )

        scored: List[Tuple[VideoSource, TrackedPerson, SearchMatch]] = []
        for src, tr in indexed_tracks:
            m = score_track(
                tr, query, self.clip, self.config, ref_emb, self.config.color_constancy_enabled, sent_p.get(id(tr))
            )
            if src.start_time is not None:
                m.absolute_start_time = src.start_time + timedelta(seconds=m.start_sec)
                m.absolute_end_time = src.start_time + timedelta(seconds=m.end_sec)
            scored.append((src, tr, m))

        # Kameralar arasi yayilim: en guclu adayin gorunumune cok benzeyen izler,
        # tarifin bir kismi gorunmese de (ornegin canta arkada kaldiysa) yukari cekilir.
        if cross_camera_reid_propagation and ref_emb is None and scored:
            a_src, a_tr, a_m = max(scored, key=lambda x: x[2].total_score)
            if a_m.total_score >= 0.5 and a_tr.clip_embedding is not None:
                for src, tr, m in scored:
                    if tr is a_tr or tr.clip_embedding is None or src.video_path == a_src.video_path:
                        continue
                    sim = float(np.dot(a_tr.clip_embedding, tr.clip_embedding))
                    if sim >= self.config.cross_cam_min_sim:
                        boosted = 0.5 * m.total_score + 0.5 * a_m.total_score * sim
                        if boosted > m.total_score:
                            m.total_score = float(boosted)
                            m.score_breakdown["cross_cam_reid"] = round(sim, 3)
                            m.reasons.append(f"Kameralar arasi Re-ID ({a_src.camera_name}, cos={sim:.2f})")

        matches = sorted((m for _, _, m in scored if m.total_score >= min_score), key=lambda m: -m.total_score)

        route = select_route(matches, min_score, self.config)
        return SearchReport(query=query, matches=matches, video_stats=video_stats, route_timeline=route)


def select_route(matches: List[SearchMatch], min_score: float, config: PipelineConfig) -> List[SearchMatch]:
    """Rota: her kamerada en iyi aday, zamana gore sirali.

    Bir kameranin adayi hem mutlak esigi (route_min_score) hem de genel en iyi adayin
    route_rel_to_best oranini gecmeli: kisi o kamerada hic yoksa oradaki "en iyi" aday
    baska biridir ve genelde belirgin sekilde zayiftir.
    """
    top = max((m.total_score for m in matches), default=0.0)
    route_min = max(min_score, config.route_min_score, config.route_rel_to_best * top)
    best_per_cam: Dict[str, SearchMatch] = {}
    for m in sorted(matches, key=lambda m: -m.total_score):
        if m.total_score >= route_min and m.camera_name not in best_per_cam:
            best_per_cam[m.camera_name] = m
    return sorted(
        best_per_cam.values(),
        key=lambda m: m.absolute_start_time.timestamp() if m.absolute_start_time else m.start_sec,
    )
