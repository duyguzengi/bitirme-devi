"""Central configuration and domain constants for Missing Person Video Search."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_YOLO11_CUSTOM = PROJECT_ROOT / "weights" / "yolo11s_person_bag_best.pt"
_YOLO11S_SEG_PATH = PROJECT_ROOT / "weights" / "yolo11s-seg.pt"
_YOLO11S_PATH = PROJECT_ROOT / "weights" / "yolo11s.pt"
_YOLO11N_PATH = PROJECT_ROOT / "weights" / "yolo11n.pt"
DEFAULT_WEIGHTS_PATH = next(
    (p for p in (_YOLO11_CUSTOM, _YOLO11S_SEG_PATH, _YOLO11S_PATH, _YOLO11N_PATH) if p.exists()),
    _YOLO11N_PATH,
)
DEMO_DIR = PROJECT_ROOT / "data" / "demo_cameras"
OUTPUT_DIR = PROJECT_ROOT / "output"

COCO_PERSON_CLASS = 0
COCO_BAG_CLASSES: Dict[int, str] = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}

# Canonical colors -> Turkish & English token prefixes (stem-friendly)
COLOR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "red": ("kirmizi", "kırmızı", "kizil", "kızıl", "bordo", "red", "crimson", "maroon"),
    "blue": ("mavi", "lacivert", "kot", "denim", "blue", "navy", "cyan"),
    "black": ("siyah", "kara", "black", "dark"),
    "white": ("beyaz", "ak", "white", "cream", "krem"),
    "gray": ("gri", "fume", "füme", "gray", "grey", "silver"),
    "green": ("yesil", "yeşil", "haki", "green", "olive"),
    "yellow": ("sari", "sarı", "hardal", "yellow", "gold"),
    "orange": ("turuncu", "portakal", "orange"),
    "brown": ("kahverengi", "kahve", "taba", "bej", "brown", "tan", "beige"),
    "purple": ("mor", "eflatun", "lila", "purple", "violet"),
    "pink": ("pembe", "fusya", "fuşya", "pink", "magenta"),
}

BAG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "backpack": ("sirt cantasi", "sırt çantası", "sirt cantali", "sırt çantalı", "okul cantasi", "okul çantası", "backpack", "rucksack"),
    "handbag": ("el cantasi", "el çantası", "omuz cantasi", "omuz çantası", "kol cantasi", "kol çantası", "handbag", "tote", "purse"),
    "suitcase": ("bavul", "valiz", "cekcek", "çekçek", "suitcase", "luggage"),
    "any": ("canta", "çanta", "cantali", "çantalı", "bag"),
}

UPPER_GARMENT_TOKENS: Tuple[str, ...] = (
    "ceket", "mont", "kaban", "kazak", "tisort", "tişört", "gomlek", "gömlek",
    "hirka", "hırka", "yelek", "ust", "üst", "sweat", "hoodie", "jacket",
    "coat", "shirt", "sweater", "top", "bluz", "parka",
)

LOWER_GARMENT_TOKENS: Tuple[str, ...] = (
    "pantolon", "kot", "sort", "şort", "etek", "esofman", "eşofman",
    "alt", "pants", "jeans", "trousers", "shorts", "skirt", "joggers",
)

GENDER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "female": ("kadin", "kadın", "bayan", "kiz", "kız", "hanim", "hanım", "woman", "female", "girl", "lady"),
    "male": ("erkek", "bay", "adam", "bey", "oglan", "oğlan", "man", "male", "boy", "guy"),
}

AGE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "child": ("cocuk", "çocuk", "ufaklik", "ufaklık", "bebek", "kucuk", "küçük", "child", "kid"),
    "young": ("genc", "genç", "delikanli", "delikanlı", "young", "teen", "youth"),
    "elderly": ("yasli", "yaşlı", "ihtiyar", "dede", "nine", "teyze", "amca", "elderly", "old", "senior"),
}

HAIR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "blonde": ("sarisin", "sarışın", "sari sacli", "sarı saçlı", "acik sacli", "açık saçlı", "blonde", "blond"),
    "dark": ("esmer", "siyah sacli", "siyah saçlı", "koyu sacli", "koyu saçlı", "kumral", "brunette", "dark-haired"),
}

# Alt giyim tipi (sira onemli: once sort/etek, sonra pantolon)
LOWER_TYPE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "shorts": ("sort", "şort", "bermuda", "shorts"),
    "skirt": ("etek", "elbise", "skirt", "dress"),
    "pants": ("pantolon", "jean", "esofman", "eşofman", "tayt", "pants", "trousers", "jeans"),
}
SLEEVE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "short": ("kisa kollu", "kısa kollu", "kolsuz", "atlet", "short sleeve", "short sleeved"),
    "long": ("uzun kollu", "long sleeve", "long sleeved"),
}
HAIR_LENGTH_ALIASES: Dict[str, Tuple[str, ...]] = {
    "long": ("uzun sacli", "uzun saçlı", "uzun sac", "uzun saç", "long hair", "long haired"),
    "short": ("kisa sacli", "kısa saçlı", "kisa sac", "kısa saç", "short hair", "short haired"),
}
HAT_TOKENS: Tuple[str, ...] = ("sapka", "şapka", "bere", "kep", "hat", "cap", "beanie")
HAT_NEGATIVE_TOKENS: Tuple[str, ...] = ("sapkasiz", "şapkasız", "hatless")
SHOE_TOKENS: Tuple[str, ...] = ("ayakkabi", "ayakkabı", "bot", "cizme", "çizme", "sneaker", "shoe", "boots")

# OpenCV HSV color ranges: list of ((H_min, S_min, V_min), (H_max, S_max, V_max))
# OpenCV H in [0, 179], S in [0, 255], V in [0, 255].
HSV_COLOR_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 70, 50), (10, 255, 255)), ((168, 70, 50), (179, 255, 255))],
    "orange": [((11, 80, 70), (22, 255, 255))],
    "yellow": [((23, 75, 80), (35, 255, 255))],
    "green": [((36, 45, 45), (85, 255, 255))],
    "blue": [((86, 50, 40), (132, 255, 255))],
    "purple": [((133, 45, 45), (154, 255, 255))],
    "pink": [((155, 45, 70), (167, 255, 255))],
    "black": [((0, 0, 0), (179, 255, 58))],
    "white": [((0, 0, 190), (179, 48, 255))],
    "gray": [((0, 0, 59), (179, 48, 189))],
    "brown": [((8, 45, 35), (24, 200, 145))],
}

# Approximate CIELAB (OpenCV 8-bit L:[0..255], A:[0..255], B:[0..255]) centroids
LAB_COLOR_ANCHORS: Dict[str, Tuple[float, float, float]] = {
    "red": (125.0, 188.0, 155.0),
    "orange": (165.0, 165.0, 182.0),
    "yellow": (215.0, 120.0, 195.0),
    "green": (140.0, 92.0, 155.0),
    "blue": (105.0, 132.0, 82.0),
    "purple": (110.0, 162.0, 98.0),
    "pink": (168.0, 168.0, 122.0),
    "black": (28.0, 128.0, 128.0),
    "white": (235.0, 128.0, 128.0),
    "gray": (132.0, 128.0, 128.0),
    "brown": (95.0, 142.0, 150.0),
}


@dataclass
class PipelineConfig:
    """Runtime hyperparameters for preprocessing, tracking, and matching."""

    weights_path: str = str(DEFAULT_WEIGHTS_PATH)
    sample_fps: float = 8.0  # 4 FPS hizli yuruyen kiside ByteTrack izini dogrulayamiyordu (kareler arasi IoU < 0.3)
    detection_conf: float = 0.30
    bag_conf: float = 0.22
    motion_gate_enabled: bool = True
    motion_min_area_ratio: float = 0.0025
    motion_warmup_frames: int = 8
    color_constancy_enabled: bool = True
    night_saturation_threshold: float = 28.0
    association_max_dist_ratio: float = 0.45
    min_track_duration_sec: float = 0.5
    max_frame_gap_sec: float = 1.5
    device: str = "auto"
    reid_enabled: bool = True
    clip_enabled: bool = True
    use_segmentation_mask: bool = True
    # Tam cumle eslestirme (cok dilli CLIP): tarifin tamami tek vektor olarak gorunumle karsilastirilir
    occlusion_overlap_max: float = 0.15  # baska kisiyle bu orandan fazla ortusen kesit "kirli" sayilir
    clip_on_enhanced: bool = True     # CLIP renk duzeltilmis (Gray World + CLAHE) kesitleri gorsun
    route_min_score: float = 0.45     # rotaya girmek icin mutlak alt sinir
    route_rel_to_best: float = 0.70   # ... ve genel en iyi adayin bu orani
    sentence_match_enabled: bool = True
    sentence_weight: float = 0.5      # Yalniz cok dilli CLIP ile kullanilir. Market'te 0 ile 0.5 basabas (mAP 0.607 / 0.604);
                                      # ayristiricinin yakalayamadigi tarifler ("cizgili gomlek") icin kucuk bir emniyet payi
    sentence_z_scale: float = 1.5     # z-skoru -> olasilik: sigmoid(scale * z)
    top_k_frames: int = 5
    # Ikinci asama (ROI-zoom) canta tespiti
    zoom_bag_enabled: bool = True
    zoom_bag_conf: float = 0.25
    # Renk fuzyonu: p = alpha * CLIP + (1 - alpha) * HSV  (Market egitim bolumunde secildi)
    color_fusion_alpha: float = 0.7
    # Re-ID: CLIP kosinus benzerligini [0,1] guvene donusturme araligi.
    # Market-1501 olcumu: CLIP benzerlikleri ~0.90 civarinda sikisik (dogru ilk eslesme
    # medyani 0.905, yanlis 0.904) -> aralik dar ve yuksek tutulmali.
    reid_sim_low: float = 0.85
    reid_sim_high: float = 0.96
    # Kameralar arasi yayilim icin minimum CLIP benzerligi (yalnizca cok guclu benzerlik)
    cross_cam_min_sim: float = 0.94
    color_names: List[str] = field(default_factory=lambda: list(HSV_COLOR_RANGES.keys()))


def resolve_device(requested: str = "auto") -> str:
    """Select best available PyTorch compute device."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
