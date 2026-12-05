"""CLIP tabanli sifir-atis (zero-shot) yaya oznitelik siniflandirmasi ve Re-ID gomuleri.

Fikir
-----
CLIP, goruntu ve metni ayni 512 boyutlu vektor uzayina tasir. Bir oznitelik grubu
(ornegin ust giyim rengi) icin her secenege bir metin vektoru uretip goruntu
vektoruyle kosinus benzerligine bakariz; bu benzerliklere softmax uygulayarak
"11 rengin hangisi?" sorusuna olasilik dagilimi elde ederiz. Etiketli veriyle
egitim gerekmez; bu yuzden "sahte etiket" (pseudo-label) sorunu da yoktur.

Iki onemli muhendislik detayi:
1. Prompt ensemble: her secenek icin birden fazla cumle ("a person wearing a red
   shirt", "... red jacket" ...) kodlanir ve ortalamasi alinir -> daha kararli.
2. Letterbox: yaya kesitleri uzun-ince (ornegin 128x64). CLIP'in varsayilan
   on-islemesi kare merkez-kirpma yaptigi icin bas ve ayaklari keser. Biz kesiti
   kenarlarini doldurarak kareye tamamlayip sonra 224x224'e olcekleriz.
"""

from __future__ import annotations

from typing import Tuple, Dict, List, Optional, Sequence

import cv2
import numpy as np

from src.config import HSV_COLOR_RANGES, PROJECT_ROOT, resolve_device

COLOR_CLASSES: List[str] = list(HSV_COLOR_RANGES.keys())
# Kullanilabilir modeller: etiket -> (open_clip mimari adi, yerel agirlik dosyasi, indirme etiketi)
# "mclip": cok dilli CLIP. Metin kodlayicisi XLM-RoBERTa (100 dil, Turkce dahil), goruntu
#          kodlayicisi ViT-B/32; LAION-5B ile egitilmis. Turkce tarif dogrudan kodlanabilir.
# "clip_en": yalnizca Ingilizce CLIP ViT-B/32 (LAION-2B).
# Sira = varsayilan tercih. Market-1501 olcumu (output/market_benchmark_*.json):
# oznitelikte iki model basabas; Re-ID'de (referans foto) Ingilizce CLIP belirgin
# ustun (Rank-1 %19,4 vs %12,9). Cok dilli model Turkce tam cumleyi cok daha iyi
# anlar (mAP 0,25 vs 0,10) ama ozniteliklerin uzerine kayda deger kazanc katmadi.
# Cok dilli modeli secmek icin: CLIP_MODEL=mclip
MODEL_SPECS = {
    "clip_en": ("ViT-B-32", PROJECT_ROOT / "weights" / "clip_vit_b32_laion2b.safetensors", "laion2b_s34b_b79k"),
    "mclip": ("xlm-roberta-base-ViT-B-32", PROJECT_ROOT / "weights" / "mclip_xlmr_b32_laion5b.bin", "laion5b_s13b_b90k"),
}


def default_model_tag() -> str:
    """CLIP_MODEL ortam degiskeni (mclip / clip_en) ya da yerelde agirligi olan ilk model."""
    import os

    forced = os.environ.get("CLIP_MODEL")
    if forced in MODEL_SPECS:
        return forced
    for tag, (_, path, _) in MODEL_SPECS.items():
        if path.exists():
            return tag
    return "mclip"


# Bolgesel kesitler: kisi kutusunun ust ve alt kismi ayrica CLIP'ten gecirilir.
# Tum vucut vektoru tek basina ust rengi alta "yansitiyordu"; bolge vektorleri bunu
# azaltir (dogrulamada ust renk 0.74->0.78, alt renk 0.46->0.51 dengeli dogruluk).
PART_REGIONS = {"up": (0.0, 0.55), "low": (0.45, 1.0)}
D = 512  # tek bir CLIP vektorunun boyu; kisi vektoru = [tum, ust, alt] = 3*D


def reid_path(tag: str):
    return PROJECT_ROOT / "weights" / f"reid_proj_{tag}.npz"


def probe_path(tag: str):
    """Her modelin probe dosyasi ayri: iki model de 512 boyut uretir, karisirsa sessizce bozulur."""
    return PROJECT_ROOT / "weights" / f"clip_attr_probe_{tag}.npz"

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# --- Prompt sablonlari -------------------------------------------------------
_UPPER_TEMPLATES = (
    "a photo of a person wearing a {} shirt.",
    "a photo of a person wearing a {} jacket.",
    "a photo of a person wearing a {} top.",
    "a surveillance photo of a pedestrian in a {} upper garment.",
)
_LOWER_TEMPLATES = (
    "a photo of a person wearing {} pants.",
    "a photo of a person wearing {} trousers.",
    "a photo of a person wearing a {} skirt.",
    "a surveillance photo of a pedestrian with {} lower clothing.",
)
_SHOE_COLOR_TEMPLATES = (
    "a photo of a person wearing {} shoes.",
    "a photo of a person wearing {} sneakers.",
)
_HAT_COLOR_TEMPLATES = (
    "a photo of a person wearing a {} hat.",
    "a photo of a person wearing a {} cap.",
)
_BAG_COLOR_TEMPLATES = (
    "a photo of a person carrying a {} bag.",
    "a photo of a person with a {} backpack.",
    "a photo of a person holding a {} handbag.",
)

# Ikili / kategorik gruplar: secenek -> cumle listesi
_GROUP_PROMPTS: Dict[str, Dict[str, Sequence[str]]] = {
    "bag_any": {
        "yes": (
            "a photo of a person carrying a bag.",
            "a photo of a person wearing a backpack.",
            "a photo of a person holding a handbag.",
            "a photo of a person with a shoulder bag.",
        ),
        "no": (
            "a photo of a person carrying nothing.",
            "a photo of a person with empty hands and no bag.",
            "a photo of a person without any bag.",
        ),
    },
    "backpack": {
        "yes": ("a photo of a person wearing a backpack.", "a photo of a person with a rucksack on the back."),
        "no": ("a photo of a person without a backpack.", "a photo of a person with nothing on the back."),
    },
    "gender": {
        "male": ("a photo of a man.", "a surveillance photo of a male pedestrian."),
        "female": ("a photo of a woman.", "a surveillance photo of a female pedestrian."),
    },
    "age": {
        "child": ("a photo of a child.", "a photo of a little kid walking."),
        "young": ("a photo of a young adult.", "a photo of a teenager."),
        "adult": ("a photo of a middle-aged adult.",),
        "elderly": ("a photo of an elderly person.", "a photo of an old person with gray hair."),
    },
    "hair": {
        "blonde": ("a photo of a person with blonde hair.",),
        "dark": ("a photo of a person with dark hair.", "a photo of a person with black hair."),
    },
    "lower_type": {
        "pants": ("a photo of a person wearing long pants.", "a photo of a person wearing jeans.",
                  "a photo of a person wearing trousers."),
        "shorts": ("a photo of a person wearing shorts.", "a photo of a person in short pants showing the legs."),
        "skirt": ("a photo of a person wearing a skirt.", "a photo of a person wearing a dress."),
    },
    "sleeve": {
        "short": ("a photo of a person wearing a short-sleeved t-shirt.", "a photo of a person with bare arms."),
        "long": ("a photo of a person wearing a long-sleeved shirt.", "a photo of a person wearing a jacket."),
    },
    "hair_length": {
        "short": ("a photo of a person with short hair.",),
        "long": ("a photo of a person with long hair.", "a photo of a woman with long hair."),
    },
    "hat": {
        "yes": ("a photo of a person wearing a hat.", "a photo of a person wearing a cap."),
        "no": ("a photo of a person without a hat.", "a photo of a person with bare head."),
    },
}


def letterbox_rgb(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Kesiti oranini bozmadan kareye tamamla (gri dolgu) ve size x size RGB dondur."""
    h, w = bgr.shape[:2]
    scale = size / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 124, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class CLIPAttributeModel:
    """CLIP ViT-B/32 ile oznitelik olasiliklari ve gorsel Re-ID gomuleri uretir."""

    def __init__(self, tag: Optional[str] = None, device: str = "auto") -> None:
        self.tag = tag or default_model_tag()
        model_name, local_path, hub_tag = MODEL_SPECS[self.tag]
        pretrained = str(local_path) if local_path.exists() else hub_tag
        self.multilingual = self.tag == "mclip"
        self.device = resolve_device(device)
        self._model = None
        self._tokenizer = None
        self._logit_scale = 100.0
        self._text_heads: Dict[str, Dict[str, object]] = {}
        self._probes: Dict[str, Dict[str, object]] = self._load_probes()
        self._reid: Optional[Dict[str, np.ndarray]] = self._load_reid()
        try:
            import open_clip
            import torch

            model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            self._model = model.eval().to(self.device)
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._logit_scale = float(model.logit_scale.exp().item())
            with torch.no_grad():
                self._build_text_heads()
        except Exception as exc:  # open_clip yoksa veya agirlik indirilemezse
            print(f"[CLIP] devre disi: {exc}")
            self._model = None

    # ------------------------------------------------------------------ setup
    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def _encode_texts(self, sentences: Sequence[str]) -> np.ndarray:
        import torch

        tokens = self._tokenizer(list(sentences)).to(self.device)
        feat = self._model.encode_text(tokens).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()

    def _class_vector(self, sentences: Sequence[str]) -> np.ndarray:
        """Prompt ensemble: cumle vektorlerinin ortalamasi, sonra yeniden normalize."""
        v = self._encode_texts(sentences).mean(axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    def _build_text_heads(self) -> None:
        def color_head(templates: Sequence[str]) -> Dict[str, object]:
            mat = np.stack([self._class_vector([t.format(c) for t in templates]) for c in COLOR_CLASSES])
            return {"labels": list(COLOR_CLASSES), "W": mat}

        self._text_heads["upper_color"] = color_head(_UPPER_TEMPLATES)
        self._text_heads["lower_color"] = color_head(_LOWER_TEMPLATES)
        self._text_heads["bag_color"] = color_head(_BAG_COLOR_TEMPLATES)
        self._text_heads["shoe_color"] = color_head(_SHOE_COLOR_TEMPLATES)
        self._text_heads["hat_color"] = color_head(_HAT_COLOR_TEMPLATES)
        for group, options in _GROUP_PROMPTS.items():
            labels = list(options.keys())
            mat = np.stack([self._class_vector(options[k]) for k in labels])
            self._text_heads[group] = {"labels": labels, "W": mat}

    def _load_probes(self) -> Dict[str, Dict[str, object]]:
        """npz icinde her grup icin: <grup>__labels, <grup>__W (K,512), <grup>__b (K,)."""
        path = probe_path(self.tag)
        if not path.exists():
            return {}
        data = np.load(path, allow_pickle=False)
        groups = {k.split("__")[0] for k in data.files}
        return {
            g: {
                "labels": [str(x) for x in data[f"{g}__labels"]],
                "W": data[f"{g}__W"],
                "b": data[f"{g}__b"],
                "alpha": float(data[f"{g}__alpha"][0]) if f"{g}__alpha" in data.files else None,
                # "full": yalniz tum-vucut vektoru, "parts": [tum, ust, alt] (dogrulamada secildi)
                "feat": str(data[f"{g}__feat"][0]) if f"{g}__feat" in data.files else "full",
            }
            for g in groups
        }

    def _load_reid(self) -> Optional[Dict[str, np.ndarray]]:
        """Market egitim kimlikleriyle ogrenilmis LDA izdusumu + benzerlik kalibrasyonu."""
        path = reid_path(self.tag)
        if not path.exists():
            return None
        data = np.load(path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    @property
    def has_reid(self) -> bool:
        return self._reid is not None

    def reid_embed(self, person_feats: np.ndarray) -> Optional[np.ndarray]:
        """[tum, ust, alt] kisi vektorlerini kimlik ayirt eden alt uzaya izdusur (N, d)."""
        if self._reid is None or person_feats is None or person_feats.shape[-1] != 3 * D:
            return None
        z = (np.atleast_2d(person_feats) - self._reid["mean"]) @ self._reid["W"]
        return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    def reid_calibration(self) -> Optional[Tuple[float, float, float]]:
        """(low, high, cross): benzerligi olasiliga tasima araligi ve kameralar arasi esik."""
        if self._reid is None:
            return None
        c = self._reid["calib"]
        return float(c[0]), float(c[1]), float(c[2])

    def fusion_alpha(self, group: str) -> Optional[float]:
        """Egitimde dogrulama kimliklerinde secilen CLIP-probe / HSV fuzyon agirligi."""
        probe = self._probes.get(group)
        return None if probe is None else probe.get("alpha")  # type: ignore[return-value]

    @property
    def probe_groups(self) -> List[str]:
        return sorted(self._probes)

    def probe_probs(self, image_feats: np.ndarray, group: str) -> Optional[List[Dict[str, float]]]:
        """Egitilmis lojistik regresyon basligiyla olasiliklar (yoksa None)."""
        probe = self._probes.get(group)
        if probe is None or len(image_feats) == 0:
            return None
        labels: List[str] = probe["labels"]  # type: ignore[assignment]
        W = np.asarray(probe["W"])
        if W.shape[1] > image_feats.shape[1]:
            return None  # bolgesel vektor gerekiyor ama yalniz tum-vucut verildi
        z = image_feats[:, : W.shape[1]] @ W.T + np.asarray(probe["b"])
        if len(labels) == 2 and z.shape[1] == 1:  # ikili: sigmoid
            p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
            probs = np.stack([1 - p1, p1], axis=1)
        else:
            z = z - z.max(axis=1, keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=1, keepdims=True)
        return [{lb: float(p) for lb, p in zip(labels, row)} for row in probs]

    def best_probs(self, image_feats: np.ndarray, group: str) -> List[Dict[str, float]]:
        """Egitilmis baslik varsa onu, yoksa sifir-atis tahmini kullan.

        Probe'un sozlugunde olmayan bir renk sorulursa (ornegin Market'te 'orange'
        etiketi yok) o renk icin sifir-atis olasiligi doldurulur.
        """
        zero = self.attribute_probs(image_feats, group)
        probe = self.probe_probs(image_feats, group)
        if probe is None:
            return zero
        return [{**z, **p} for z, p in zip(zero, probe)]

    def encode_text(self, sentences: Sequence[str]) -> np.ndarray:
        """Serbest cumleleri (cok dilli modelde Turkce dahil) L2-normalize vektore cevir."""
        import torch

        if not self.is_ready or len(sentences) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        with torch.no_grad():
            return self._encode_texts(sentences).astype(np.float32)

    # -------------------------------------------------------------- inference
    def encode_images(self, crops_bgr: Sequence[np.ndarray], batch_size: int = 128) -> np.ndarray:
        """BGR kesitlerden L2-normalize CLIP goruntu vektorleri (N, 512)."""
        import torch

        if not self.is_ready or len(crops_bgr) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        out: List[np.ndarray] = []
        for i in range(0, len(crops_bgr), batch_size):
            batch = []
            for c in crops_bgr[i : i + batch_size]:
                if c is None or c.size == 0:
                    c = np.zeros((8, 4, 3), dtype=np.uint8)
                rgb = letterbox_rgb(c).astype(np.float32) / 255.0
                batch.append(((rgb - _CLIP_MEAN) / _CLIP_STD).transpose(2, 0, 1))
            x = torch.from_numpy(np.stack(batch)).to(self.device)
            with torch.no_grad():
                f = self._model.encode_image(x).float()
                f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def encode_person(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Her kesit icin [tum vucut, ust bolge, alt bolge] CLIP vektorleri (N, 3*512)."""
        full = self.encode_images(crops_bgr)
        parts = [full]
        for a, b in PART_REGIONS.values():
            parts.append(self.encode_images([c[int(a * c.shape[0]) : max(int(a * c.shape[0]) + 1, int(b * c.shape[0]))]
                                             for c in crops_bgr]))
        return np.hstack(parts)

    @staticmethod
    def mean_person(feats: np.ndarray) -> Optional[np.ndarray]:
        """Birden cok kesitin kisi vektorunu ortala; her 512'lik blok ayri normalize edilir."""
        if feats is None or len(feats) == 0:
            return None
        v = np.atleast_2d(feats).mean(axis=0).reshape(-1, D)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return v.reshape(-1).astype(np.float32)

    def attribute_probs(
        self,
        image_feats: np.ndarray,
        group: str,
        restrict_to: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, float]]:
        """Her goruntu icin bir gruptaki seceneklerin softmax olasiliklari.

        restrict_to: yalnizca bu seceneklerle kapali-kume siniflandirma yap
        (ornegin veri setinde 'orange' etiketi yoksa onu disarida birak).
        """
        head = self._text_heads[group]
        labels: List[str] = list(head["labels"])  # type: ignore[arg-type]
        W: np.ndarray = head["W"]  # type: ignore[assignment]
        if restrict_to is not None:
            keep = [i for i, lb in enumerate(labels) if lb in restrict_to]
            labels = [labels[i] for i in keep]
            W = W[keep]
        logits = self._logit_scale * (image_feats[:, :D] @ W.T)  # sifir-atis: tum-vucut vektoru
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return [{lb: float(p) for lb, p in zip(labels, row)} for row in probs]

    @staticmethod
    def mean_embedding(feats: np.ndarray) -> Optional[np.ndarray]:
        """Bir izin (track) Top-K kesit vektorlerinin ortalamasi -> tek kimlik vektoru."""
        if feats is None or len(feats) == 0:
            return None
        v = feats.mean(axis=0)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
