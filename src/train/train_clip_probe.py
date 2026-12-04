"""CLIP ozellikleri uzerine GERCEK etiketli lojistik regresyon (linear probe) egitimi.

Etiketler Market-1501-Attribute'un insan eliyle verilmis etiketleridir.

Adimlar
1. bounding_box_train altindaki her gorsel CLIP ile 512 boyutlu vektore cevrilir
   (CLIP dondurulmus kalir; yalnizca en ustteki dogrusal katman egitilir).
2. Kimliklerin %20'si dogrulama icin ayrilir (ayni kisi iki tarafta olmasin).
3. C in {0.3 ... 100} ve sinif agirligi {yok, dengeli} arasindan dogrulamada en iyisi secilir. Olcut: dengeli
   dogruluk (sinif basina isabet oraninin ortalamasi). Sapka gibi nadir
   ozelliklerde duz dogruluk yaniltir: "kimse sapkali degil" %97 dogru cikar.
4. Renkler icin HSV fuzyon agirligi alpha da AYNI dogrulama kimliklerinde secilir.
5. Son model tum egitim verisiyle yeniden egitilir ve
   weights/clip_attr_probe_<model>.npz dosyasina yazilir.

Calistirma: python3 src/train/train_clip_probe.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import OUTPUT_DIR
from src.eval.market_benchmark import (
    ALPHAS, LOWER_VOCAB, MARKET, UPPER_VOCAB, cached_clip, hsv_color_probs, load_attrs, parse_name, read_imgs,
)
from src.matching.clip_attributes import CLIPAttributeModel, probe_path

# grup adi: (csv sutunu, etiket listesi, tur)   tur: "cat" = metin etiket, "bin" = 0/1 sutun
GROUPS = {
    "upper_color": ("upper_color", UPPER_VOCAB, "cat"),
    "lower_color": ("lower_color", LOWER_VOCAB, "cat"),
    "lower_type": ("lower_type", ["pants", "shorts", "skirt"], "cat"),
    "sleeve": ("sleeve", ["long", "short"], "cat"),
    "hair_length": ("hair_length", ["short", "long"], "cat"),
    "gender": ("female", ["male", "female"], "bin"),
    "hat": ("hat", ["no", "yes"], "bin"),
    "bag_any": ("bag_any", ["no", "yes"], "bin"),
    "backpack": ("backpack", ["no", "yes"], "bin"),
}


def main() -> None:
    clip = CLIPAttributeModel()
    attrs = load_attrs("train")
    paths = sorted(p for p in (MARKET / "bounding_box_train").glob("*.jpg") if parse_name(p)[0] in attrs.index)
    X = cached_clip(clip, "train", paths)
    pids = np.array([parse_name(p)[0] for p in paths])

    rng = np.random.default_rng(0)
    uniq = np.unique(pids)
    val_ids = set(rng.choice(uniq, size=len(uniq) // 5, replace=False))
    is_val = np.array([p in val_ids for p in pids])

    saved, report = {}, {"model": clip.tag, "train_images": int(len(paths)), "train_ids": int(len(uniq))}
    for group, (col, labels, kind) in GROUPS.items():
        raw = attrs.loc[pids, col].values
        y = np.array([labels.index(v) if v in labels else -1 for v in raw]) if kind == "cat" else raw.astype(int)
        ok = y >= 0
        tr, va = ok & ~is_val, ok & is_val
        best = (-1.0, None, None, None)  # (dengeli dogruluk, C, sinif agirligi, model)
        for cw in (None, "balanced"):  # "balanced": nadir sinifin (sapka) hatasi daha pahali
            for c in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
                clf = LogisticRegression(C=c, class_weight=cw, max_iter=5000).fit(X[tr], y[tr])
                bacc = float(balanced_accuracy_score(y[va], clf.predict(X[va])))
                if bacc > best[0]:
                    best = (bacc, c, cw, clf)
        bacc, best_c, best_cw, val_clf = best
        rec = {"C": best_c, "class_weight": best_cw, "val_balanced_acc": round(bacc, 4),
               "val_acc": round(float(val_clf.score(X[va], y[va])), 4), "n": int(ok.sum())}
        if group.endswith("_color"):
            val_imgs = read_imgs([p for p, m in zip(paths, va) if m])
            H = hsv_color_probs(val_imgs, "upper" if group == "upper_color" else "lower", labels)
            P = np.zeros_like(H)
            P[:, val_clf.classes_] = val_clf.predict_proba(X[va])
            scores = {a: float(np.mean((a * P + (1 - a) * H).argmax(1) == y[va])) for a in ALPHAS}
            rec["alpha"] = max(scores, key=scores.get)
            saved[f"{group}__alpha"] = np.array([rec["alpha"]], dtype=np.float32)
        clf = LogisticRegression(C=best_c, class_weight=best_cw, max_iter=5000).fit(X[ok], y[ok])
        saved[f"{group}__labels"] = np.array([labels[k] for k in clf.classes_])
        saved[f"{group}__W"] = clf.coef_.astype(np.float32)
        saved[f"{group}__b"] = clf.intercept_.astype(np.float32)
        report[group] = rec
        print(group, rec)

    out = probe_path(clip.tag)
    np.savez(out, **saved)
    (OUTPUT_DIR / f"clip_probe_training_{clip.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
