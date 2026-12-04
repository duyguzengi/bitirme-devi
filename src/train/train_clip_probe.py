"""CLIP ozellikleri uzerine GERCEK etiketli lojistik regresyon (linear probe) egitimi.

Eski egitimde etiketler projenin kendi HSV kuralindan uretiliyordu (dairesel).
Burada Market-1501-Attribute'un insan eliyle verilmis etiketleri kullanilir.

Adimlar
1. bounding_box_train altindaki her gorsel CLIP ile 512 boyutlu vektore cevrilir
   (CLIP dondurulmus kalir; yalnizca en ustteki dogrusal katman egitilir).
2. Kimliklerin %20'si dogrulama icin ayrilir (ayni kisi iki tarafta olmasin).
3. C in {0.3 ... 100} arasindan dogrulamada en iyisi secilir.
4. Renkler icin HSV fuzyon agirligi alpha da AYNI dogrulama kimliklerinde secilir
   (p = alpha * probe + (1 - alpha) * HSV). Test verisine dokunulmaz.
5. Son model tum egitim verisiyle yeniden egitilir.
6. Agirliklar weights/clip_attr_probe.npz dosyasina yazilir.

Calistirma: python3 src/train/train_clip_probe.py   (Mac'te ~6 dk, cogu CLIP kodlama)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import OUTPUT_DIR
from src.eval.market_benchmark import (
    ALPHAS, LOWER_VOCAB, MARKET, UPPER_VOCAB, cached_clip, hsv_color_probs, load_attrs, parse_name, read_imgs,
)
from src.matching.clip_attributes import PROBE_WEIGHTS, CLIPAttributeModel

GROUPS = {
    # grup adi: (csv sutunu, etiket listesi)
    "upper_color": ("upper_color", UPPER_VOCAB),
    "lower_color": ("lower_color", LOWER_VOCAB),
    "bag_any": ("bag_any", ["no", "yes"]),
    "backpack": ("backpack", ["no", "yes"]),
    "gender": ("female", ["male", "female"]),
}


def train_paths():
    attrs = load_attrs("train")
    paths = sorted(p for p in (MARKET / "bounding_box_train").glob("*.jpg") if parse_name(p)[0] in attrs.index)
    return attrs, paths


def main() -> None:
    clip = CLIPAttributeModel()
    attrs, paths = train_paths()
    X = cached_clip(clip, "train", paths)
    pids = np.array([parse_name(p)[0] for p in paths])

    rng = np.random.default_rng(0)
    uniq = np.unique(pids)
    val_ids = set(rng.choice(uniq, size=len(uniq) // 5, replace=False))
    is_val = np.array([p in val_ids for p in pids])

    saved, report = {}, {"train_images": int(len(paths)), "train_ids": int(len(uniq))}
    for group, (col, labels) in GROUPS.items():
        raw = attrs.loc[pids, col].values
        if group.endswith("_color"):
            y = np.array([labels.index(v) if v in labels else -1 for v in raw])
        else:
            y = raw.astype(int)
        ok = y >= 0
        best_c, best_acc = None, -1.0
        best_val_clf = None
        for c in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
            clf = LogisticRegression(C=c, max_iter=5000)
            clf.fit(X[ok & ~is_val], y[ok & ~is_val])
            a = float(clf.score(X[ok & is_val], y[ok & is_val]))
            if a > best_acc:
                best_c, best_acc, best_val_clf = c, a, clf
        if group.endswith("_color"):
            vm = ok & is_val
            val_imgs = read_imgs([p for p, m in zip(paths, vm) if m])
            H = hsv_color_probs(val_imgs, "upper" if group == "upper_color" else "lower", labels)
            P = np.zeros_like(H)
            P[:, best_val_clf.classes_] = best_val_clf.predict_proba(X[vm])
            alpha_scores = {al: float(np.mean((al * P + (1 - al) * H).argmax(1) == y[vm])) for al in ALPHAS}
            best_alpha = max(alpha_scores, key=alpha_scores.get)
            saved[f"{group}__alpha"] = np.array([best_alpha], dtype=np.float32)
            report[f"{group}_alpha_search"] = {str(k): round(v, 4) for k, v in alpha_scores.items()}
        clf = LogisticRegression(C=best_c, max_iter=5000).fit(X[ok], y[ok])
        used = [labels[k] for k in clf.classes_] if group.endswith("_color") else labels
        saved[f"{group}__labels"] = np.array(used)
        saved[f"{group}__W"] = clf.coef_.astype(np.float32)
        saved[f"{group}__b"] = clf.intercept_.astype(np.float32)
        report[group] = {"C": best_c, "val_acc_heldout_ids": round(best_acc, 4), "n": int(ok.sum())}
        print(group, report[group])

    np.savez(PROBE_WEIGHTS, **saved)
    (OUTPUT_DIR / "clip_probe_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Kaydedildi:", PROBE_WEIGHTS)


if __name__ == "__main__":
    main()
