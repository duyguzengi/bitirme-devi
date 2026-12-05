"""CLIP ozellikleri uzerine GERCEK etiketli lojistik regresyon (linear probe) egitimi.

Etiketler Market-1501-Attribute'un insan eliyle verilmis etiketleridir.

Adimlar
1. bounding_box_train altindaki her gorsel CLIP ile 512 boyutlu vektore cevrilir
   (CLIP dondurulmus kalir; yalnizca en ustteki dogrusal katman egitilir).
2. Kimliklerin %20'si dogrulama icin ayrilir (ayni kisi iki tarafta olmasin).
3. C in {0.3 ... 100} ve sinif agirligi {yok, dengeli} arasindan dogrulamada en iyisi secilir. Olcut: dengeli
   dogruluk (sinif basina isabet oraninin ortalamasi). Sapka gibi nadir
   ozelliklerde duz dogruluk yaniltir: "kimse sapkali degil" %97 dogru cikar.
4. Her ozellik icin girdi de dogrulamada secilir: yalniz tum-vucut vektoru (512) mu,
   yoksa [tum, ust bolge, alt bolge] (1536) mi. Renklerde bolgeler cok yardim eder;
   sapkada ise (az ornek, cok boyut) asiri ogrenmeye yol acar.
5. Renkler icin HSV fuzyon agirligi alpha da AYNI dogrulama kimliklerinde secilir.
6. Son model tum egitim verisiyle yeniden egitilir ve
   weights/clip_attr_probe_<model>.npz dosyasina yazilir.
7. Re-ID izdusumu: LDA (Fisher), "ayni kisinin goruntuleri yakin, farkli kisiler uzak"
   olacak sekilde dusuk boyutlu bir alt uzay ogrenir. Boyut ve buzulme dogrulama
   kimliklerinde secilir; benzerlik kalibrasyonu da orada olculur.
   -> weights/reid_proj_<model>.npz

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
    ALPHAS, LOWER_VOCAB, MARKET, UPPER_VOCAB, cached_person, hsv_color_probs, load_attrs, parse_name, read_imgs,
    reid_eval,
)
from src.matching.clip_attributes import D, CLIPAttributeModel, probe_path, reid_path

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
    XP = cached_person(clip, "train", paths)  # (N, 1536) = [tum, ust, alt]
    FEATS = {"full": XP[:, :D], "parts": XP}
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
        best = (-1.0, None, None, None, None)  # (dengeli dogruluk, C, sinif agirligi, girdi, model)
        for feat, X in FEATS.items():
            for cw in (None, "balanced"):  # "balanced": nadir sinifin (sapka) hatasi daha pahali
                for c in (0.3, 1.0, 3.0, 10.0, 30.0):
                    clf = LogisticRegression(C=c, class_weight=cw, max_iter=5000).fit(X[tr], y[tr])
                    bacc = float(balanced_accuracy_score(y[va], clf.predict(X[va])))
                    if bacc > best[0]:
                        best = (bacc, c, cw, feat, clf)
        bacc, best_c, best_cw, best_feat, val_clf = best
        X = FEATS[best_feat]
        rec = {"feat": best_feat, "C": best_c, "class_weight": best_cw, "val_balanced_acc": round(bacc, 4),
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
        saved[f"{group}__feat"] = np.array([best_feat])
        saved[f"{group}__labels"] = np.array([labels[k] for k in clf.classes_])
        saved[f"{group}__W"] = clf.coef_.astype(np.float32)
        saved[f"{group}__b"] = clf.intercept_.astype(np.float32)
        report[group] = rec
        print(group, rec)

    out = probe_path(clip.tag)
    np.savez(out, **saved)  # Re-ID adimindan once kaydet
    print("Kaydedildi:", out)

    report["reid"] = train_reid(XP, pids, np.array([parse_name(p)[1] for p in paths]), is_val, clip.tag)
    print("reid", report["reid"])
    (OUTPUT_DIR / f"clip_probe_training_{clip.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _lda_fit(X: np.ndarray, y: np.ndarray, dim: int, shrink: float):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrink).fit(X, y)
    # izdusumden once veri ortalamasi cikarilir: kosinus benzerligi orijine duyarlidir
    return X.mean(axis=0).astype(np.float32), lda.scalings_[:, :dim].astype(np.float32)


def _project(X: np.ndarray, mean: np.ndarray, W: np.ndarray) -> np.ndarray:
    z = (X - mean) @ W
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def train_reid(X: np.ndarray, pids: np.ndarray, cams: np.ndarray, is_val: np.ndarray, tag: str) -> dict:
    """LDA Re-ID izdusumu: boyut/buzulme dogrulama kimliklerinde secilir, kalibrasyon olculur."""
    # dogrulama: her (kimlik, kamera) icin bir sorgu goruntusu; galeri = tum dogrulama goruntuleri
    vi = np.where(is_val)[0]
    _, first = np.unique([f"{pids[i]}_{cams[i]}" for i in vi], return_index=True)
    qi = vi[first]
    best = (-1.0, None, None)
    grid = {}
    for dim in (64, 128, 192):
        for shrink in (0.3, 0.5, 0.7):
            mean, W = _lda_fit(X[~is_val], pids[~is_val], dim, shrink)
            r = reid_eval(_project(X[qi], mean, W), pids[qi], cams[qi], _project(X[vi], mean, W), pids[vi], cams[vi])
            grid[f"d{dim}_s{shrink}"] = {"rank1": r["rank1"], "mAP": r["mAP"]}
            if r["mAP"] > best[0]:
                best = (r["mAP"], dim, shrink)
    _, dim, shrink = best

    # kalibrasyon: secilen izdusumle dogrulamada farkli kameradan ayni/farkli kisi benzerlikleri
    mean, W = _lda_fit(X[~is_val], pids[~is_val], dim, shrink)
    Z = _project(X[vi], mean, W)
    S = Z @ Z.T
    P, C = pids[vi], cams[vi]
    cross = C[:, None] != C[None, :]
    same = (P[:, None] == P[None, :]) & cross
    diff = (P[:, None] != P[None, :]) & cross
    pos, neg = S[same], S[diff]
    low = float(np.percentile(neg, 90))    # yanlis kisilerin %90'i bunun altinda -> olasilik 0
    high = float(np.percentile(pos, 50))   # ayni kisinin tipik benzerligi -> olasilik 1
    cross_thr = float(np.percentile(neg, 99.5))  # kameralar arasi yayilim: yanlis alarm ~%0.5
    calib = np.array([low, high, cross_thr], dtype=np.float32)

    mean, W = _lda_fit(X, pids, dim, shrink)  # son model: tum egitim kimlikleri
    np.savez(reid_path(tag), mean=mean, W=W, calib=calib)
    return {"dim": dim, "shrinkage": shrink, "val_grid": grid,
            "calibration": {"low": round(low, 3), "high": round(high, 3), "cross_cam": round(cross_thr, 3),
                            "pos_median": round(float(np.median(pos)), 3), "neg_median": round(float(np.median(neg)), 3)}}


if __name__ == "__main__":
    main()
