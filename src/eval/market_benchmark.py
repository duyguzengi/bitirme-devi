"""Market-1501 (+ Market-1501-Attribute) uzerinde GERCEK etiketli degerlendirme.

Uc deney:
  A) Oznitelik dogrulugu (query gorselleri, 3368 adet): ust renk, alt renk,
     canta var mi, sirt cantasi, cinsiyet.
     Yontemler: eski HSV kurali, eski CNN (sahte etiketle egitilmis), eski cinsiyet
     sezgisi, CLIP sifir-atis, HSV+CLIP fuzyonu.
  B) Turkce tarifle kimlik arama: "kirmizi ustlu, siyah pantolonlu, cantali kisi"
     gibi sorgular uretip parse_search_query'den gecirir; 750 test kimligini
     siralar ve mAP / Rank-1 / Rank-5 olcer.
  C) Kameralar arasi Re-ID: standart Market protokolu (ayni kimlik + ayni kamera
     galeriden cikarilir), HSV serit tanimlayici vs CLIP gomulesi.

Fuzyon agirligi (alpha) EGITIM bolumunde secilir, TEST bolumunde raporlanir.

Calistirma:  python3 src/eval/market_benchmark.py
Cikti:       output/market_benchmark.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import OUTPUT_DIR, PROJECT_ROOT
from src.matching.clip_attributes import CLIPAttributeModel
from src.matching.color_analyzer import extract_person_regions, score_region_colors
from src.matching.query_parser import parse_search_query
from src.matching.reid_embedder import VisualReIDEmbedder

MARKET = PROJECT_ROOT / "data" / "market1501"
CACHE = OUTPUT_DIR / "cache"
UPPER_VOCAB = ["black", "white", "red", "purple", "yellow", "gray", "blue", "green"]
LOWER_VOCAB = ["black", "white", "pink", "purple", "yellow", "gray", "blue", "green", "brown"]
TR_COLOR = {
    "black": "siyah", "white": "beyaz", "red": "kırmızı", "purple": "mor", "yellow": "sarı",
    "gray": "gri", "blue": "mavi", "green": "yeşil", "brown": "kahverengi", "pink": "pembe",
}
ALPHAS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


# --------------------------------------------------------------------- data
def parse_name(p: Path) -> Tuple[str, int]:
    """'0002_c3s1_000076_00.jpg' -> ('0002', 3)."""
    pid, rest = p.name.split("_", 1)
    return pid, int(rest[1])


def load_attrs(split: str) -> pd.DataFrame:
    csv = MARKET / f"attributes_{split}.csv"
    if not csv.exists():
        from scripts.prepare_market_attributes import build_attributes_df

        build_attributes_df(MARKET / "market_attribute.mat", split=split).to_csv(csv, index=False)
    df = pd.read_csv(csv, dtype={"person_id": str}).fillna("")
    df["bag_any"] = ((df.backpack + df.bag + df.handbag) > 0).astype(int)
    df["female"] = df.gender.astype(int)  # prepare script: 1 = kadin
    return df.set_index("person_id")


def read_imgs(paths: Sequence[Path]) -> List[np.ndarray]:
    return [cv2.imread(str(p)) for p in paths]


# ----------------------------------------------------------------- features
def hsv_color_probs(imgs: Sequence[np.ndarray], region: str, vocab: Sequence[str]) -> np.ndarray:
    """Klasik HSV+LAB renk skorlarini sozluk uzerinde normalize edip olasiliga cevir."""
    out = np.zeros((len(imgs), len(vocab)), dtype=np.float32)
    for i, im in enumerate(imgs):
        sc = score_region_colors(extract_person_regions(im)[region])
        v = np.array([sc[c] for c in vocab], dtype=np.float32) + 1e-4
        out[i] = v / v.sum()
    return out


def clip_probs(model: CLIPAttributeModel, F: np.ndarray, group: str, vocab: Sequence[str] | None) -> np.ndarray:
    rows = model.attribute_probs(F, group, restrict_to=vocab)
    keys = list(vocab) if vocab is not None else list(rows[0].keys())
    return np.array([[r[k] for k in keys] for r in rows], dtype=np.float32)


def cached_clip(model: CLIPAttributeModel, name: str, paths: Sequence[Path]) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"clip_{name}.npy"
    if f.exists():
        arr = np.load(f).astype(np.float32)
        if len(arr) == len(paths):
            return arr
    t0 = time.time()
    feats = []
    for i in range(0, len(paths), 1024):
        feats.append(model.encode_images(read_imgs(paths[i : i + 1024])))
        print(f"  [CLIP] {name}: {min(i + 1024, len(paths))}/{len(paths)}  ({time.time() - t0:.0f}s)")
    arr = np.concatenate(feats)
    np.save(f, arr.astype(np.float16))
    return arr


def acc(probs: np.ndarray, gt_idx: np.ndarray) -> float:
    return float(np.mean(probs.argmax(1) == gt_idx))


# ---------------------------------------------------------------- metrics
def average_precision(ranked_relevant: np.ndarray) -> float:
    hits = np.where(ranked_relevant)[0]
    if len(hits) == 0:
        return 0.0
    return float(np.mean((np.arange(len(hits)) + 1) / (hits + 1)))


def reid_eval(qF, qpid, qcam, gF, gpid, gcam) -> Dict[str, float]:
    sims = qF @ gF.T
    aps, r1, r5, r10 = [], 0, 0, 0
    pos_top, neg_top = [], []
    for i in range(len(qF)):
        valid = ~((gpid == qpid[i]) & (gcam == qcam[i])) & (gpid != "-1")
        s = sims[i, valid]
        rel = gpid[valid] == qpid[i]
        order = np.argsort(-s)
        rel_sorted = rel[order]
        if not rel_sorted.any():
            continue
        first = int(np.argmax(rel_sorted))
        r1 += first < 1
        r5 += first < 5
        r10 += first < 10
        aps.append(average_precision(rel_sorted))
        (pos_top if rel_sorted[0] else neg_top).append(float(s[order[0]]))
    n = len(aps)
    return {
        "rank1": round(r1 / n, 4), "rank5": round(r5 / n, 4), "rank10": round(r10 / n, 4),
        "mAP": round(float(np.mean(aps)), 4), "queries": n,
        "top1_sim_when_correct_median": round(float(np.median(pos_top)), 4) if pos_top else None,
        "top1_sim_when_wrong_median": round(float(np.median(neg_top)), 4) if neg_top else None,
    }


# --------------------------------------------------------------------- main
def main() -> None:
    t_all = time.time()
    clip = CLIPAttributeModel()
    assert clip.is_ready, "CLIP yuklenemedi"
    test_attr, train_attr = load_attrs("test"), load_attrs("train")
    results: Dict[str, object] = {"model": "CLIP ViT-B/32 (laion2b) zero-shot", "device": clip.device}

    # ---------------- fuzyon agirligini EGITIM bolumunde sec (kimlik basina 1 gorsel)
    all_tr = sorted(p for p in (MARKET / "bounding_box_train").glob("*.jpg") if parse_name(p)[0] in train_attr.index)
    all_trF = cached_clip(clip, "train", all_tr)
    seen, keep = set(), []
    for i, p in enumerate(all_tr):
        if parse_name(p)[0] not in seen:
            seen.add(parse_name(p)[0])
            keep.append(i)
    tr_paths = [all_tr[i] for i in keep]
    tr_imgs = read_imgs(tr_paths)
    trF = all_trF[keep]
    best_alpha: Dict[str, float] = {}
    for region, vocab, col, grp in (("upper", UPPER_VOCAB, "upper_color", "upper_color"),
                                    ("lower", LOWER_VOCAB, "lower_color", "lower_color")):
        gt = np.array([train_attr.loc[parse_name(p)[0], col] for p in tr_paths])
        ok = gt != ""
        gi = np.array([vocab.index(g) if g in vocab else -1 for g in gt])
        H = hsv_color_probs(tr_imgs, region, vocab)
        C = clip_probs(clip, trF, grp, vocab)
        scores = {a: acc((a * C + (1 - a) * H)[ok], gi[ok]) for a in ALPHAS}
        best_alpha[col] = max(scores, key=scores.get)
        results[f"train_alpha_search_{col}"] = {str(k): round(v, 4) for k, v in scores.items()}
    results["chosen_alpha"] = best_alpha
    print("Secilen fuzyon agirliklari (egitim):", best_alpha)

    # ---------------- A) oznitelik dogrulugu: TEST query gorselleri
    q_paths = sorted(p for p in (MARKET / "query").glob("*.jpg") if parse_name(p)[0] in test_attr.index)
    q_imgs = read_imgs(q_paths)
    qF = cached_clip(clip, "query", q_paths)
    q_pids = np.array([parse_name(p)[0] for p in q_paths])
    A: Dict[str, Dict[str, float]] = {}

    from src.matching.attr_classifier import COLOR_CLASSES as CNN_COLORS, PedestrianAttributePredictor
    from src.matching.demographic_analyzer import analyze_gender_cues

    old_cnn = PedestrianAttributePredictor(weights_path=PROJECT_ROOT / "weights" / "pedestrian_attr_model.pt", device="cpu")
    cnn_preds = [old_cnn.predict(im) for im in q_imgs] if old_cnn.is_ready else []

    for region, vocab, col, grp, cnn_key in (
        ("upper", UPPER_VOCAB, "upper_color", "upper_color", "upper_probs"),
        ("lower", LOWER_VOCAB, "lower_color", "lower_color", "lower_probs"),
    ):
        gt = np.array([test_attr.loc[pid, col] for pid in q_pids])
        ok = gt != ""
        gi = np.array([vocab.index(g) if g in vocab else -1 for g in gt])
        H = hsv_color_probs(q_imgs, region, vocab)
        C = clip_probs(clip, qF, grp, vocab)
        a = best_alpha[col]
        row = {
            "n": int(ok.sum()),
            "chance_majority": round(float(np.mean(gi[ok] == np.bincount(gi[ok]).argmax())), 4),
            "old_hsv_rule": round(acc(H[ok], gi[ok]), 4),
            "clip_zero_shot": round(acc(C[ok], gi[ok]), 4),
            f"fused_alpha_{a}": round(acc((a * C + (1 - a) * H)[ok], gi[ok]), 4),
        }
        if cnn_preds:
            P = np.array([[p[cnn_key].get(c, 0.0) for c in vocab] for p in cnn_preds])
            row["old_cnn_pseudo_label"] = round(acc(P[ok], gi[ok]), 4)
        probe = clip.probe_probs(qF, grp)
        if probe is not None:
            P = np.array([[r.get(c, 0.0) for c in vocab] for r in probe])
            row["clip_linear_probe"] = round(acc(P[ok], gi[ok]), 4)
            pa = clip.fusion_alpha(grp)
            if pa is not None:
                row[f"probe_hsv_fused_alpha_{round(pa, 2)}"] = round(acc((pa * P + (1 - pa) * H)[ok], gi[ok]), 4)
        A[col] = row

    def binary_row(gt: np.ndarray, p_yes: np.ndarray, extra: Dict[str, np.ndarray]) -> Dict[str, float]:
        row = {"n": int(len(gt)), "chance_majority": round(float(max(gt.mean(), 1 - gt.mean())), 4),
               "clip_zero_shot": round(float(np.mean((p_yes > 0.5) == gt)), 4)}
        for k, v in extra.items():
            row[k] = round(float(np.mean((v > 0.5) == gt)), 4)
        return row

    def probe_yes(group: str, key: str) -> Dict[str, np.ndarray]:
        pr = clip.probe_probs(qF, group)
        return {"clip_linear_probe": np.array([r[key] for r in pr])} if pr is not None else {}

    gt_bag = np.array([test_attr.loc[p, "bag_any"] for p in q_pids])
    p_bag = clip_probs(clip, qF, "bag_any", ["yes", "no"])[:, 0]
    extra_bag = {"old_cnn_pseudo_label": np.array([p["bag_present_prob"] for p in cnn_preds])} if cnn_preds else {}
    A["bag_any"] = binary_row(gt_bag, p_bag, {**extra_bag, **probe_yes("bag_any", "yes")})

    gt_bp = np.array([test_attr.loc[p, "backpack"] for p in q_pids])
    A["backpack"] = binary_row(gt_bp, clip_probs(clip, qF, "backpack", ["yes", "no"])[:, 0], probe_yes("backpack", "yes"))

    gt_f = np.array([test_attr.loc[p, "female"] for p in q_pids])
    p_f = clip_probs(clip, qF, "gender", ["female", "male"])[:, 0]
    old_g = np.array([(lambda d: d["female"] / (d["female"] + d["male"]))(analyze_gender_cues(im)) for im in q_imgs])
    A["gender_female"] = binary_row(gt_f, p_f, {"old_saturation_heuristic": old_g, **probe_yes("gender", "female")})
    results["A_attribute_accuracy"] = A
    print(json.dumps(A, indent=1))

    # ---------------- C) Re-ID (tam galeri)
    g_paths = sorted((MARKET / "bounding_box_test").glob("*.jpg"))
    g_meta = [parse_name(p) for p in g_paths]
    gpid = np.array([m[0] for m in g_meta])
    gcam = np.array([m[1] for m in g_meta])
    qcam = np.array([parse_name(p)[1] for p in q_paths])
    gF = cached_clip(clip, "gallery", g_paths)

    hsv_reid = VisualReIDEmbedder(use_cnn_backbone=False)
    hq = np.stack([hsv_reid.embed(im) for im in q_imgs])
    t0 = time.time()
    hg_list = []
    for i in range(0, len(g_paths), 2000):
        hg_list.extend(hsv_reid.embed(im) for im in read_imgs(g_paths[i : i + 2000]))
    hg = np.stack(hg_list)
    print(f"  HSV Re-ID galeri: {time.time() - t0:.0f}s")
    results["C_reid"] = {
        "old_hsv_stripe": reid_eval(hq, q_pids, qcam, hg, gpid, gcam),
        "clip_embedding": reid_eval(qF, q_pids, qcam, gF, gpid, gcam),
    }
    print(json.dumps(results["C_reid"], indent=1))

    # ---------------- B) Turkce tarifle kimlik arama (galeri: kimlik basina <=4 gorsel)
    by_pid: Dict[str, List[int]] = defaultdict(list)
    for i, pid in enumerate(gpid):
        if pid in test_attr.index and len(by_pid[pid]) < 4:
            by_pid[pid].append(i)
    ids = sorted(by_pid)
    sub_idx = [i for pid in ids for i in by_pid[pid]]
    owner = np.array([gpid[i] for i in sub_idx])
    sub_imgs = read_imgs([g_paths[i] for i in sub_idx])
    subF = gF[sub_idx]

    def per_id(mat: np.ndarray) -> np.ndarray:
        return np.stack([mat[owner == pid].mean(0) for pid in ids])

    probs_by_method: Dict[str, Dict[str, np.ndarray]] = {"old_hsv_rule": {}, "clip_zero_shot": {}, "fused": {}}
    for region, vocab, col in (("upper", UPPER_VOCAB, "upper_color"), ("lower", LOWER_VOCAB, "lower_color")):
        H = per_id(hsv_color_probs(sub_imgs, region, vocab))
        C = per_id(clip_probs(clip, subF, col, vocab))
        a = best_alpha[col]
        probs_by_method["old_hsv_rule"][col] = H
        probs_by_method["clip_zero_shot"][col] = C
        probs_by_method["fused"][col] = a * C + (1 - a) * H
    bag_id = per_id(clip_probs(clip, subF, "bag_any", ["yes", "no"]))[:, 0]
    probs_by_method["clip_zero_shot"]["bag"] = bag_id
    probs_by_method["fused"]["bag"] = bag_id
    probs_by_method["old_hsv_rule"]["bag"] = np.full(len(ids), 0.5)  # HSV'nin canta bilgisi yok
    if clip.probe_groups:
        pm: Dict[str, np.ndarray] = {}
        for col, vocab in (("upper_color", UPPER_VOCAB), ("lower_color", LOWER_VOCAB)):
            pm[col] = per_id(np.array([[r.get(c, 0.0) for c in vocab] for r in clip.probe_probs(subF, col)]))
        pm["bag"] = per_id(np.array([[r["yes"]] for r in clip.probe_probs(subF, "bag_any")]))[:, 0]
        probs_by_method["clip_linear_probe"] = pm
        pf: Dict[str, np.ndarray] = {"bag": pm["bag"]}
        for col in ("upper_color", "lower_color"):
            pa = clip.fusion_alpha(col) or 1.0
            pf[col] = pa * pm[col] + (1 - pa) * probs_by_method["old_hsv_rule"][col]
        probs_by_method["probe_hsv_fused"] = pf

    gt_tab = test_attr.loc[ids]
    combos = set()
    for _, r in gt_tab.iterrows():
        if r.upper_color and r.lower_color:
            combos.add((r.upper_color, r.lower_color, 0))
            if r.bag_any:
                combos.add((r.upper_color, r.lower_color, 1))
    parse_ok = 0
    B: Dict[str, Dict[str, float]] = {}
    for method, P in probs_by_method.items():
        aps, r1, r5 = [], 0, 0
        for u, l, bag in sorted(combos):
            text = f"{TR_COLOR[u]} üstlü, {TR_COLOR[l]} pantolonlu{', çantalı' if bag else ''} kişi"
            q = parse_search_query(text)
            if method == "fused":
                parse_ok += int(q.upper_color == u and q.lower_color == l and (q.bag_type is not None) == bool(bag))
            score = np.log(P["upper_color"][:, UPPER_VOCAB.index(q.upper_color)] + 1e-6)
            score += np.log(P["lower_color"][:, LOWER_VOCAB.index(q.lower_color)] + 1e-6)
            if q.bag_type is not None:
                score += np.log(P["bag"] + 1e-6)
            rel = ((gt_tab.upper_color == u) & (gt_tab.lower_color == l)).values
            if bag:
                rel = rel & gt_tab.bag_any.values.astype(bool)
            rel_sorted = rel[np.argsort(-score)]
            first = int(np.argmax(rel_sorted))
            r1 += first < 1
            r5 += first < 5
            aps.append(average_precision(rel_sorted))
        n = len(aps)
        B[method] = {"queries": n, "mAP": round(float(np.mean(aps)), 4),
                     "rank1": round(r1 / n, 4), "rank5": round(r5 / n, 4)}
    B["turkish_parser_correct"] = f"{parse_ok}/{len(combos)}"
    B["random_baseline_mAP_approx"] = round(float(np.mean([
        ((gt_tab.upper_color == u) & (gt_tab.lower_color == l) & (gt_tab.bag_any.astype(bool) | (not b))).mean()
        for u, l, b in combos])), 4)
    results["B_text_query_retrieval"] = B
    print(json.dumps(B, indent=1))

    results["runtime_sec"] = round(time.time() - t_all, 1)
    out = OUTPUT_DIR / "market_benchmark.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
