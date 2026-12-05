"""Market-1501 (+ Market-1501-Attribute) uzerinde GERCEK etiketli degerlendirme.

Uc deney:
  A) Oznitelik dogrulugu (3368 test sorgu gorseli): ust/alt renk, alt giyim tipi,
     kol boyu, sac boyu, sapka, cinsiyet, canta. Yontemler: cogunluk tabani,
     HSV (renkler), CLIP sifir-atis, CLIP probe, probe+HSV fuzyonu.
     Hem dogruluk hem dengeli dogruluk (nadir siniflar icin) raporlanir.
  B) Zengin Turkce tarifle kisi arama: her kimligin GERCEK etiketlerinden rastgele
     2-5 ozellik secilerek "uzun sacli, kisa kollu beyaz ustlu, siyah etekli kadin"
     gibi tarifler uretilir. Yontemler: yalniz oznitelik, yalniz tam cumle
     (cok dilli CLIP, Turkce cumle dogrudan), birlesim. mAP / Rank-1 / Rank-5.
  C) Kameralar arasi Re-ID: standart Market protokolu, HSV serit vs CLIP gomulesi.

Fuzyon agirligi (alpha) ve cumle agirligi EGITIM bolumunde secilir; TEST bolumunde
yalnizca raporlanir.

Calistirma:  python3 src/eval/market_benchmark.py
Cikti:       output/market_benchmark_<model>.json  (CLIP_MODEL=clip_en ile Ingilizce CLIP)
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
from src.search.video_searcher import ATTR_WEIGHTS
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
    df["hat"] = df["hat"].astype(int)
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
    f = CACHE / f"{model.tag}_{name}.npy"  # her modelin vektorleri ayri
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


def cached_person(model: CLIPAttributeModel, name: str, paths: Sequence[Path]) -> np.ndarray:
    """[tum vucut, ust bolge, alt bolge] kisi vektorleri (N, 1536); bolgeler ayri onbelleklenir."""
    from src.matching.clip_attributes import PART_REGIONS

    blocks = [cached_clip(model, name, paths)]
    for r, (a, b) in PART_REGIONS.items():
        f = CACHE / f"{model.tag}_{name}_{r}.npy"
        arr = np.load(f).astype(np.float32) if f.exists() else None
        if arr is None or len(arr) != len(paths):
            t0, chunks = time.time(), []
            for i in range(0, len(paths), 1024):
                ims = read_imgs(paths[i : i + 1024])
                chunks.append(model.encode_images([im[int(a * im.shape[0]) : int(b * im.shape[0])] for im in ims]))
                print(f"  [CLIP] {name}/{r}: {min(i + 1024, len(paths))}/{len(paths)}  ({time.time() - t0:.0f}s)")
            arr = np.concatenate(chunks)
            np.save(f, arr.astype(np.float16))
        blocks.append(arr)
    return np.hstack(blocks)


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


# ---------------------------------------------------------------- B) helpers
LOWER_TYPE_TR = {"pants": "pantolonlu", "shorts": "şortlu", "skirt": "etekli"}
GROUP_LABELS = {
    "lower_type": ["pants", "shorts", "skirt"], "sleeve": ["long", "short"], "hair_length": ["short", "long"],
    "gender": ["male", "female"], "hat": ["no", "yes"], "bag_any": ["no", "yes"], "backpack": ["no", "yes"],
}
SENT_WEIGHTS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_id_index(clip: CLIPAttributeModel, split: str, attrs: pd.DataFrame):
    """Kimlik basina <=4 gorsel: ortalama CLIP vektoru + HSV renk olasiliklari."""
    if split == "test":
        paths = sorted((MARKET / "bounding_box_test").glob("*.jpg"))
        F = cached_person(clip, "gallery", paths)
    else:
        paths = sorted(p for p in (MARKET / "bounding_box_train").glob("*.jpg") if parse_name(p)[0] in attrs.index)
        F = cached_person(clip, "train", paths)
    by_pid: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(paths):
        pid = parse_name(p)[0]
        if pid in attrs.index and len(by_pid[pid]) < 4:
            by_pid[pid].append(i)
    ids = sorted(by_pid)
    idF = np.stack([clip.mean_person(F[by_pid[pid]]) for pid in ids])  # (kimlik, 1536)
    Hu, Hl = [], []
    for pid in ids:
        imgs = read_imgs([paths[i] for i in by_pid[pid]])
        Hu.append(hsv_color_probs(imgs, "upper", UPPER_VOCAB).mean(0))
        Hl.append(hsv_color_probs(imgs, "lower", LOWER_VOCAB).mean(0))
    return ids, idF, np.stack(Hu), np.stack(Hl)


def id_prob_tables(clip: CLIPAttributeModel, idF, Hu, Hl) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Her grup icin (etiketler, kimlik x etiket olasilik matrisi) - aramadaki kaynaklarla ayni."""
    T: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for col, vocab, H in (("upper_color", UPPER_VOCAB, Hu), ("lower_color", LOWER_VOCAB, Hl)):
        P = np.array([[r.get(c, 0.0) for c in vocab] for r in clip.best_probs(idF, col)])
        P = P / P.sum(1, keepdims=True)
        a = clip.fusion_alpha(col)
        a = 1.0 if a is None else a
        T[col] = (vocab, a * P + (1 - a) * H)
    for g, labels in GROUP_LABELS.items():
        rows = clip.best_probs(idF, g)
        T[g] = (labels, np.array([[r[l] for l in labels] for r in rows]))
    return T


def make_query(row: pd.Series, rng: np.random.Generator) -> Tuple[str, Dict[str, object]]:
    """Kimligin gercek etiketlerinden rastgele 2-5 ozellikli Turkce tarif + kisit sozlugu."""
    parts: List[Tuple[str, Dict[str, object]]] = []
    if row.upper_color:
        if rng.random() < 0.4:
            sl = "kısa kollu" if row.sleeve == "short" else "uzun kollu"
            parts.append((f"{sl} {TR_COLOR[row.upper_color]} üstlü", {"upper_color": row.upper_color, "sleeve": row.sleeve}))
        else:
            parts.append((f"{TR_COLOR[row.upper_color]} üstlü", {"upper_color": row.upper_color}))
    if row.lower_color:
        parts.append((f"{TR_COLOR[row.lower_color]} {LOWER_TYPE_TR[row.lower_type]}",
                      {"lower_color": row.lower_color, "lower_type": row.lower_type}))
    else:
        parts.append((LOWER_TYPE_TR[row.lower_type], {"lower_type": row.lower_type}))
    parts.append(("uzun saçlı" if row.hair_length == "long" else "kısa saçlı", {"hair_length": row.hair_length}))
    if row.hat:
        parts.append(("şapkalı", {"hat": True}))
    if row.backpack:
        parts.append(("sırt çantalı", {"bag": "backpack"}))
    elif row.bag_any:
        parts.append(("çantalı", {"bag": "any"}))
    k = int(rng.integers(2, min(4, len(parts)) + 1))
    chosen = [parts[i] for i in sorted(rng.choice(len(parts), size=k, replace=False))]
    cons: Dict[str, object] = {}
    for _, c in chosen:
        cons.update(c)
    noun = "kişi"
    if rng.random() < 0.5:
        noun = "kadın" if row.female else "erkek"
        cons["gender"] = "female" if row.female else "male"
    return ", ".join(t for t, _ in chosen) + " " + noun, cons


def relevant_mask(attrs: pd.DataFrame, cons: Dict[str, object]) -> np.ndarray:
    m = np.ones(len(attrs), dtype=bool)
    for k, v in cons.items():
        if k == "hat":
            m &= attrs.hat.values.astype(bool)
        elif k == "bag":
            m &= (attrs.backpack if v == "backpack" else attrs.bag_any).values.astype(bool)
        elif k == "gender":
            m &= (attrs.female.values == (1 if v == "female" else 0))
        else:
            m &= attrs[k].values == v
    return m


def query_logp(q, T) -> Tuple[np.ndarray, float]:
    """Ayristirilmis sorgudan sum(w * log p) ve toplam agirlik (aramadaki formulle ayni)."""
    n = T["upper_color"][1].shape[0]
    s, W = np.zeros(n), 0.0

    def add(group: str, label: str, wkey: str) -> None:
        nonlocal s, W
        labels, P = T[group]
        if label in labels:
            s = s + ATTR_WEIGHTS[wkey] * np.log(P[:, labels.index(label)] + 1e-4)
            W += ATTR_WEIGHTS[wkey]

    if q.upper_color: add("upper_color", q.upper_color, "upper_color")
    if q.lower_color: add("lower_color", q.lower_color, "lower_color")
    if q.lower_type: add("lower_type", q.lower_type, "lower_type")
    if q.sleeve: add("sleeve", q.sleeve, "sleeve")
    if q.hair_length: add("hair_length", q.hair_length, "hair_length")
    if q.hat is not None: add("hat", "yes" if q.hat else "no", "hat")
    if q.gender: add("gender", q.gender, "gender")
    if q.bag_type: add("backpack" if q.bag_type == "backpack" else "bag_any", "yes", "bag")
    return s, W


def retrieval_eval(clip, split: str, attrs: pd.DataFrame, n_queries: int, seed: int):
    ids, idF, Hu, Hl = build_id_index(clip, split, attrs)
    A = attrs.loc[ids]
    T = id_prob_tables(clip, idF, Hu, Hl)
    rng = np.random.default_rng(seed)
    rows = A.iloc[rng.choice(len(A), size=min(n_queries, len(A)), replace=False)]
    texts, cons_list = zip(*[make_query(r, rng) for _, r in rows.iterrows()])
    text_emb = clip.encode_text(list(texts))
    sims = idF[:, :512] @ text_emb.T  # (kimlik, sorgu) - tam cumle tum-vucut vektoruyle
    parse_ok = 0
    per_method: Dict[str, List[Tuple[float, int, int]]] = defaultdict(list)
    for j, (text, cons) in enumerate(zip(texts, cons_list)):
        q = parse_search_query(text)
        got = {"upper_color": q.upper_color, "lower_color": q.lower_color, "lower_type": q.lower_type,
               "sleeve": q.sleeve, "hair_length": q.hair_length, "gender": q.gender,
               "hat": q.hat, "bag": q.bag_type}
        parse_ok += int(all(got.get(k) == v for k, v in cons.items()))
        rel = relevant_mask(A, cons)
        logp, W = query_logp(q, T)
        s = sims[:, j]
        z = (s - s.mean()) / (s.std() + 1e-6)
        log_ps = np.log(sigmoid(1.5 * z) + 1e-6)
        scores = {"attributes_only": logp, "sentence_only": s}
        for ws in SENT_WEIGHTS[1:]:
            scores[f"combined_w{ws}"] = (logp + ws * log_ps) / (W + ws)
        for name, sc in scores.items():
            rs = rel[np.argsort(-sc)]
            first = int(np.argmax(rs))
            per_method[name].append((average_precision(rs), first < 1, first < 5))
    out = {}
    for name, vals in per_method.items():
        arr = np.array(vals, dtype=float)
        out[name] = {"mAP": round(arr[:, 0].mean(), 4), "rank1": round(arr[:, 1].mean(), 4),
                     "rank5": round(arr[:, 2].mean(), 4)}
    out["queries"] = len(texts)
    out["turkish_parser_correct"] = f"{parse_ok}/{len(texts)}"
    out["example_queries"] = list(texts[:6])
    return out


# --------------------------------------------------------------------- main
def main() -> None:
    t_all = time.time()
    clip = CLIPAttributeModel()
    assert clip.is_ready, "CLIP yuklenemedi"
    test_attr, train_attr = load_attrs("test"), load_attrs("train")
    results: Dict[str, object] = {"model": clip.tag, "probe_groups": clip.probe_groups}

    # ---------------- A) oznitelik dogrulugu (TEST sorgu gorselleri)
    from sklearn.metrics import balanced_accuracy_score

    q_paths = sorted(p for p in (MARKET / "query").glob("*.jpg") if parse_name(p)[0] in test_attr.index)
    q_imgs = read_imgs(q_paths)
    qP = cached_person(clip, "query", q_paths)  # [tum, ust, alt]
    qF = qP[:, :512]
    q_pids = np.array([parse_name(p)[0] for p in q_paths])
    QA = test_attr.loc[q_pids]
    A: Dict[str, Dict[str, object]] = {}
    specs = [("upper_color", UPPER_VOCAB, "upper_color"), ("lower_color", LOWER_VOCAB, "lower_color")]
    specs += [(g, labels, {"gender": "female"}.get(g, g)) for g, labels in GROUP_LABELS.items()]
    for group, labels, col in specs:
        raw = QA[col].values
        if group in ("gender", "hat", "bag_any", "backpack"):
            gi = raw.astype(int)
        else:
            gi = np.array([labels.index(v) if v in labels else -1 for v in raw])
        ok = gi >= 0
        maj = np.bincount(gi[ok]).argmax()
        row: Dict[str, object] = {"n": int(ok.sum()), "majority_acc": round(float(np.mean(gi[ok] == maj)), 4)}

        def rec(name: str, P: np.ndarray) -> None:
            pred = P.argmax(1)
            row[name] = {"acc": round(float(np.mean(pred[ok] == gi[ok])), 4),
                         "balanced_acc": round(float(balanced_accuracy_score(gi[ok], pred[ok])), 4)}

        rec("clip_zero_shot", clip_probs(clip, qF, group, labels))
        pr = clip.probe_probs(qP, group)
        if pr is not None:
            P = np.array([[r.get(l, 0.0) for l in labels] for r in pr])
            rec("clip_probe", P)
            if group.endswith("_color"):
                H = hsv_color_probs(q_imgs, "upper" if group == "upper_color" else "lower", labels)
                rec("hsv_only", H)
                a = clip.fusion_alpha(group) or 1.0
                rec(f"probe_hsv_fused(alpha={round(a, 2)})", a * P + (1 - a) * H)
        A[group] = row
    results["A_attribute_accuracy"] = A
    print(json.dumps(A, indent=1))

    # ---------------- B) zengin Turkce tarifle arama: agirligi EGITIMDE sec, TESTTE raporla
    B_train = retrieval_eval(clip, "train", train_attr, n_queries=751, seed=1)
    cands = ["attributes_only"] + [k for k in B_train if k.startswith("combined_w")]  # agirlik 0 da aday
    best = max(cands, key=lambda k: B_train[k]["mAP"])
    results["B_train_selection"] = {k: v for k, v in B_train.items() if isinstance(v, dict)}
    results["B_chosen_sentence_weight"] = 0.0 if best == "attributes_only" else float(best.split("_w")[1])
    B_test = retrieval_eval(clip, "test", test_attr, n_queries=750, seed=2)
    results["B_text_query_retrieval_test"] = {
        "attributes_only": B_test["attributes_only"],
        "sentence_only (Turkce tam cumle)": B_test["sentence_only"],
        f"chosen_on_train ({best})": B_test[best],
        "all_weights": {k: v for k, v in B_test.items() if k.startswith("combined_w")},
        "queries": B_test["queries"],
        "turkish_parser_correct": B_test["turkish_parser_correct"],
        "example_queries": B_test["example_queries"],
    }
    print(json.dumps(results["B_text_query_retrieval_test"], indent=1, ensure_ascii=False))

    # ---------------- C) Re-ID (tam galeri)
    g_paths = sorted((MARKET / "bounding_box_test").glob("*.jpg"))
    gpid = np.array([parse_name(p)[0] for p in g_paths])
    gcam = np.array([parse_name(p)[1] for p in g_paths])
    qcam = np.array([parse_name(p)[1] for p in q_paths])
    gP = cached_person(clip, "gallery", g_paths)
    gF = gP[:, :512]
    hsv_reid = VisualReIDEmbedder(use_cnn_backbone=False)
    hq = np.stack([hsv_reid.embed(im) for im in q_imgs])
    hg = []
    for i in range(0, len(g_paths), 2000):
        hg.extend(hsv_reid.embed(im) for im in read_imgs(g_paths[i : i + 2000]))
    results["C_reid"] = {
        "hsv_stripe": reid_eval(hq, q_pids, qcam, np.stack(hg), gpid, gcam),
        "clip_embedding": reid_eval(qF, q_pids, qcam, gF, gpid, gcam),
    }
    if clip.has_reid:  # ogrenilmis LDA izdusumu (egitim kimlikleriyle; test kimlikleri hic gorulmedi)
        results["C_reid"]["learned_lda_projection"] = reid_eval(
            clip.reid_embed(qP), q_pids, qcam, clip.reid_embed(gP), gpid, gcam
        )
    print(json.dumps(results["C_reid"], indent=1))

    results["runtime_sec"] = round(time.time() - t_all, 1)
    out = OUTPUT_DIR / f"market_benchmark_{clip.tag}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
