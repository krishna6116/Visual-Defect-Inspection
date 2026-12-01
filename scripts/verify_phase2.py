"""Phase 2 verification: our PatchCore numbers recomputed by a second route, and the pre-registered pass rule.

Run:  python -m scripts.verify_phase2            (all checks; needs data/ and the cached features)
      python -m scripts.verify_phase2 --no-data  (CI)

Independent of vdi/metrics.py and vdi/patchcore.py (imports neither):
* image AUROC: Mann-Whitney rank formula written from scratch (main code: scikit-learn)
* pixel AUROC: the same rank formula over all pixels (main code: scikit-learn)
* PRO: per-region overlap at 2,000 fixed thresholds, looping over regions (main code: one sorted cumulative pass)
* nearest-neighbour distances: NumPy float64 brute force for a sample of patches (main code: PyTorch float32)
* coreset: size and uniqueness
* git: the pre-registration was committed before the first results
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREREG = os.path.join(ROOT, "prereg", "phase2_reproduction.json")
RES = os.path.join(ROOT, "results", "phase2")
CACHE = os.path.join(ROOT, "data", "features", "mvtec")
MVTEC = os.path.join(ROOT, "data", "raw", "mvtec_ad")

results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def avg_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share the average of their ranks."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    while start < len(xs):
        end = start
        while end + 1 < len(xs) and xs[end + 1] == xs[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def avg_ranks_fast(x: np.ndarray) -> np.ndarray:
    """Same as avg_ranks, vectorised for millions of pixels."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    grp = np.cumsum(first) - 1
    starts = np.nonzero(first)[0]
    ends = np.r_[starts[1:], len(xs)] - 1
    r = np.empty(len(x))
    r[order] = ((starts + ends) / 2 + 1)[grp]
    return r


def rank_auroc(labels, scores, fast=False) -> float:
    labels = np.asarray(labels, dtype=bool)
    r = (avg_ranks_fast if fast else avg_ranks)(np.asarray(scores, dtype=np.float64))
    n1, n0 = labels.sum(), (~labels).sum()
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pro_by_thresholds(masks: np.ndarray, maps: np.ndarray, limit=0.3, n_thr=2000) -> float:
    from scipy import ndimage
    regions = []
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
        for k in range(1, n + 1):
            regions.append(maps[i][lab == k])
    normal = maps[~masks]
    thr = np.quantile(np.r_[normal, np.concatenate(regions)], np.linspace(1, 0, n_thr))
    fpr = np.array([(normal >= t).mean() for t in thr])
    pro = np.array([np.mean([(r >= t).mean() for r in regions]) for t in thr])
    keep = fpr <= limit
    x, y = np.r_[0, fpr[keep]], np.r_[0, pro[keep]]
    j = np.searchsorted(fpr, limit)
    if j < len(fpr) and x[-1] < limit:
        y_lim = pro[j - 1] + (pro[j] - pro[j - 1]) * (limit - fpr[j - 1]) / max(fpr[j] - fpr[j - 1], 1e-12)
        x, y = np.r_[x, limit], np.r_[y, y_lim]
    return float(np.trapezoid(y, x) / limit)


def load_scores(cat):
    with open(os.path.join(RES, f"scores_{cat}.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------- checks ----------

def check_commit_order():
    def first(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return out[-1] if out else None
    p, r = first("prereg/phase2_reproduction.json"), first("results/phase2/metrics.json")
    if p is None:
        check("Y1 pre-registration committed before the first Phase 2 results", False, "prereg not committed")
    elif r is None:
        check("Y1 pre-registration committed before the first Phase 2 results", True, f"prereg {p[:7]}; results not committed yet")
    else:
        ok = p != r and subprocess.run(["git", "merge-base", "--is-ancestor", p, r], cwd=ROOT).returncode == 0
        check("Y1 pre-registration committed before the first Phase 2 results", ok, f"prereg {p[:7]} -> results {r[:7]}")


def check_image_auroc(metrics):
    bad = []
    for cat, m in metrics.items():
        rows = load_scores(cat)
        a = 100 * rank_auroc([int(r["label"]) for r in rows], [float(r["image_score"]) for r in rows])
        if abs(a - m["image_auroc"]) > 1e-9:
            bad.append((cat, a, m["image_auroc"]))
        if len(rows) != m["n_test"] or sum(int(r["label"]) for r in rows) != m["n_test_defective"]:
            bad.append((cat, "counts"))
    check("Y2 image AUROC recomputed with a from-scratch rank formula equals metrics.json", not bad,
          f"{len(metrics)} categories" + (f"; {bad[:3]}" if bad else ""))


def check_pass_rule(metrics, prereg):
    tgt = prereg["targets_percent"]
    cats = tgt["categories"]
    if set(metrics) != set(cats):
        check("Y3 pre-registered pass rule (all 15 categories needed)", False, f"{len(metrics)}/15 categories run")
        return
    means = {k: float(np.mean([metrics[c][k] for c in cats])) for k in ("image_auroc", "pixel_auroc", "pro")}
    primary = abs(means["image_auroc"] - tgt["image_auroc"]["mean"]) <= 1.0
    check("Y3 PRIMARY: mean image AUROC within 1.0 point of the paper's 99.0", primary,
          f"ours {means['image_auroc']:.2f}, gap {means['image_auroc'] - tgt['image_auroc']['mean']:+.2f}")
    print(f"      secondary: pixel AUROC {means['pixel_auroc']:.2f} vs 98.1 "
          f"({'within' if abs(means['pixel_auroc'] - 98.1) <= 1.0 else 'OUTSIDE'} 1.0); "
          f"PRO {means['pro']:.2f} vs 93.5 ({'within' if abs(means['pro'] - 93.5) <= 2.0 else 'OUTSIDE'} 2.0)")


def check_doc():
    r = subprocess.run([sys.executable, "-m", "scripts.report_phase2", "--check"], cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    check("Y4 docs/REPRODUCTION.md regenerates identically", r.returncode == 0, out[-1] if out else "")


def check_nn(metrics, per_cat=300):
    worst, bad = 0.0, []
    rng = np.random.default_rng(11)
    for cat in metrics:
        d = os.path.join(CACHE, cat)
        train = np.load(os.path.join(d, "train.npy"), mmap_mode="r")
        test = np.load(os.path.join(d, "test.npy"), mmap_mode="r")
        idx = np.load(os.path.join(d, "coreset_index.npy"))
        patch = np.load(os.path.join(d, "patch_scores.npy"))
        n_bank = train.shape[0] * train.shape[1]
        if len(np.unique(idx)) != len(idx) or len(idx) != int(n_bank * 0.10):
            bad.append((cat, "coreset size"))
        flat = train.reshape(-1, train.shape[-1])
        bank = np.asarray(flat[np.sort(idx)], dtype=np.float64)
        picks = rng.choice(test.shape[0] * test.shape[1], per_cat, replace=False)
        q = np.asarray(test.reshape(-1, test.shape[-1])[np.sort(picks)], dtype=np.float64)
        dist = np.sqrt(((q[:, None, :] - bank[None, :, :]) ** 2).sum(-1).min(1)) if len(bank) < 4000 else \
            np.array([np.sqrt(((bank - v) ** 2).sum(1).min()) for v in q])
        ours = patch.reshape(-1)[np.sort(picks)]
        rel = np.abs(dist - ours) / np.maximum(dist, 1e-9)
        worst = max(worst, float(rel.max()))
        rows = load_scores(cat)
        if not np.allclose(patch.max(1), [float(r["image_score"]) for r in rows], rtol=0, atol=0):
            bad.append((cat, "image score != max patch"))
    check("Y5 nearest-neighbour distances by NumPy float64 brute force match (sample); coreset is 10%, unique",
          worst < 1e-3 and not bad, f"{per_cat} patches x {len(metrics)} categories, worst relative diff {worst:.1e}"
          + (f"; {bad}" if bad else ""))


def check_pixel(metrics):
    sys.path.insert(0, ROOT)
    from PIL import Image  # masks re-made here with Pillow only: resize 256 nearest, centre crop 224
    worst_auc, worst_pro, n = 0.0, 0.0, 0
    for cat, m in metrics.items():
        rows = load_scores(cat)
        maps = np.load(os.path.join(CACHE, cat, "maps.npy"))
        masks = np.zeros(maps.shape, dtype=bool)
        for i, r in enumerate(rows):
            if r["label"] == "1":
                im = Image.open(os.path.join(MVTEC, cat, "ground_truth", r["defect"],
                                             r["file"].split("/")[1].replace(".png", "_mask.png"))).convert("L")
                w, h = im.size
                s = 256 / min(w, h)
                im = im.resize((round(w * s), round(h * s)), Image.Resampling.NEAREST)
                left, top = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
                masks[i] = np.asarray(im.crop((left, top, left + 224, top + 224))) > 0
        auc = 100 * rank_auroc(masks.reshape(-1), maps.reshape(-1).astype(np.float64), fast=True)
        pro = 100 * pro_by_thresholds(masks, maps)
        worst_auc = max(worst_auc, abs(auc - m["pixel_auroc"]))
        worst_pro = max(worst_pro, abs(pro - m["pro"]))
        n += 1
    check("Y6 pixel AUROC (rank formula) and PRO (threshold grid, region loop) recomputed from masks made with Pillow",
          worst_auc < 1e-6 and worst_pro < 0.5, f"{n} categories; worst pixel AUROC diff {worst_auc:.1e}, worst PRO diff {worst_pro:.3f} points")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    with open(PREREG, encoding="utf-8") as f:
        prereg = json.load(f)
    with open(os.path.join(RES, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    check_commit_order()
    check_image_auroc(metrics)
    check_pass_rule(metrics, prereg)
    check_doc()
    if not args.no_data:
        check_nn(metrics)
        check_pixel(metrics)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
