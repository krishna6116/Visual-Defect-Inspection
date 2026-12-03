"""Phase 3 verification.

Run:  python -m scripts.verify_phase3            (all checks; needs data/ and the cached features)
      python -m scripts.verify_phase3 --no-data  (CI)

Second routes (does not import vdi.stats, vdi.metrics, vdi.patchcore or vdi.baselines):
* split rebuilt from its seed (verify_phase1's own code); no image in two splits
* criteria committed after the split and before the first Phase 3 results (git log)
* read log: only training views and selection images
* per-toy AUROC from the score CSVs with the rank formula of verify_phase2
* bootstrap rerun as an explicit resampling loop (different seed, 1,000 resamples): intervals must agree within 1.5 points
* with data: B1 nearest-neighbour distances by NumPy brute force (sample); B0's nearest view by NumPy;
  pixel AUROC and PRO from the saved heatmaps with verify_phase2's code
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys

import numpy as np

from scripts import verify_phase1 as V1
from scripts import verify_phase2 as V2

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase3")
CACHE = os.path.join(ROOT, "data", "features", "madsim")
SIM = V1.SIM
results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def rows(toy):
    with open(os.path.join(RES, f"scores_{toy}.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def first_commit(path):
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], cwd=ROOT,
                         capture_output=True, text=True).stdout.split()
    return out[-1] if out else None


def is_ancestor(a, b):
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0


def check_split_and_order(doc, counts):
    V1.results.clear()
    V1.check_split(doc, counts)
    check("Z1 split rebuilt from its seed; disjoint and complete", V1.results[-1][1], V1.results[-1][2])
    split_c, crit_c = first_commit("prereg/split_madsim.json"), first_commit("prereg/phase3_criteria.json")
    res_c = first_commit("results/phase3/per_toy.json")
    ok = bool(split_c and crit_c) and is_ancestor(split_c, crit_c)
    detail = f"split {split_c[:7] if split_c else '-'} -> criteria {crit_c[:7] if crit_c else '-'}"
    if res_c:
        ok = ok and crit_c != res_c and is_ancestor(crit_c, res_c)
        detail += f" -> results {res_c[:7]}"
    else:
        detail += "; results not committed yet"
    check("Z2 criteria committed after the split and before the first Phase 3 results", ok, detail)


def check_log(doc):
    with gzip.open(os.path.join(RES, "access_log.csv.gz"), "rt", encoding="utf-8") as f:
        lines = [line.rstrip("\n").split(",", 1) for line in list(f)[1:]]
    bad = []
    for ds, path in lines:
        parts = path.split("/")
        if ds != "mad_sim" or "real" in path.lower():
            bad.append(path)
        elif len(parts) == 4 and parts[1] in ("test", "ground_truth"):
            num = int(parts[3].split(".")[0].replace("_mask", ""))
            if num not in doc["split"][parts[0]][parts[2]]["selection"]:
                bad.append(path)
        elif parts[1] != "train":
            bad.append(path)
    check("Z3 read log: only MAD-Sim training views and selection images", not bad,
          f"{len(lines):,} files" + (f"; forbidden {bad[:3]}" if bad else ""))


def check_auroc(per):
    worst = 0.0
    for t, r in per.items():
        rs = rows(t)
        lab = [int(x["label"]) for x in rs]
        for m, col in (("B0", "b0_score"), ("B1", "b1_score")):
            sc = [float(x[col]) for x in rs]
            worst = max(worst, abs(100 * V2.rank_auroc(lab, sc) - r[m]["image_auroc"]))
            for d in ("Burrs", "Missing", "Stains"):
                keep = [x["folder"] in (d, "good") for x in rs]
                a = 100 * V2.rank_auroc([l for l, k in zip(lab, keep) if k], [s for s, k in zip(sc, keep) if k])
                worst = max(worst, abs(a - r[m][f"image_auroc_{d}"]))
    check("Z4 per-toy and per-type image AUROC recomputed with the rank formula", worst < 1e-9,
          f"{len(per)} toys x 2 methods x 4 values, worst diff {worst:.1e}")


def check_bootstrap(per, base):
    rng = np.random.default_rng(12345)
    toys = sorted(per)
    data = {}
    for t in toys:
        rs = rows(t)
        lab = np.array([int(x["label"]) for x in rs], bool)
        data[t] = (np.array([float(x["b0_score"]) for x in rs]), np.array([float(x["b1_score"]) for x in rs]), lab)
    diffs, a_s, b_s = [], [], []
    for _ in range(1000):
        da, db = [], []
        for t in toys:
            s0, s1, lab = data[t]
            gi, di = np.nonzero(~lab)[0], np.nonzero(lab)[0]
            idx = np.r_[rng.choice(gi, len(gi)), rng.choice(di, len(di))]
            l = lab[idx]
            da.append(V2.rank_auroc(l, s0[idx]))
            db.append(V2.rank_auroc(l, s1[idx]))
        a_s.append(np.mean(da)), b_s.append(np.mean(db)), diffs.append(np.mean(db) - np.mean(da))
    bt = base["primary_bootstrap_B0_vs_B1"]
    point_a = np.mean([per[t]["B0"]["image_auroc"] for t in toys]) / 100
    point_b = np.mean([per[t]["B1"]["image_auroc"] for t in toys]) / 100
    ok_point = abs(point_a - bt["a"]) < 1e-12 and abs(point_b - bt["b"]) < 1e-12
    mine = {"a_ci95": np.percentile(a_s, [2.5, 97.5]), "b_ci95": np.percentile(b_s, [2.5, 97.5]),
            "diff_ci95": np.percentile(diffs, [2.5, 97.5])}
    worst = max(abs(mine[k][i] - bt[k][i]) for k in mine for i in (0, 1)) * 100
    check("Z5 point estimates exact; bootstrap intervals agree with an explicit resampling loop (1.5-point limit)",
          ok_point and worst < 1.5, f"worst interval difference {worst:.2f} points")


def check_doc():
    r = subprocess.run([sys.executable, "-m", "scripts.report_phase3", "--check"], cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    check("Z6 docs/BASELINES.md regenerates identically", r.returncode == 0, out[-1] if out else "")


def check_nn(per, k=150):
    rng = np.random.default_rng(5)
    worst, bad = 0.0, []
    for t in per:
        d = os.path.join(CACHE, t)
        train = np.load(os.path.join(d, "train.npy"), mmap_mode="r")
        test = np.load(os.path.join(d, "selection.npy"), mmap_mode="r")
        idx = np.load(os.path.join(d, "b1_coreset_index.npy"))
        patch = np.load(os.path.join(d, "b1_patch_scores_selection.npy"))
        if len(set(idx.tolist())) != len(idx) or len(idx) != int(train.shape[0] * train.shape[1] * 0.10):
            bad.append(t)
        bank = np.asarray(train.reshape(-1, train.shape[-1])[np.sort(idx)], dtype=np.float64)
        picks = np.sort(rng.choice(patch.size, k, replace=False))
        q = np.asarray(test.reshape(-1, test.shape[-1])[picks], dtype=np.float64)
        dist = np.array([np.sqrt(((bank - v) ** 2).sum(1).min()) for v in q])
        worst = max(worst, float((np.abs(dist - patch.reshape(-1)[picks]) / dist).max()))
        if not np.array_equal(patch.max(1), np.array([float(x["b1_score"]) for x in rows(t)], dtype=np.float32)):
            bad.append(t + " score")
    check("Z7 B1 nearest-neighbour distances by NumPy float64 brute force (sample); coreset 10% and unique",
          worst < 1e-3 and not bad, f"{k} patches x {len(per)} toys, worst relative diff {worst:.1e}" + (f"; {bad}" if bad else ""))


def check_b0_nearest(per, k=10):
    from PIL import Image
    worst_bad = 0
    for t in per:
        files = sorted(os.listdir(os.path.join(SIM, t, "train", "good")), key=lambda s: int(s.split(".")[0]))

        def small(p):
            im = Image.open(p).convert("L")
            w, h = im.size
            im = im.resize((round(w * 256 / min(w, h)), round(h * 256 / min(w, h))), Image.Resampling.BILINEAR)
            l, tp = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
            im = im.crop((l, tp, l + 224, tp + 224)).resize((64, 64), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.float64).reshape(-1) / 255

        mat = np.stack([small(os.path.join(SIM, t, "train", "good", f)) for f in files])
        for r in rows(t)[:k]:
            v = small(os.path.join(SIM, t, "test", r["folder"], f"{r['number']}.png"))
            j = int(np.argmin(((mat - v) ** 2).sum(1)))
            worst_bad += files[j] != r["b0_nearest_train"]
    check("Z8 B0's most similar training view recomputed with Pillow + NumPy (first 10 images per toy)",
          worst_bad <= len(per) // 10, f"{worst_bad} of {k * len(per)} differ (rounding at 64 x 64 may flip near-ties)")


def check_pixel(per):
    from PIL import Image
    worst_auc, worst_pro = 0.0, 0.0
    for t in per:
        rs = rows(t)
        for m in ("B0", "B1"):
            maps = np.load(os.path.join(CACHE, t, f"{m.lower()}_maps_selection.npy")).astype(np.float64)
            masks = np.zeros(maps.shape, bool)
            for i, r in enumerate(rs):
                if r["label"] == "1":
                    im = Image.open(os.path.join(SIM, t, "ground_truth", r["folder"], f"{r['number']}_mask.png")).convert("L")
                    w, h = im.size
                    im = im.resize((round(w * 256 / min(w, h)), round(h * 256 / min(w, h))), Image.Resampling.NEAREST)
                    l, tp = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
                    masks[i] = np.asarray(im.crop((l, tp, l + 224, tp + 224))) > 0
            keep = np.array([r["label"] == "0" or r["has_pixels"] == "1" for r in rs])
            if not (masks.reshape(len(masks), -1).any(1) == np.array([r["has_pixels"] == "1" for r in rs])).all():
                worst_auc = float("inf")
            auc = 100 * V2.rank_auroc(masks[keep].reshape(-1), maps[keep].reshape(-1), fast=True)
            pro = 100 * V2.pro_by_thresholds(masks[keep], maps[keep])
            worst_auc = max(worst_auc, abs(auc - per[t][m]["pixel_auroc"]))
            worst_pro = max(worst_pro, abs(pro - per[t][m]["pro"]))
    check("Z9 pixel AUROC (exact) and PRO (threshold grid) recomputed from saved float32 heatmaps and Pillow masks",
          worst_auc < 1e-6 and worst_pro < 0.5, f"worst pixel AUROC diff {worst_auc:.3f}, worst PRO diff {worst_pro:.3f} points")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    doc = json.load(open(V1.SPLIT, encoding="utf-8"))
    counts = json.load(open(V1.COUNTS, encoding="utf-8"))
    per = json.load(open(os.path.join(RES, "per_toy.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(RES, "baselines.json"), encoding="utf-8"))
    check_split_and_order(doc, counts)
    check_log(doc)
    check("Z0 all 20 toys present", len(per) == 20, f"{len(per)} toys")
    check_auroc(per)
    check_bootstrap(per, base)
    check_doc()
    if not args.no_data:
        check_nn(per)
        check_b0_nearest(per)
        check_pixel(per)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
