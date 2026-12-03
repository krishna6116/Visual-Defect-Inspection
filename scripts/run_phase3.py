"""Phase 3: baselines B0 (naive) and B1 (PatchCore-10% as reproduced) on the MAD-Sim selection split.

Run:  python -m scripts.run_phase3 [--toys 01Gorilla ...]   (~1.5 hours for all 20 toys on 1 thread)
Reads training views and the selection split only (vdi.data.GuardedReader). Features are cached in
data/features/madsim/<toy>/ (git-ignored). Outputs: results/phase3/scores_<toy>.csv (per image),
results/phase3/per_toy.json (metrics and CPU-time timings per toy).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from vdi import baselines as B
from vdi import eda as E
from vdi import features as Fe
from vdi import metrics as M
from vdi import patchcore as P
from vdi.data import MAD_SIM, GuardedReader, load_split

OUT = Path("results/phase3")
CACHE = Path("data/features/madsim")
LOG = OUT / "access_log.csv.gz"
FOLDERS = ("Burrs", "Missing", "Stains", "good")
BATCH = 8


def selection_items(split: dict, toy: str) -> list[dict]:
    items = []
    for folder in FOLDERS:
        for n in split[toy][folder]["selection"]:
            items.append({"folder": folder, "number": n, "label": int(folder != "good"),
                          "path": MAD_SIM / toy / "test" / folder / f"{n}.png",
                          "mask": None if folder == "good" else MAD_SIM / toy / "ground_truth" / folder / f"{n}_mask.png"})
    return items


def features(reader, backbone, paths, cache: Path):
    if cache.exists():
        return torch.from_numpy(np.load(cache))
    out = []
    for s in range(0, len(paths), BATCH):
        out.append(Fe.embed(backbone, torch.stack([Fe.to_input(reader.image(p)) for p in paths[s:s + BATCH]])))
    f = torch.cat(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, f.numpy())
    return f


def metrics_for(labels, scores, masks, maps, has_pixels, folders) -> dict:
    labels = np.asarray(labels, bool)
    keep = ~labels | has_pixels  # empty-mask rule: drop defective images with no defect pixel from pixel metrics
    res = {"image_auroc": 100 * M.image_auroc(labels, scores),
           "pixel_auroc": 100 * M.pixel_auroc(masks[keep], maps[keep]),
           "pro": 100 * M.pro_score(masks[keep], maps[keep])}
    for d in ("Burrs", "Missing", "Stains"):
        sel = (np.asarray(folders) == d) | ~labels
        res[f"image_auroc_{d}"] = 100 * M.image_auroc(labels[sel], np.asarray(scores)[sel])
    return res


def run_toy(toy, split, reader, backbone) -> dict:
    t_all = time.process_time()
    train_paths = [MAD_SIM / toy / "train" / "good" / f for f in E.natural(p.name for p in (MAD_SIM / toy / "train" / "good").iterdir())]
    items = selection_items(split, toy)
    d = CACHE / toy
    t0 = time.process_time()
    ftrain = features(reader, backbone, train_paths, d / "train.npy")
    ftest = features(reader, backbone, [it["path"] for it in items], d / "selection.npy")
    t_feat = time.process_time() - t0

    masks = np.stack([Fe.to_mask(reader.image(it["mask"])).numpy() if it["mask"] else np.zeros((224, 224), bool)
                      for it in items])
    labels = np.array([it["label"] for it in items])
    has_pixels = masks.reshape(len(masks), -1).any(1)
    folders = [it["folder"] for it in items]

    t0 = time.process_time()
    b1 = P.PatchCore().fit(ftrain)
    t_core = time.process_time() - t0
    t0 = time.process_time()
    s1, patch = b1.score(ftest)
    t_score1 = (time.process_time() - t0) / len(items)
    maps1 = P.heatmap(patch)

    t0 = time.process_time()
    b0 = B.NaiveDiff().fit(np.stack([B.gray224(reader.image(p)) for p in train_paths]))
    s0, maps0, nn0 = b0.score(np.stack([B.gray224(reader.image(it["path"])) for it in items]))
    t_b0 = (time.process_time() - t0) / len(items)

    np.save(d / "b1_patch_scores_selection.npy", patch.numpy())
    np.save(d / "b1_coreset_index.npy", b1.coreset_index)
    np.save(d / "b1_maps_selection.npy", maps1.astype(np.float32))
    np.save(d / "b0_maps_selection.npy", maps0.astype(np.float32))  # float16 rounds B0 into ties

    with open(OUT / f"scores_{toy}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["folder", "number", "label", "has_pixels", "b0_score", "b0_nearest_train", "b1_score"])
        for it, a, j, b, hp in zip(items, s0, nn0, s1, has_pixels):
            w.writerow([it["folder"], it["number"], it["label"], int(hp), repr(float(a)), train_paths[j].name, repr(float(b))])
    return {"n_train": len(train_paths), "n_selection": len(items), "n_defective": int(labels.sum()),
            "n_defective_without_pixels": int((labels.astype(bool) & ~has_pixels).sum()),
            "B0": metrics_for(labels, s0, masks, maps0, has_pixels, folders),
            "B1": metrics_for(labels, s1, masks, maps1, has_pixels, folders),
            "cpu_seconds": {"features_total": t_feat, "b1_coreset": t_core, "b1_scoring_per_image": t_score1,
                            "b0_per_image": t_b0, "toy_total": time.process_time() - t_all}}


def main(argv=None) -> int:
    split = load_split()
    toys = sorted(split)
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys", nargs="+", default=toys, choices=toys)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    reader = GuardedReader("phase3", {"selection"}, split)
    backbone = Fe.Backbone()
    path = OUT / "per_toy.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for toy in args.toys:
        r = run_toy(toy, split, reader, backbone)
        res[toy] = r
        print(f"{toy:12s} B0 image {r['B0']['image_auroc']:6.2f}  B1 image {r['B1']['image_auroc']:6.2f} "
              f"pixel {r['B1']['pixel_auroc']:6.2f} PRO {r['B1']['pro']:6.2f}  cpu {r['cpu_seconds']['toy_total']:.0f}s",
              flush=True)
        path.write_text(json.dumps({t: res[t] for t in toys if t in res}, indent=2) + "\n", newline="\n")
        reader.save_log(LOG, merge=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
