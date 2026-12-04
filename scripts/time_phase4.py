"""Phase 4 timing pass (prereg/phase4_addendum.json, practicality_timing).

100 selection images, 5 per toy (the two lowest-numbered good images and the lowest-numbered image of each defect
folder), each scored alone (batch 1, 1 thread), CPU seconds from the preprocessed tensor
to the image score and heatmap. Banks are built beforehand and not timed. Every timed score must equal the stored one.

Run with nothing else running:  python -m scripts.time_phase4   -> results/phase4/timing.json
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase3 import selection_items
from scripts.run_phase4 import CACHE, OUT
from vdi import features as Fe
from vdi import patchcore as P
from vdi import pose as Q
from vdi.data import GuardedReader, load_split

SETTINGS = ["B1", "c1_224", "c1_448", "c2_rot4", "c2_rot8", "c3_k5", "c3_k10", "c3_k20", "c4"]


def fixed_images(split, toy):
    items = selection_items(split, toy)
    good = sorted((it for it in items if it["folder"] == "good"), key=lambda it: it["number"])[:2]
    bad = [min((it for it in items if it["folder"] == d), key=lambda it: it["number"]) for d in ("Burrs", "Missing", "Stains")]
    return [(items.index(it), it) for it in good + bad]


def stored(setting, toy):
    path = Path("results/phase3") / f"scores_{toy}.csv" if setting == "B1" else OUT / setting / f"scores_{toy}.csv"
    with open(path, encoding="utf-8") as f:
        return [float(r["b1_score" if setting == "B1" else "score"]) for r in csv.DictReader(f)]


def scorer(setting, toy, models, cfg):
    """Returns (transform, embed, score_fn) where score_fn(features (1, P, D)) -> (image score, patch scores)."""
    d = CACHE / toy
    if setting in ("B1", "c2_rot4", "c2_rot8") or setting.startswith("c3"):
        tf, emb = Fe.to_input, lambda x: Fe.embed(models["wrn"], x)
        grid = 28
    else:
        size = cfg["c1_size"] if setting == "c4" else int(setting.split("_")[1])
        tf, emb, grid = Q.dino_transform(size), models["dino"], size // 14
    if setting == "B1":
        train = torch.from_numpy(np.load(d / "train.npy"))
        bank = train.reshape(-1, train.shape[-1])[torch.from_numpy(np.load(d / "b1_coreset_index.npy"))]
    elif setting.startswith("c1"):
        train = torch.from_numpy(np.load(d / f"{setting}_train.npy"))
        bank = train.reshape(-1, train.shape[-1])[torch.from_numpy(np.load(d / f"coreset_{setting}.npy"))]
    elif setting.startswith("c2"):
        bank = torch.from_numpy(np.load(d / f"bank_{setting}.npy"))
    elif setting.startswith("c3") or (setting == "c4" and cfg["partner"] == "C3"):
        k = int(setting.split("_k")[1]) if setting.startswith("c3") else cfg["c3_k"]
        train = torch.from_numpy(np.load(d / ("train.npy" if setting.startswith("c3") else f"c1_{cfg['c1_size']}_train.npy")))
        return tf, emb, grid, lambda f: (lambda s, p, i: (s[0], p))(*Q.score_matched(train, f, k))
    else:  # c4 with C2
        raise NotImplementedError("C4 + C2 bank is rebuilt in run_phase4; time it there")
    return tf, emb, grid, lambda f: (lambda s, p: (s[0], p))(*Q.score_with_bank(bank, f))


def main():
    torch.set_num_threads(1)
    split = load_split()
    reader = GuardedReader("phase4", {"selection"}, split)
    models = {"wrn": Fe.Backbone(), "dino": Q.Dino()}
    cfg = json.loads((OUT / "c4_config.json").read_text())
    out = {"images": 100, "per_setting": {}, "median_seconds_per_image": {}, "max_abs_score_difference": {}}
    for setting in SETTINGS:
        times, diffs = [], []
        for toy in sorted(split):
            tf, emb, grid, fn = scorer(setting, toy, models, cfg)
            ref = stored(setting, toy)
            for i, it in fixed_images(split, toy):
                x = tf(reader.image(it["path"]).convert("RGB"))[None]
                t0 = time.process_time()
                s, patch = fn(emb(x))
                P.heatmap(patch.reshape(1, -1), grid=grid)
                times.append(time.process_time() - t0)
                diffs.append(abs(float(s) - ref[i]))
        out["per_setting"][setting] = {"seconds": times}
        out["median_seconds_per_image"][setting] = float(np.median(times))
        out["max_abs_score_difference"][setting] = float(max(diffs))
        print(f"{setting:8s} median {np.median(times):.3f} s/image  max score diff {max(diffs):.2e}", flush=True)
        (OUT / "timing.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    reader.save_log(OUT / "logs" / "access_timing.csv.gz", merge=True)


if __name__ == "__main__":
    main()
