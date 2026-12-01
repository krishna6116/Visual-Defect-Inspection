"""Phase 2: run our PatchCore-10% on MVTec AD and compare with the paper.

Run:  python -m scripts.run_phase2 --categories bottle screw     (first look)
      python -m scripts.run_phase2                               (all 15)
Features are cached in data/features/mvtec/<category>/ (git-ignored), so a rerun only rescores.
Outputs: results/phase2/scores_<category>.csv (per image), results/phase2/metrics.json (per category,
with timings), data/features/mvtec/<category>/{patch_scores.npy, coreset_index.npy} for the verifier.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from vdi import features as Fe
from vdi import metrics as M
from vdi import patchcore as P
from vdi.data import MVTEC, GuardedReader, load_split

PREREG = json.loads(Path("prereg/phase2_reproduction.json").read_text())
CATS = PREREG["targets_percent"]["categories"]
OUT = Path("results/phase2")
CACHE = Path("data/features/mvtec")
LOG = OUT / "access_log.csv.gz"
BATCH = 8


def listing(cat: str) -> tuple[list[Path], list[dict]]:
    train = sorted((MVTEC / cat / "train" / "good").glob("*.png"))
    test = []
    for kind in sorted(p.name for p in (MVTEC / cat / "test").iterdir()):
        for f in sorted((MVTEC / cat / "test" / kind).glob("*.png")):
            mask = None if kind == "good" else MVTEC / cat / "ground_truth" / kind / f"{f.stem}_mask.png"
            test.append({"path": f, "defect": kind, "label": int(kind != "good"), "mask": mask})
    return train, test


def extract(reader, backbone, paths: list[Path], cache: Path) -> tuple[torch.Tensor, float]:
    if cache.exists():
        return torch.from_numpy(np.load(cache)), float("nan")
    t0, out = time.perf_counter(), []
    for s in range(0, len(paths), BATCH):
        x = torch.stack([Fe.to_input(reader.image(p)) for p in paths[s:s + BATCH]])
        out.append(Fe.embed(backbone, x))
    feats = torch.cat(out)
    secs = (time.perf_counter() - t0) / len(paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, feats.numpy())
    return feats, secs


def run_category(cat: str, reader, backbone) -> dict:
    train, test = listing(cat)
    d = CACHE / cat
    ftrain, t_train = extract(reader, backbone, train, d / "train.npy")
    ftest, t_test = extract(reader, backbone, [r["path"] for r in test], d / "test.npy")

    t0 = time.perf_counter()
    model = P.PatchCore().fit(ftrain)
    t_coreset = time.perf_counter() - t0
    t0 = time.perf_counter()
    img_scores, patch = model.score(ftest)
    t_score = (time.perf_counter() - t0) / len(test)
    maps = P.heatmap(patch)
    np.save(d / "coreset_index.npy", model.coreset_index)
    np.save(d / "patch_scores.npy", patch.numpy())
    np.save(d / "maps.npy", maps.astype(np.float32))

    masks = np.stack([Fe.to_mask(reader.image(r["mask"])).numpy() if r["mask"] else np.zeros((224, 224), bool)
                      for r in test])
    labels = [r["label"] for r in test]
    res = {"n_train": len(train), "n_test": len(test), "n_test_defective": sum(labels),
           "bank_patches": int(ftrain.shape[0] * ftrain.shape[1]), "coreset_patches": int(len(model.coreset_index)),
           "image_auroc": 100 * M.image_auroc(labels, img_scores),
           "pixel_auroc": 100 * M.pixel_auroc(masks, maps),
           "pro": 100 * M.pro_score(masks, maps),  # all test images: normal pixels of good images count in FPR
           "seconds_per_image_features_train": t_train, "seconds_per_image_features_test": t_test,
           "seconds_coreset": t_coreset, "seconds_per_image_scoring": t_score}
    with open(OUT / f"scores_{cat}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "defect", "label", "image_score"])
        for r, s in zip(test, img_scores):
            w.writerow([f"{r['defect']}/{r['path'].name}", r["defect"], r["label"], repr(float(s))])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CATS, choices=CATS)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    reader = GuardedReader("phase2", set(), load_split())  # MVTec only; MAD-Sim test images are not readable
    backbone = Fe.Backbone()
    path = OUT / "metrics.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    for cat in args.categories:
        t0 = time.perf_counter()
        res = run_category(cat, reader, backbone)
        res["seconds_total"] = time.perf_counter() - t0
        allres[cat] = res
        tgt = PREREG["targets_percent"]
        print(f"{cat:11s} image {res['image_auroc']:6.2f} (paper {tgt['image_auroc'][cat]})  pixel {res['pixel_auroc']:6.2f} "
              f"({tgt['pixel_auroc'][cat]})  PRO {res['pro']:6.2f} ({tgt['pro'][cat]})  {res['seconds_total']:.0f}s", flush=True)
        path.write_text(json.dumps({c: allres[c] for c in CATS if c in allres}, indent=2) + "\n", newline="\n")
    reader.save_log(LOG, merge=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
