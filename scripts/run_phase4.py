"""Phase 4: score the candidates C1-C4 on the MAD-Sim selection split (prereg/phase3_criteria.json + phase4_addendum.json).

Run (one worker; start a second worker with the other half of the toys):
  python -m scripts.run_phase4 --setting c3 --toys 01Gorilla 02Unicorn ... --worker w1
  python -m scripts.run_phase4 --setting c1_224 | c1_448 | c2 | c4 ...
Settings written: c1_224, c1_448, c2_rot4, c2_rot8, c3_k5, c3_k10, c3_k20, c4.
Per setting and toy: results/phase4/<setting>/scores_<toy>.csv and metrics_<toy>.json (no file is shared between
workers); maps and patch scores in data/features/madsim/<toy>/ (git-ignored). Every read is logged per worker in
results/phase4/logs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase3 import metrics_for, selection_items
from vdi import eda as E
from vdi import features as Fe
from vdi import patchcore as P
from vdi import pose as Q
from vdi.data import MAD_SIM, GuardedReader, load_split

OUT = Path("results/phase4")
CACHE = Path("data/features/madsim")
BATCH = 8
K_B1 = int(0.10 * 210 * 784)  # 16,464: B1's bank size, kept for C2


def toy_inputs(reader, split, toy):
    items = selection_items(split, toy)
    train_paths = [MAD_SIM / toy / "train" / "good" / n for n in E.natural(p.name for p in (MAD_SIM / toy / "train" / "good").iterdir())]
    masks = np.stack([Fe.to_mask(reader.image(it["mask"])).numpy() if it["mask"] else np.zeros((224, 224), bool) for it in items])
    labels = np.array([it["label"] for it in items])
    return items, train_paths, masks, labels, masks.reshape(len(masks), -1).any(1), [it["folder"] for it in items]


def save(setting, toy, items, scores, patch, grid, masks, labels, has_px, folders, extra: dict, cpu: dict):
    d = OUT / setting
    d.mkdir(parents=True, exist_ok=True)
    maps = P.heatmap(patch, grid=grid).astype(np.float32)
    np.save(CACHE / toy / f"maps_{setting}.npy", maps)
    np.save(CACHE / toy / f"patch_{setting}.npy", patch.numpy())
    with open(d / f"scores_{toy}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["folder", "number", "label", "has_pixels", "score"])
        for it, s, hp in zip(items, scores, has_px):
            w.writerow([it["folder"], it["number"], it["label"], int(hp), repr(float(s))])
    m = metrics_for(labels, scores, masks, maps, has_px, folders)
    (d / f"metrics_{toy}.json").write_text(json.dumps({**m, **extra, "cpu_seconds": cpu}, indent=2) + "\n", newline="\n")
    print(f"{setting:8s} {toy:12s} image {m['image_auroc']:6.2f} pixel {m['pixel_auroc']:6.2f} PRO {m['pro']:6.2f}  "
          f"cpu {sum(cpu.values()):.0f}s", flush=True)


def extract(paths_or_images, embed, transform, cache: Path | None):
    if cache is not None and cache.exists():
        return torch.from_numpy(np.load(cache))
    out = []
    for s in range(0, len(paths_or_images), BATCH):
        out.append(embed(torch.stack([transform(im.convert("RGB")) for im in paths_or_images[s:s + BATCH]])))
    f = torch.cat(out)
    if cache is not None:
        np.save(cache, f.numpy())
    return f


# ---------- candidates ----------

def run_c1(size, toy, reader, split, models):
    items, train_paths, masks, labels, has_px, folders = toy_inputs(reader, split, toy)
    tf, dino = Q.dino_transform(size), models["dino"]
    t0 = time.process_time()
    ftr = extract([reader.image(p) for p in train_paths], dino, tf, CACHE / toy / f"c1_{size}_train.npy")
    fte = extract([reader.image(it["path"]) for it in items], dino, tf, CACHE / toy / f"c1_{size}_selection.npy")
    t_feat = time.process_time() - t0
    t0 = time.process_time()
    model = P.PatchCore().fit(ftr)
    t_core = time.process_time() - t0
    np.save(CACHE / toy / f"coreset_c1_{size}.npy", model.coreset_index)
    t0 = time.process_time()
    scores, patch = model.score(fte)
    t_score = time.process_time() - t0
    save(f"c1_{size}", toy, items, scores, patch, size // 14, masks, labels, has_px, folders,
         {"bank_vectors": int(len(model.coreset_index))}, {"features": t_feat, "coreset": t_core, "scoring": t_score})


def run_c2(toy, reader, split, models):
    items, train_paths, masks, labels, has_px, folders = toy_inputs(reader, split, toy)
    backbone = models["wrn"]
    fte = torch.from_numpy(np.load(CACHE / toy / "selection.npy"))          # B1 selection features (Phase 3 cache)
    base = np.load(CACHE / toy / "train.npy", mmap_mode="r")                # variant 0 = the unrotated views
    n, p, d = base.shape
    tmp = CACHE / toy / "_c2_variants.npy"
    t0 = time.process_time()
    var = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(8, n, p, d))
    var[0] = base
    views = [reader.image(pth) for pth in train_paths]
    for v in range(1, 8):
        for s in range(0, n, BATCH):
            x = torch.stack([Fe.to_input(Q.dihedral_variant(im, v)) for im in views[s:s + BATCH]])
            var[v, s:s + BATCH] = Fe.embed(backbone, x).numpy()
    var.flush()
    t_feat = time.process_time() - t0
    flat = None
    try:
        for name, nv in Q.C2_SETTINGS.items():
            flat = var[:nv].reshape(nv * n * p, d)
            t0 = time.process_time()
            z = P.project(flat, d)
            idx = P.greedy_on_projection(z, K_B1)
            del z
            bank = torch.from_numpy(np.asarray(flat[np.sort(idx)]))
            t_core = time.process_time() - t0
            np.save(CACHE / toy / f"coreset_c2_{name}.npy", idx)
            np.save(CACHE / toy / f"bank_c2_{name}.npy", bank.numpy())
            t0 = time.process_time()
            scores, patch = Q.score_with_bank(bank, fte)
            t_score = time.process_time() - t0
            save(f"c2_{name}", toy, items, scores, patch, 28, masks, labels, has_px, folders,
                 {"bank_vectors": int(len(idx)), "bank_candidates": int(nv * n * p),
                  "share_of_bank_from_rotated_or_mirrored": float((idx >= n * p).mean())},
                 {"features_all_variants": t_feat, "coreset": t_core, "scoring": t_score})
    finally:
        # Windows cannot delete a file that is still memory-mapped: drop every view, close the map, then delete
        mm = getattr(var, "_mmap", None)
        del flat, var
        if mm is not None:
            mm.close()
        import gc
        gc.collect()
        os.remove(tmp)


def run_c3(toy, reader, split, models):
    items, train_paths, masks, labels, has_px, folders = toy_inputs(reader, split, toy)
    ftr = torch.from_numpy(np.load(CACHE / toy / "train.npy"))
    fte = torch.from_numpy(np.load(CACHE / toy / "selection.npy"))
    for k in (5, 10, 20):
        t0 = time.process_time()
        scores, patch, idx = Q.score_matched(ftr, fte, k)
        t_score = time.process_time() - t0
        np.save(CACHE / toy / f"retrieved_c3_k{k}.npy", idx)
        save(f"c3_k{k}", toy, items, scores, patch, 28, masks, labels, has_px, folders, {"k": k}, {"scoring": t_score})


def run_c4(toy, reader, split, models, cfg):
    items, train_paths, masks, labels, has_px, folders = toy_inputs(reader, split, toy)
    size = cfg["c1_size"]
    ftr = torch.from_numpy(np.load(CACHE / toy / f"c1_{size}_train.npy"))
    fte = torch.from_numpy(np.load(CACHE / toy / f"c1_{size}_selection.npy"))
    grid = size // 14
    if cfg["partner"] == "C3":
        t0 = time.process_time()
        scores, patch, idx = Q.score_matched(ftr, fte, cfg["c3_k"])
        np.save(CACHE / toy / "retrieved_c4.npy", idx)
        save("c4", toy, items, scores, patch, grid, masks, labels, has_px, folders, {"config": cfg},
             {"scoring": time.process_time() - t0})
        return
    # C1 + C2: DINOv2 features of the dihedral variants, coreset of C1's bank size
    nv = Q.C2_SETTINGS[cfg["c2_setting"]]
    tf, dino = Q.dino_transform(size), models["dino"]
    views = [reader.image(p) for p in train_paths]
    t0 = time.process_time()
    feats = [ftr] + [extract([Q.dihedral_variant(im, v) for im in views], dino, tf, None) for v in range(1, nv)]
    flat = torch.cat(feats).reshape(-1, ftr.shape[-1])
    t_feat = time.process_time() - t0
    t0 = time.process_time()
    k = int(0.10 * ftr.shape[0] * ftr.shape[1])
    idx = P.approx_greedy_coreset(flat, k=k)
    bank = flat[torch.from_numpy(np.sort(idx))]
    np.save(CACHE / toy / "coreset_c4.npy", idx)
    t_core = time.process_time() - t0
    t0 = time.process_time()
    scores, patch = Q.score_with_bank(bank, fte)
    save("c4", toy, items, scores, patch, grid, masks, labels, has_px, folders, {"config": cfg, "bank_vectors": k},
         {"features_all_variants": t_feat, "coreset": t_core, "scoring": time.process_time() - t0})


def main(argv=None) -> int:
    split = load_split()
    toys = sorted(split)
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["c1_224", "c1_448", "c2", "c3", "c4"])
    ap.add_argument("--toys", nargs="+", default=toys, choices=toys)
    ap.add_argument("--worker", default="w1")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    reader = GuardedReader("phase4", {"selection"}, split)
    models = {}
    if args.setting.startswith("c1") or args.setting == "c4":
        models["dino"] = Q.Dino()
    if args.setting == "c2":
        models["wrn"] = Fe.Backbone()
    cfg = json.loads((OUT / "c4_config.json").read_text()) if args.setting == "c4" else None
    for toy in args.toys:
        if args.setting.startswith("c1"):
            run_c1(int(args.setting.split("_")[1]), toy, reader, split, models)
        elif args.setting == "c2":
            run_c2(toy, reader, split, models)
        elif args.setting == "c3":
            run_c3(toy, reader, split, models)
        else:
            run_c4(toy, reader, split, models, cfg)
        reader.save_log(OUT / "logs" / f"access_{args.setting}_{args.worker}.csv.gz", merge=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
