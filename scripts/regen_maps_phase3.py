"""One-off repair (2026-12-03): re-save Phase 3 heatmaps in float32.

run_phase3.py first saved the heatmaps as float16 to save disk space. That rounds B0's small difference values into
ties, so the verifier's recomputed pixel AUROC differed by up to 0.26 points from the stored metric (which was computed
from float32 maps and is correct). This script rebuilds the float32 maps without changing any result:
* B1 maps from the saved patch scores (vdi.patchcore.heatmap, deterministic);
* B0 by rerunning B0; its image scores must equal results/phase3/scores_<toy>.csv exactly.
Pixel AUROC from the new maps must equal results/phase3/per_toy.json exactly.

Run:  python -m scripts.regen_maps_phase3
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase3 import CACHE, selection_items
from vdi import baselines as B
from vdi import eda as E
from vdi import features as Fe
from vdi import metrics as M
from vdi import patchcore as P
from vdi.data import MAD_SIM, GuardedReader, load_split


def main():
    torch.set_num_threads(1)
    split = load_split()
    per = json.loads(Path("results/phase3/per_toy.json").read_text())
    reader = GuardedReader("phase3", {"selection"}, split)
    for toy in sorted(per):
        items = selection_items(split, toy)
        with open(f"results/phase3/scores_{toy}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        train_paths = [MAD_SIM / toy / "train" / "good" / n for n in E.natural(p.name for p in (MAD_SIM / toy / "train" / "good").iterdir())]
        masks = np.stack([Fe.to_mask(reader.image(it["mask"])).numpy() if it["mask"] else np.zeros((224, 224), bool) for it in items])
        labels = np.array([it["label"] for it in items], bool)
        keep = ~labels | masks.reshape(len(masks), -1).any(1)

        maps1 = P.heatmap(torch.from_numpy(np.load(CACHE / toy / "b1_patch_scores_selection.npy"))).astype(np.float32)
        b0 = B.NaiveDiff().fit(np.stack([B.gray224(reader.image(p)) for p in train_paths]))
        s0, maps0, _ = b0.score(np.stack([B.gray224(reader.image(it["path"])) for it in items]))
        assert [float(r["b0_score"]) for r in rows] == [float(x) for x in s0], f"{toy}: B0 scores changed"
        for name, maps in (("B1", maps1), ("B0", maps0)):
            a = 100 * M.pixel_auroc(masks[keep], maps[keep])
            assert a == per[toy][name]["pixel_auroc"], f"{toy} {name}: {a} != {per[toy][name]['pixel_auroc']}"
        np.save(CACHE / toy / "b1_maps_selection.npy", maps1)
        np.save(CACHE / toy / "b0_maps_selection.npy", maps0.astype(np.float32))
        print(f"{toy}: float32 maps saved; B0 scores and both pixel AUROCs reproduce exactly", flush=True)
    reader.save_log(Path("results/phase3/access_log.csv.gz"), merge=True)


if __name__ == "__main__":
    main()
