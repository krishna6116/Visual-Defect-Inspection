"""Phase 2 sensitivity check (post hoc, reported, never used for pass/fail): PRO under the authors' mask convention.

Our pre-registered rule resizes masks with nearest neighbour. The authors' code resizes masks bilinearly and then
casts the float mask to an integer, which keeps only pixels that are exactly 1: each defect shrinks to its interior.
This script recomputes PRO (and pixel AUROC) with that convention from the saved heatmaps.

Run:  python -m scripts.pro_sensitivity_phase2   -> results/phase2/pro_sensitivity.json
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

from vdi import metrics as M
from vdi.data import MVTEC, GuardedReader, load_split

CACHE = Path("data/features/mvtec")
OUT = Path("results/phase2/pro_sensitivity.json")
bilinear = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])


def main():
    cats = json.loads(Path("prereg/phase2_reproduction.json").read_text())["targets_percent"]["categories"]
    reader = GuardedReader("phase2", set(), load_split())
    out = {}
    for cat in cats:
        with open(f"results/phase2/scores_{cat}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        maps = np.load(CACHE / cat / "maps.npy")
        masks = np.zeros(maps.shape, dtype=bool)
        for i, r in enumerate(rows):
            if r["label"] == "1":
                p = MVTEC / cat / "ground_truth" / r["defect"] / r["file"].split("/")[1].replace(".png", "_mask.png")
                masks[i] = (bilinear(reader.image(p).convert("L"))[0] >= 1.0).numpy()
        out[cat] = {"pro_authors_mask_convention": 100 * M.pro_score(masks, maps),
                    "pixel_auroc_authors_mask_convention": 100 * M.pixel_auroc(masks, maps)}
        print(cat, {k: round(v, 2) for k, v in out[cat].items()}, flush=True)
    out["_mean"] = {k: float(np.mean([out[c][k] for c in cats])) for k in out[cats[0]]}
    OUT.write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print("mean", out["_mean"])


if __name__ == "__main__":
    main()
