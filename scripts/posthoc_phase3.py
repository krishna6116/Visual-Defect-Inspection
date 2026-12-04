"""Phase 3 post hoc note (2026-12-04, after the results; not pre-registered): why Elephant's pixel AUROC is low.

For each toy and defect type on the selection split: B1 pixel AUROC, and the share of mask pixels that lie on the
white background of the test image (pixel within 10 of #ffffff in every channel, 224 frame). A 'Missing' mask outlines
where the absent part would be, so when the part sticks out from the body the mask lies on empty background, which
PatchCore has no reason to flag.

Run:  python -m scripts.posthoc_phase3  -> results/phase3/posthoc_missing_masks.json, docs/figures/phase3/elephant_missing.png
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as sps  # noqa: E402

from scripts.figures_phase1 import COLOR, INK2, style  # noqa: E402
from vdi import features as Fe  # noqa: E402
from vdi import metrics as M  # noqa: E402
from vdi.data import MAD_SIM, GuardedReader, load_split  # noqa: E402

CACHE = Path("data/features/madsim")
OUT = Path("results/phase3/posthoc_missing_masks.json")
FIG = Path("docs/figures/phase3/elephant_missing.png")


def main():
    split = load_split()
    reader = GuardedReader("phase3", {"selection"}, split)
    res = {}
    for toy in sorted(split):
        with open(f"results/phase3/scores_{toy}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        maps = np.load(CACHE / toy / "b1_maps_selection.npy")
        lab = np.array([r["label"] == "1" for r in rows])
        fold = np.array([r["folder"] for r in rows])
        masks = np.zeros(maps.shape, bool)
        on_bg = {d: [] for d in ("Burrs", "Missing", "Stains")}
        for i, r in enumerate(rows):
            if r["label"] == "1":
                masks[i] = Fe.to_mask(reader.image(MAD_SIM / toy / "ground_truth" / r["folder"] / f"{r['number']}_mask.png")).numpy()
                if masks[i].any():
                    img = np.asarray(Fe.image_transform.transforms[1](Fe.image_transform.transforms[0](
                        reader.image(MAD_SIM / toy / "test" / r["folder"] / f"{r['number']}.png").convert("RGB"))), dtype=int)
                    white = (np.abs(img - 255) <= 10).all(axis=2)
                    on_bg[r["folder"]].append(float(white[masks[i]].mean()))
        res[toy] = {}
        for d in on_bg:
            keep = ((fold == d) | ~lab) & (~lab | masks.reshape(len(masks), -1).any(1))
            res[toy][d] = {"pixel_auroc": 100 * M.pixel_auroc(masks[keep], maps[keep]),
                           "mask_share_on_background_median": float(np.median(on_bg[d]))}
    xs = [res[t]["Missing"]["mask_share_on_background_median"] for t in res]
    ys = [res[t]["Missing"]["pixel_auroc"] for t in res]
    rho = sps.spearmanr(xs, ys)
    out = {"note": __doc__.strip().split("\n\n")[0], "per_toy": res,
           "missing_spearman_background_share_vs_pixel_auroc": float(rho.statistic), "spearman_p": float(rho.pvalue),
           "median_background_share_by_type": {d: float(np.median([res[t][d]["mask_share_on_background_median"] for t in res]))
                                               for d in ("Burrs", "Missing", "Stains")}}
    OUT.write_text(json.dumps(out, indent=2) + "\n", newline="\n")

    style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(xs, ys, s=40, color=COLOR["Missing"], edgecolor="#fcfcfb", linewidth=1.5)
    for t, x, y in zip(res, xs, ys):
        if t in ("14Elephant",) or y < 80:
            ax.annotate(t[2:], (x, y), xytext=(5, -3), textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlabel("share of a Missing mask on white background (median per toy)")
    ax.set_ylabel("B1 pixel AUROC, Missing (%)")
    ax.set_title(f"Missing masks drawn over empty background are hard to localise (Spearman {rho.statistic:.2f})", loc="left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=120, bbox_inches="tight", metadata={"Software": None})
    reader.save_log(Path("results/phase3/access_log.csv.gz"), merge=True)
    print(json.dumps({k: out[k] for k in ("missing_spearman_background_share_vs_pixel_auroc", "spearman_p",
                                          "median_background_share_by_type")}, indent=1))
    print("Elephant:", res["14Elephant"])


if __name__ == "__main__":
    main()
