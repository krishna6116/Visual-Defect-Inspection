"""Phase 2 figures: example heatmaps per category and our scores against the paper.

Run:  python -m scripts.figures_phase2 [--categories bottle screw]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.figures_phase1 import COLOR, INK, INK2, SURFACE, style  # noqa: E402
from vdi import features as Fe  # noqa: E402
from vdi.data import MVTEC, GuardedReader, load_split  # noqa: E402

FIG = Path("docs/figures/phase2")
CACHE = Path("data/features/mvtec")
PREREG = json.loads(Path("prereg/phase2_reproduction.json").read_text())


def examples(cat: str):
    with open(f"results/phase2/scores_{cat}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["i"] = i
    bad = [r for r in rows if r["label"] == "1"]
    good = [r for r in rows if r["label"] == "0"]
    kinds = sorted({r["defect"] for r in bad})
    picks = [min((r for r in bad if r["defect"] == k), key=lambda r: r["file"]) for k in kinds[:3]]
    picks.append(max(good, key=lambda r: float(r["image_score"])))  # the good image that looks most suspicious
    return picks


def fig_heatmaps_all(cats, reader):
    """One row per category: four examples, heatmap over the image, true defect outlined."""
    fig, axes = plt.subplots(len(cats), 4, figsize=(9.5, 2.45 * len(cats)))
    for k, cat in enumerate(cats):
        maps = np.load(CACHE / cat / "maps.npy")
        vmax = np.percentile(maps, 99.5)
        picks = examples(cat)
        for j in range(len(picks), 4):
            axes[k, j].axis("off")
        for j, r in enumerate(picks):
            ax = axes[k, j]
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            img = Fe.image_transform.transforms[1](Fe.image_transform.transforms[0](
                reader.image(MVTEC / cat / "test" / r["file"]).convert("RGB")))
            ax.imshow(img)
            ax.imshow(maps[r["i"]], cmap="inferno", alpha=0.5, vmin=0, vmax=vmax)
            if r["defect"] != "good":
                m = Fe.to_mask(reader.image(MVTEC / cat / "ground_truth" / r["defect"] /
                                            r["file"].split("/")[1].replace(".png", "_mask.png"))).numpy()
                ax.contour(m, levels=[0.5], colors=["#1baf7a"], linewidths=1.2)
            ax.set_title(f"{r['defect'] if r['defect'] != 'good' else 'good (most suspicious)'}", fontsize=8,
                         fontweight="normal", color=INK2)
            if j == 0:
                ax.set_ylabel(cat, fontsize=10, color=INK)
    fig.suptitle("PatchCore heatmaps on MVTec AD (bright = unusual; green outline = true defect)", x=0.01, ha="left",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "heatmaps_all.png", dpi=80, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig_heatmaps(cats, reader):
    picks = {c: examples(c) for c in cats}
    ncol = max(len(v) for v in picks.values())
    fig, axes = plt.subplots(2 * len(cats), ncol, figsize=(2.6 * ncol, 5.4 * len(cats)))
    axes = np.atleast_2d(axes)
    for k, cat in enumerate(cats):
        maps = np.load(CACHE / cat / "maps.npy")
        vmax = np.percentile(maps, 99.5)
        for j in range(ncol):
            top, bot = axes[2 * k, j], axes[2 * k + 1, j]
            for ax in (top, bot):
                ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
            if j >= len(picks[cat]):
                top.axis("off"), bot.axis("off")
                continue
            r = picks[cat][j]
            img = Fe.image_transform.transforms[1](Fe.image_transform.transforms[0](
                reader.image(MVTEC / cat / "test" / r["file"]).convert("RGB")))
            top.imshow(img)
            if r["defect"] != "good":
                m = Fe.to_mask(reader.image(MVTEC / cat / "ground_truth" / r["defect"] /
                                            r["file"].split("/")[1].replace(".png", "_mask.png"))).numpy()
                top.contour(m, levels=[0.5], colors=[COLOR["Missing"]], linewidths=1.5)
            top.set_title(f"{cat}: {r['defect']}\nscore {float(r['image_score']):.2f}", fontsize=9,
                          fontweight="normal", color=INK2)
            bot.imshow(img)
            bot.imshow(maps[r["i"]], cmap="inferno", alpha=0.55, vmin=0, vmax=vmax)
            if r["defect"] == "good":
                top.set_title(f"{cat}: most suspicious good\nscore {float(r['image_score']):.2f}", fontsize=9,
                              fontweight="normal", color=INK2)
    fig.suptitle("Top: test image (orange outline = true defect). Bottom: PatchCore heatmap (bright = unusual)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    name = "heatmaps_" + "_".join(cats) + ".png" if len(cats) <= 2 else "heatmaps_all.png"
    fig.savefig(FIG / name, dpi=110, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig_vs_paper():
    res = json.loads(Path("results/phase2/metrics.json").read_text())
    tgt = PREREG["targets_percent"]
    cats = [c for c in tgt["categories"] if c in res]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    for ax, key, title in zip(axes, ("image_auroc", "pixel_auroc", "pro"), ("Image AUROC", "Pixel AUROC", "PRO")):
        y = np.arange(len(cats))
        ours = np.array([res[c][key] for c in cats])
        paper = np.array([tgt[key][c] for c in cats])
        for i in y:
            ax.plot([paper[i], ours[i]], [i, i], color=INK2, linewidth=1)
        ax.scatter(paper, y, s=42, color=COLOR["train"], label="paper (PatchCore-10%)", zorder=3,
                   edgecolor=SURFACE, linewidth=1.5)
        ax.scatter(ours, y, s=42, color=COLOR["test"], label="ours", zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ax.set_yticks(y, cats), ax.invert_yaxis()
        ax.set_title(f"{title}: ours {np.mean(ours):.1f} vs paper {tgt[key]['mean']} (mean)", loc="left")
        ax.set_xlabel("%")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, bbox_to_anchor=(1, 1.04))
    fig.tight_layout()
    fig.savefig(FIG / "ours_vs_paper.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+")
    args = ap.parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    reader = GuardedReader("phase2", set(), load_split())
    cats = args.categories or PREREG["targets_percent"]["categories"]
    if args.categories:
        fig_heatmaps(cats, reader)
    else:
        fig_heatmaps_all(cats, reader)
    fig_vs_paper()
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
