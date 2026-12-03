"""Phase 3 figures (docs/figures/phase3/): per-toy AUROC, B1 heatmaps on selection images, false alarms vs distance.

Run:  python -m scripts.figures_phase3
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as sps  # noqa: E402

from scripts.figures_phase1 import COLOR, INK, INK2, SURFACE, style  # noqa: E402
from vdi import features as Fe  # noqa: E402
from vdi.data import MAD_SIM, GuardedReader, load_split  # noqa: E402

RES = Path("results/phase3")
FIG = Path("docs/figures/phase3")
CACHE = Path("data/features/madsim")
NEUTRAL = "#8a8984"


def rows(toy):
    with open(RES / f"scores_{toy}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_per_toy(per, authors):
    toys = sorted(per)
    y = np.arange(len(toys))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    series = (("B0 naive", [per[t]["B0"]["image_auroc"] for t in toys], NEUTRAL),
              ("B1 PatchCore (ours)", [per[t]["B1"]["image_auroc"] for t in toys], COLOR["test"]),
              ("MAD authors' PatchCore", [authors["image_auroc"][t] for t in toys], COLOR["train"]))
    for i in y:
        ax.plot([series[0][1][i], series[1][1][i]], [i, i], color=GRIDLINE, linewidth=1, zorder=1)
    for name, vals, col in series:
        ax.scatter(vals, y, s=40, color=col, label=name, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(50, color=INK2, linewidth=1, linestyle=":")
    ax.text(50.5, len(toys) - 0.3, "guessing", color=INK2, fontsize=9)
    ax.set_yticks(y, [t[2:] for t in toys]), ax.invert_yaxis()
    ax.set_xlabel("image AUROC (%), selection split")
    ax.set_title("PatchCore beats the naive baseline on every toy but stays far from MVTec's 99%", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "per_toy.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


GRIDLINE = "#c3c2b7"


def fig_heatmaps(reader):
    toys = ("01Gorilla", "06Bird", "11Pig", "16Cat")
    fig, axes = plt.subplots(len(toys), 4, figsize=(10, 10.6))
    for k, toy in enumerate(toys):
        rs = rows(toy)
        maps = np.load(CACHE / toy / "b1_maps_selection.npy").astype(np.float32)
        vmax = np.percentile(maps, 99.5)
        picks = []
        for folder in ("Burrs", "Missing", "Stains"):
            cand = [(i, r) for i, r in enumerate(rs) if r["folder"] == folder and r["has_pixels"] == "1"]
            picks.append(min(cand, key=lambda ir: int(ir[1]["number"])))
        good = [(i, r) for i, r in enumerate(rs) if r["label"] == "0"]
        picks.append(max(good, key=lambda ir: float(ir[1]["b1_score"])))
        for j, (i, r) in enumerate(picks):
            ax = axes[k, j]
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            img = Fe.image_transform.transforms[1](Fe.image_transform.transforms[0](
                reader.image(MAD_SIM / toy / "test" / r["folder"] / f"{r['number']}.png").convert("RGB")))
            ax.imshow(img)
            ax.imshow(maps[i], cmap="inferno", alpha=0.5, vmin=0, vmax=vmax)
            if r["folder"] != "good":
                m = Fe.to_mask(reader.image(MAD_SIM / toy / "ground_truth" / r["folder"] / f"{r['number']}_mask.png")).numpy()
                ax.contour(m, levels=[0.5], colors=[COLOR["Stains"]], linewidths=1.2)
            title = r["folder"] if r["folder"] != "good" else "good (most suspicious)"
            ax.set_title(f"{title}\nscore {float(r['b1_score']):.2f}", fontsize=8.5, fontweight="normal", color=INK2)
            if j == 0:
                ax.set_ylabel(toy[2:], fontsize=10, color=INK)
    fig.suptitle("PatchCore heatmaps on toy assemblies (bright = unusual; green outline = true defect)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "heatmaps.png", dpi=100, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig_false_alarms(per):
    with open("results/phase1/test_nearest_train.csv", encoding="utf-8") as f:
        near = {(r["toy"], int(r["number"])): r for r in csv.DictReader(f) if r["folder"] == "good"}
    x, y, gap = [], [], []
    for t in sorted(per):
        good = [r for r in rows(t) if r["label"] == "0"]
        rk = sps.rankdata([float(r["b1_score"]) for r in good]) / len(good)
        for r, q in zip(good, rk):
            n = near[(t, int(r["number"]))]
            x.append(float(n["distance"]))
            y.append(q)
            gap.append(80 <= float(n["nearest_azimuth_deg"]) <= 120)
    x, y, gap = np.array(x), np.array(y), np.array(gap)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(x[~gap], y[~gap], s=22, color=COLOR["test"], edgecolor=SURFACE, linewidth=1, label="nearest view outside the gap")
    ax.scatter(x[gap], y[gap], s=30, color=COLOR["train"], edgecolor=SURFACE, linewidth=1,
               label="nearest view in the 80-120° azimuth gap")
    ax.axhline(0.8, color=INK2, linewidth=1, linestyle="--")
    ax.text(x.min(), 0.81, "top 20% (most false-alarm-like)", color=INK2, fontsize=9)
    ax.set_xlabel("distance to the nearest training view (Phase 1, 64 x 64 grayscale)")
    ax.set_ylabel("B1 score rank within toy (good images)")
    rho = sps.spearmanr(y, x).statistic
    ax.set_title(f"Good images: PatchCore score rank vs distance from training views (Spearman {rho:.2f})", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "false_alarms.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    per = json.loads((RES / "per_toy.json").read_text())
    authors = json.loads((RES / "mad_authors_patchcore.json").read_text())
    reader = GuardedReader("phase3", {"selection"}, load_split())
    fig_per_toy(per, authors)
    fig_heatmaps(reader)
    fig_false_alarms(per)
    reader.save_log(RES / "access_log.csv.gz", merge=True)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
