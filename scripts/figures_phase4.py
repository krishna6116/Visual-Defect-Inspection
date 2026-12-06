"""Phase 4 figures (docs/figures/phase4/): candidates vs PatchCore with intervals, per defect type, per toy.

Run:  python -m scripts.figures_phase4
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.figures_phase1 import COLOR, INK2, SURFACE, style  # noqa: E402

RES = Path("results/phase4")
FIG = Path("docs/figures/phase4")
CAND = ("C1", "C2", "C3", "C4")
PAL = {"B1": "#8a8984", "C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "C4": "#eda100"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    s = json.loads((RES / "selection.json").read_text())
    boots, chosen = s["bootstrap_vs_b1"], s["chosen_settings"]

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(CAND))
    for i, c in enumerate(CAND):
        b = boots[c]
        lo, hi = 100 * b["diff_ci95"][0], 100 * b["diff_ci95"][1]
        ax.plot([lo, hi], [i, i], color=PAL[c], linewidth=3, solid_capstyle="round")
        ax.scatter([100 * b["diff"]], [i], s=60, color=PAL[c], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(hi + 0.4, i, f"{100 * b['diff']:+.1f}  (Holm p {s['holm'][c]['p_holm']:.3f})", va="center", fontsize=9, color=INK2)
    ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(y, [f"{c} ({chosen[c]})" for c in CAND]), ax.invert_yaxis()
    ax.set_xlabel("difference from PatchCore in mean image AUROC (points), 95% interval")
    ax.set_title("Each candidate against PatchCore (selection split)", loc="left")
    xmin = min(100 * boots[c]["diff_ci95"][0] for c in CAND)
    xmax = max(100 * boots[c]["diff_ci95"][1] for c in CAND)
    ax.set_xlim(xmin - 1, xmax + 9)
    save(fig, "candidates.png")

    types = ("Burrs", "Missing", "Stains")
    series = [("B1", s["b1"])] + [(c, s["summary"][c]) for c in CAND]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.16
    for k, (name, m) in enumerate(series):
        vals = [m[f"image_auroc_{d}"] for d in types]
        ax.bar(np.arange(3) + (k - 2) * w, vals, width=w, color=PAL[name], edgecolor=SURFACE, linewidth=2,
               label=name if name == "B1" else f"{name} ({chosen[name]})")
    ax.set_xticks(range(3), types), ax.set_ylim(40, 100), ax.set_ylabel("mean image AUROC (%)")
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    ax.set_title("By defect type: no single idea is best everywhere", loc="left", pad=26)
    ax.grid(axis="x", visible=False)
    save(fig, "by_type.png")

    toys = sorted(json.loads(Path("prereg/split_madsim.json").read_text())["split"])
    per = json.loads(Path("results/phase3/per_toy.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 7.5))
    yy = np.arange(len(toys))
    ax.scatter([per[t]["B1"]["image_auroc"] for t in toys], yy, s=36, color=PAL["B1"], label="B1 PatchCore", zorder=3,
               edgecolor=SURFACE, linewidth=1.2)
    for c in CAND:
        vals = [json.loads((RES / chosen[c] / f"metrics_{t}.json").read_text())["image_auroc"] for t in toys]
        ax.scatter(vals, yy, s=30, color=PAL[c], label=f"{c} ({chosen[c]})", zorder=3, edgecolor=SURFACE, linewidth=1.2)
    ax.set_yticks(yy, [t[2:] for t in toys]), ax.invert_yaxis()
    ax.set_xlabel("image AUROC (%), selection split")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    ax.set_title("Per toy: the ideas help some toys and hurt others", loc="left", pad=40)
    save(fig, "per_toy.png")
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
