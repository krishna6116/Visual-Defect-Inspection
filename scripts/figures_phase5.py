"""Phase 5 figures (docs/figures/phase5/): score distributions with the thresholds, and the coverage simulation.

Run:  python -m scripts.figures_phase5
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.figures_phase1 import COLOR, INK2, SURFACE, style  # noqa: E402

RES = Path("results/phase5")
FIG = Path("docs/figures/phase5")
TOYS = sorted(json.loads(Path("prereg/split_madsim.json").read_text())["split"])


def z_of(folder: str):
    lab, z = [], []
    for t in TOYS:
        path = RES / folder / f"scores_{t}.csv"
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lab.append(r["label"] == "1")
                z.append(float(r["z"]))
    return np.array(lab), np.array(z)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    th = json.loads((RES / "thresholds.json").read_text())
    panels = [("calibration", "Calibration split (sets the thresholds)")]
    if (RES / "test" / f"scores_{TOYS[0]}.csv").exists():
        panels.append(("test", "Test split (opened once)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (folder, title) in zip(axes[0], panels):
        lab, z = z_of(folder)
        lo, hi = np.percentile(z, [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(z[~lab], bins=bins, density=True, histtype="step", linewidth=2, color=COLOR["good"], label=f"good ({(~lab).sum()})")
        ax.hist(z[lab], bins=bins, density=True, histtype="step", linewidth=2, color=COLOR["Missing"], label=f"defective ({lab.sum()})")
        ax.axvspan(lo, th["t_low"], color=COLOR["Stains"], alpha=0.08, linewidth=0)
        ax.axvspan(th["t_low"], min(th["t_high"], hi), color="#eda100", alpha=0.10, linewidth=0)
        for v in (th["t_low"], th["t_high"]):
            if lo <= v <= hi:
                ax.axvline(v, color=INK2, linewidth=1, linestyle="--")
        top = ax.get_ylim()[1]
        ax.text(th["t_low"], top * 0.97, "accept ← ", fontsize=8.5, color=INK2, va="top", ha="right")
        ax.text((th["t_low"] + th["t_high"]) / 2, top * 0.86, "human", fontsize=8.5, color=INK2, va="top", ha="center")
        ax.text(th["t_high"], top * 0.97, " → reject", fontsize=8.5, color=INK2, va="top", ha="left")
        ax.set_xlabel("standardised PatchCore score z (per toy)")
        ax.set_title(title, loc="left")
        ax.legend(loc="center right")
    axes[0][0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(FIG / "thresholds.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)

    misses = np.load(RES / "_coverage_misses.npy") if (RES / "_coverage_misses.npy").exists() else None
    if misses is not None:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.hist(100 * misses, bins=30, color=COLOR["test"], edgecolor=SURFACE, linewidth=1)
        ax.axvline(100 * th["alpha"], color=INK2, linestyle="--", linewidth=1)
        ax.axvline(100 * misses.mean(), color=COLOR["Missing"], linewidth=2)
        ax.text(100 * th["alpha"], ax.get_ylim()[1] * 0.95, f" target {100 * th['alpha']:.0f}%", color=INK2, fontsize=9, va="top")
        ax.text(100 * misses.mean(), ax.get_ylim()[1] * 0.8, f" mean {100 * misses.mean():.2f}%", color=COLOR["Missing"], fontsize=9, va="top")
        ax.set_xlabel("miss rate on held-back defects (%)"), ax.set_ylabel("re-splits")
        ax.set_title(f"Coverage simulation: {len(misses):,} re-splits of selection + calibration defects", loc="left")
        fig.tight_layout()
        fig.savefig(FIG / "coverage.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
