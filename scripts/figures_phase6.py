"""Phase 6 figures (docs/figures/phase6/): score shift from renders to photos, and per-toy AUROC.

Run:  python -m scripts.figures_phase6
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.figures_phase1 import COLOR, INK2, style  # noqa: E402

RES = Path("results/phase6")
FIG = Path("docs/figures/phase6")


def z_sim(toys):
    lab, z = [], []
    for t in toys:
        with open(f"results/phase5/test/scores_{t}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["folder"] in ("good", "Missing", "Stains"):
                    lab.append(r["label"] == "1")
                    z.append(float(r["z"]))
    return np.array(lab), np.array(z)


def z_real(kind, toys):
    lab, z = [], []
    for t in toys:
        with open(RES / kind / f"scores_{t}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lab.append(r["label"] == "1")
                z.append(float(r["z"]))
    return np.array(lab), np.array(z)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    res = json.loads(Path("results/phase6_madreal.json").read_text())
    real = sorted(res["per_toy"])
    sim = [res["per_toy"][t]["sim_toy"] for t in real]
    th = json.loads(Path("results/phase5/thresholds.json").read_text())
    ls, zs = z_sim(sim)
    lr, zr = z_real("primary", real)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(min(zs.min(), zr.min()), max(np.percentile(zs, 99.5), zr.max()), 70)
    for lab, z, name, ls_ in ((ls, zs, "renders (MAD-Sim test)", "-"), (lr, zr, "real photos (MAD-Real)", ":")):
        ax.hist(z[~lab], bins=bins, density=True, histtype="step", linewidth=2, linestyle=ls_, color=COLOR["good"], label=f"good, {name}")
        ax.hist(z[lab], bins=bins, density=True, histtype="step", linewidth=2, linestyle=ls_, color=COLOR["Missing"], label=f"defective, {name}")
    for v, txt, ha, y in ((th["t_low"], "accept below ", "right", 0.97), (th["t_high"], " reject above", "left", 0.90)):
        ax.axvline(v, color=INK2, linewidth=1, linestyle="--")
        ax.text(v, ax.get_ylim()[1] * y, txt, fontsize=8.5, color=INK2, va="top", ha=ha)
    ax.set_xlabel("standardised PatchCore score z (MAD-Sim per-toy scale, Phase 5 thresholds)")
    ax.set_ylabel("density")
    ax.set_title("Same 10 toys, same frozen model: every real photo lands above the reject threshold", loc="left")
    ax.legend(loc="upper center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "score_shift.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(real))
    p = [100 * res["per_toy"][t]["primary_image_auroc"] for t in real]
    r = [100 * res["per_toy"][t]["reference_image_auroc"] for t in real]
    ax.bar(x - 0.2, p, 0.4, color=COLOR["test"], label="bank from renders (primary)")
    ax.bar(x + 0.2, r, 0.4, color=COLOR["good"], label="bank from real good photos (reference)")
    ax.axhline(50, color=INK2, linestyle="--", linewidth=1)
    ax.text(len(real) - 0.5, 51, "chance", fontsize=8.5, color=INK2, ha="right")
    ax.set_xticks(x, real)
    ax.set_ylim(0, 105)
    ax.set_ylabel("image AUROC (%)")
    ax.set_title("Per-toy image AUROC on real photos (5 good photos per toy: descriptive only)", loc="left")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "per_toy_auroc.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
