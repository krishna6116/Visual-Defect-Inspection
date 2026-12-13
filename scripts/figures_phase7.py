"""Phase 7 figure (docs/figures/phase7/): float vs INT8 standardised scores on the calibration split.

Run:  python -m scripts.figures_phase7
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.figures_phase1 import COLOR, INK2, style  # noqa: E402
from scripts.run_phase7 import scores_of  # noqa: E402

FIG = Path("docs/figures/phase7")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    th = json.loads(Path("results/phase5/thresholds.json").read_text())
    f, q = scores_of("float"), scores_of("deployed")
    zf, zq = np.array([r[5] for r in f]), np.array([r[5] for r in q])
    lab = np.array([r[3] for r in f])

    def band(z):
        return np.where(z < th["t_low"], 0, np.where(z < th["t_high"], 1, 2))
    changed = band(zf) != band(zq)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(zf[~lab], zq[~lab], s=10, color=COLOR["good"], alpha=0.7, label=f"good ({(~lab).sum()})")
    ax.scatter(zf[lab], zq[lab], s=6, color=COLOR["Missing"], alpha=0.35, label=f"defective ({lab.sum()})")
    ax.scatter(zf[changed], zq[changed], s=60, facecolors="none", edgecolors=INK2, linewidths=1.2, label=f"decision changed ({changed.sum()})")
    lo, hi = min(zf.min(), zq.min()), max(np.percentile(zf, 99.5), np.percentile(zq, 99.5))
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8)
    for v in (th["t_low"], th["t_high"]):
        ax.axvline(v, color=INK2, linestyle="--", linewidth=0.8)
        ax.axhline(v, color=INK2, linestyle="--", linewidth=0.8)
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel("z, ONNX float"), ax.set_ylabel("z, INT8 network + float16 bank")
    ax.set_title("INT8 vs float on the calibration split (dashed: thresholds)", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "int8_vs_float.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"Figure written to {FIG}")


if __name__ == "__main__":
    main()
