"""Phase 4 breakdown by angle coverage (descriptive; the guide's 'break the results down by ... angle coverage').

Added 2026-12-08, after the Phase 4 decision. It cannot change that decision and uses no new model runs.

Angle coverage of a selection image = its Phase 1 distance to the nearest training view (64 x 64 grayscale,
results/phase1/test_nearest_train.csv). The 1,676 selection images are cut into thirds (near / middle / far) at
the pooled 1/3 and 2/3 quantiles. For each third and each method (B1 and the chosen setting of C1-C4):
* detection: mean over toys of AUROC(defective images in that third vs all good images of the toy)
* false alarms: mean over toys of AUROC(all defective images of the toy vs good images in that third)
  (low when the third's good images score high, i.e. look like false alarms)
Toys without images of the needed kind in a third are left out of that cell (count reported). Difference to B1 with a
paired bootstrap (2,000 resamples within toys, seed 0). Descriptive: no multiple-comparison correction, no decision.

Run:  python -m scripts.angle_coverage_phase4   -> results/phase4/angle_coverage.json, docs/figures/phase4/angle_coverage.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.analyze_phase4 import read_scores, toys  # noqa: E402
from scripts.figures_phase1 import INK2, SURFACE, style  # noqa: E402
from scripts.figures_phase4 import PAL  # noqa: E402
from vdi import stats as S  # noqa: E402

RES = Path("results/phase4")
OUT = RES / "angle_coverage.json"
FIG = Path("docs/figures/phase4/angle_coverage.png")
GROUPS = ("near", "middle", "far")


def distances():
    with open("results/phase1/test_nearest_train.csv", encoding="utf-8") as f:
        return {(r["toy"], r["folder"], int(r["number"])): float(r["distance"]) for r in csv.DictReader(f)}


def main():
    sel = json.loads((RES / "selection.json").read_text())
    methods = {"B1": "B1", **sel["chosen_settings"]}
    dist = distances()
    ts = toys()
    all_d = np.array([dist[k] for k in dist])
    cuts = np.quantile(all_d, [1 / 3, 2 / 3])

    def group(d):
        return GROUPS[int(np.searchsorted(cuts, d, side="right"))]

    data = {}  # toy -> (labels, groups, {method: scores})
    for t in ts:
        key, lab, _ = read_scores("B1", t)
        grp = [group(dist[(t, f, n)]) for f, n in key]
        sc = {}
        for m, s in methods.items():
            k2, l2, v = read_scores(s, t)
            assert k2 == key and l2 == lab
            sc[m] = np.asarray(v)
        data[t] = (np.asarray(lab, bool), np.asarray(grp), sc)

    out = {"note": __doc__.strip().split("\n\n")[0], "cut_points_distance": cuts.tolist(),
           "images_per_group": {g: int(sum((data[t][1] == g).sum() for t in ts)) for g in GROUPS},
           "good_per_group": {g: int(sum(((data[t][1] == g) & ~data[t][0]).sum() for t in ts)) for g in GROUPS},
           "methods": methods, "detection": {}, "false_alarms": {}}
    for kind in ("detection", "false_alarms"):
        for g in GROUPS:
            cell = {}
            per_toy = {}
            for t in ts:
                lab, grp, sc = data[t]
                keep = (~lab | (grp == g)) if kind == "detection" else (lab | (grp == g))
                if lab[keep].any() and (~lab[keep]).any():
                    per_toy[t] = (lab[keep], {m: sc[m][keep] for m in methods})
            cell["toys"] = len(per_toy)
            for m in methods:
                if m == "B1":
                    cell["B1"] = float(np.mean([S.auroc(l, s["B1"]) for l, s in per_toy.values()]))
                    continue
                b = S.bootstrap_primary({t: (l, s["B1"], s[m]) for t, (l, s) in per_toy.items()}, n_boot=2000, seed=0)
                cell[m] = {"auroc": b["b"], "diff": b["diff"], "diff_ci95": b["diff_ci95"]}
            out[kind][g] = cell
    OUT.write_text(json.dumps(out, indent=2) + "\n", newline="\n")

    style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, kind, title in zip(axes, ("detection", "false_alarms"),
                               ("Defective images, by how far they are from training views",
                                "Good images, by how far they are from training views
(higher = fewer false alarms than PatchCore)")):
        x = np.arange(3)
        for j, m in enumerate([m for m in methods if m != "B1"]):
            d = np.array([100 * out[kind][g][m]["diff"] for g in GROUPS])
            lo = np.array([100 * out[kind][g][m]["diff_ci95"][0] for g in GROUPS])
            hi = np.array([100 * out[kind][g][m]["diff_ci95"][1] for g in GROUPS])
            xx = x + (j - 1.5) * 0.17
            ax.vlines(xx, lo, hi, color=PAL[m], linewidth=2.5)
            ax.scatter(xx, d, s=45, color=PAL[m], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                       label=f"{m} ({methods[m]})")
        ax.axhline(0, color=INK2, linewidth=1, linestyle="--")
        ax.set_xticks(x, [f"{g}\n({out['images_per_group'][g]} images)" for g in GROUPS])
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("difference from PatchCore, mean image AUROC (points)")
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG, dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    for kind in ("detection", "false_alarms"):
        for g in GROUPS:
            c = out[kind][g]
            print(f"{kind:12s} {g:6s} toys {c['toys']:2d}  B1 {100 * c['B1']:.1f}  " +
                  "  ".join(f"{m} {100 * c[m]['diff']:+.1f} [{100 * c[m]['diff_ci95'][0]:+.1f},{100 * c[m]['diff_ci95'][1]:+.1f}]"
                            for m in methods if m != "B1"))


if __name__ == "__main__":
    main()
