"""Phase 1 figures (docs/figures/phase1/), drawn from results/phase1/ plus a few images read through the guard.

Colours: the validated default categorical palette, in fixed order (Burrs blue, Missing orange, Stains aqua);
good parts in neutral grey. Static PNGs, light surface.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vdi import eda as E  # noqa: E402
from vdi.data import MAD_SIM  # noqa: E402

OUT = Path("results/phase1")
FIG = Path("docs/figures/phase1")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"Burrs": "#2a78d6", "Missing": "#eb6834", "Stains": "#1baf7a", "good": "#8a8984",
         "test": "#2a78d6", "train": "#eb6834"}
GRID_TOYS = ("01Gorilla", "06Bird", "16Cat")
GRID_VIEWS = ((7, 0), (7, 90), (7, 180), (7, -90), (46, 45), (85, 0), (-46, 45), (-85, 0))


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def rows(name):
    with open(OUT / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig_angle_grid(reader, poses):
    fig, axes = plt.subplots(len(GRID_TOYS), len(GRID_VIEWS), figsize=(14, 5.6))
    for r, toy in enumerate(GRID_TOYS):
        mine = [p for p in poses if p["toy"] == toy]
        for c, (el, az) in enumerate(GRID_VIEWS):
            p = min(mine, key=lambda q: (float(q["elevation_deg"]) - el) ** 2
                    + (((float(q["azimuth_deg"]) - az + 180) % 360) - 180) ** 2)
            ax = axes[r, c]
            ax.imshow(reader.image(MAD_SIM / toy / "train" / "good" / p["file"]))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"elev {float(p['elevation_deg']):.0f}°, azim {float(p['azimuth_deg']):.0f}°",
                             fontsize=9, fontweight="normal", color=INK2)
            if c == 0:
                ax.set_ylabel(toy[2:], fontsize=10, color=INK)
    fig.suptitle("The same good toy looks completely different from each training camera", x=0.01, ha="left",
                 fontweight="bold")
    save(fig, "fig1_angle_grid.png")


def fig_poses(poses):
    first = [p for p in poses if p["toy"] == "01Gorilla"]
    cams = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in first])
    cov = E.coverage(cams)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    a.scatter([float(p["azimuth_deg"]) for p in first], [float(p["elevation_deg"]) for p in first],
              s=22, color=COLOR["test"], edgecolor=SURFACE, linewidth=1)
    a.set_xlabel("azimuth (degrees)"), a.set_ylabel("elevation (degrees)")
    a.set_xlim(-185, 185), a.set_ylim(-95, 95), a.set_yticks(range(-90, 91, 30))
    a.set_title("210 training cameras per toy (same grid for all 20 toys)", loc="left")
    az = sorted({round(float(p["azimuth_deg"]), 1) for p in first})
    gaps = [((az[(i + 1) % len(az)] - az[i]) % 360, az[i]) for i in range(len(az))]
    g, start = max(gaps)
    a.axvspan(start, start + g, color=COLOR["Missing"], alpha=0.12, linewidth=0)
    a.text(start + g / 2, 0, f"{g:.0f}° gap", rotation=90, ha="center", va="center", color=INK2, fontsize=9,
           bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 2})
    b.hist(cov["angles"], bins=40, color=COLOR["test"], edgecolor=SURFACE, linewidth=1)
    top = b.get_ylim()[1]
    for v, lab, ha, y in ((cov["median_deg"], "median", "left", 0.97), (cov["max_deg"], "max", "right", 0.6)):
        b.axvline(v, color=INK2, linewidth=1, linestyle="--")
        b.text(v, top * y, f" {lab} {v:.1f}° ", color=INK2, fontsize=9, va="top", ha=ha,
               bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    b.set_xlabel("angle from a random viewing direction to the nearest camera (degrees)")
    b.set_ylabel("directions (of 20,000)")
    b.set_title("How far an unseen angle can be from training", loc="left")
    save(fig, "fig2_pose_coverage.png")


def fig_defect_area():
    sim, mv = rows("mask_areas_madsim.csv"), rows("mask_areas_mvtec.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
    data = [np.array([float(r["area"]) for r in sim if r["defect"] == d]) * 100 for d in E.DEFECTS]
    bp = a.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False,
                   medianprops={"color": INK, "linewidth": 2}, whiskerprops={"color": INK2},
                   capprops={"color": INK2})
    for patch, d in zip(bp["boxes"], E.DEFECTS):
        patch.set(facecolor=COLOR[d], edgecolor=SURFACE, linewidth=2)
    a.set_yticks(range(1, 4), [f"{d}\n(n={len(x)})" for d, x in zip(E.DEFECTS, data)])
    a.set_xscale("log"), a.set_xlabel("defect area (% of image, log scale)")
    a.set_title("MAD-Sim defects (selection split)", loc="left")
    cats = sorted({r["category"] for r in mv},
                  key=lambda c: np.median([float(r["area"]) for r in mv if r["category"] == c]))
    for i, c in enumerate(cats):
        v = np.array([float(r["area"]) for r in mv if r["category"] == c]) * 100
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        b.plot([q1, q3], [i, i], color=COLOR["good"], linewidth=2, solid_capstyle="round")
        b.scatter([med], [i], s=40, color=INK, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    allsim = np.median(np.concatenate(data))
    b.axvline(allsim, color=COLOR["Burrs"], linewidth=1.5, linestyle="--")
    b.text(allsim, -0.9, f" MAD-Sim median {allsim:.2f}%", color=INK2, fontsize=9, va="center")
    b.set_ylim(-1.4, len(cats) - 0.5)
    b.set_yticks(range(len(cats)), cats), b.set_xscale("log")
    b.set_xlabel("defect area (% of image, log scale): dot = median, bar = middle half")
    b.set_title("MVTec AD defects, for comparison", loc="left")
    save(fig, "fig3_defect_area.png")


def fig_nearest(reader):
    near, loo = rows("test_nearest_train.csv"), rows("train_nearest_other.csv")
    fig = plt.figure(figsize=(13, 5.8))
    gs = fig.add_gridspec(2, 8, height_ratios=[1, 1.4], hspace=0.25)
    toy = "06Bird"
    picks = []
    for folder in ("good", *E.DEFECTS):
        cand = sorted((r for r in near if r["toy"] == toy and r["folder"] == folder), key=lambda r: int(r["number"]))
        picks.append(cand[0])
    for i, r in enumerate(picks):
        for j, (path, lab) in enumerate((
                (MAD_SIM / toy / "test" / r["folder"] / f"{r['number']}.png", f"test: {r['folder']} {r['number']}"),
                (MAD_SIM / toy / "train" / "good" / r["nearest_train"], f"nearest train {r['nearest_train']}"))):
            ax = fig.add_subplot(gs[0, 2 * i + j])
            ax.imshow(reader.image(path)), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(lab + (f"\ndistance {float(r['distance']):.1f}" if j == 0 else "\n"), fontsize=8.5,
                         fontweight="normal", color=INK2)
    ax = fig.add_subplot(gs[1, :])
    t = np.array([float(r["distance"]) for r in near])
    tr = np.array([float(r["distance"]) for r in loo])
    bins = np.linspace(0, max(t.max(), tr.max()), 50)
    ax.hist(tr, bins=bins, density=True, histtype="step", color=COLOR["train"], linewidth=2,
            label=f"training image to nearest OTHER training image (n={len(tr):,}), median {np.median(tr):.1f}")
    ax.hist(t, bins=bins, density=True, histtype="step", color=COLOR["test"], linewidth=2,
            label=f"selection test image to nearest training image (n={len(t):,}), median {np.median(t):.1f}")
    ax.set_xlabel("distance between 64 x 64 grayscale images"), ax.set_ylabel("density")
    ax.legend(loc="upper right")
    ax.set_title(f"Test views sit between training views ({toy[2:]} examples above, all toys below)", loc="left")
    save(fig, "fig4_nearest_train.png")


def fig_balance():
    counts = json.loads(Path("results/phase0/counts.json").read_text())["mad_sim"]["classes"]
    toys = E.natural(counts)
    fig, ax = plt.subplots(figsize=(11, 6))
    left = np.zeros(len(toys))
    for folder in ("good", *E.DEFECTS):
        v = np.array([counts[t]["test"].get(folder, 0) for t in toys])
        ax.barh(range(len(toys)), v, left=left, color=COLOR[folder], edgecolor=SURFACE, linewidth=2,
                height=0.72, label=folder)
        left += v
    ax.set_yticks(range(len(toys)), [t[2:] for t in toys]), ax.invert_yaxis()
    ax.set_xlabel("MAD-Sim test images (all splits)"), ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.set_title("Missing parts dominate the test set; good test images are few", loc="left", pad=24)
    save(fig, "fig5_balance.png")


def draw(reader, split) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    poses = rows("poses.csv")
    fig_angle_grid(reader, poses)
    fig_poses(poses)
    fig_defect_area()
    fig_nearest(reader)
    fig_balance()
    print(f"Figures written to {FIG}")
