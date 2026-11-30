"""Phase 1 EDA: measure poses, renders, defect sizes and test-to-training distances; draw the figures.

Run:  python -m scripts.run_phase1              (measurements + figures, ~5 minutes)
      python -m scripts.run_phase1 --figures    (figures only, from the saved results)
Reads MAD-Sim training images and the SELECTION split only, through vdi.data.GuardedReader;
every read is logged to results/phase1/access_log.csv.gz.
Outputs: results/phase1/*.csv, results/phase1/eda.json, docs/figures/phase1/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from vdi import eda as E
from vdi.data import MAD_SIM, MVTEC, GuardedReader, load_split

OUT = Path("results/phase1")
FIG = Path("docs/figures/phase1")
LOG = OUT / "access_log.csv.gz"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:  # repr keeps every float exact (round-trip)
            w.writerow({k: repr(float(v)) if isinstance(v, float) else v for k, v in r.items()})


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def measure(reader: GuardedReader, split: dict) -> dict:
    toys = E.toys()
    t0 = time.time()

    # Q1 poses
    pose_rows = [r for toy in toys for r in E.poses(reader, toy)]
    write_csv(OUT / "poses.csv", pose_rows)
    dirs = {toy: np.array([[r["x"], r["y"], r["z"]] for r in pose_rows if r["toy"] == toy]) for toy in toys}
    unit = {t: d / np.linalg.norm(d, axis=1, keepdims=True) for t, d in dirs.items()}
    same_grid = all(np.allclose(unit[t], unit[toys[0]], atol=1e-6) for t in toys)
    cov = E.coverage(dirs[toys[0]])
    cov.pop("angles")  # per-direction angles: the figure recomputes them
    els = sorted({round(r["elevation_deg"]) for r in pose_rows})
    azs = sorted({round(r["azimuth_deg"], 1) for r in pose_rows if r["toy"] == toys[0]})
    radii = {t: sorted({round(r["radius"], 3) for r in pose_rows if r["toy"] == t}) for t in toys}
    print(f"poses done {time.time() - t0:.0f}s", flush=True)

    # Q5 + training half of Q2: one read per training image
    render_rows, train_vecs, train_files = [], {}, {}
    for toy in toys:
        files = E.natural(p.name for p in (MAD_SIM / toy / "train" / "good").iterdir())
        vecs = []
        for name in files:
            im = reader.image(MAD_SIM / toy / "train" / "good" / name)
            render_rows.append({"toy": toy, "file": name, **E.render_stats(np.asarray(im))})
            vecs.append(E.lowres(im))
        train_vecs[toy], train_files[toy] = np.stack(vecs), files
    write_csv(OUT / "renders.csv", render_rows)
    print(f"training renders done {time.time() - t0:.0f}s", flush=True)

    pose_of = {(r["toy"], r["file"]): r for r in pose_rows}
    loo_rows = []
    for toy in toys:
        dist, idx = E.nearest(train_vecs[toy], train_vecs[toy], exclude_self=True)
        for f, d, i in zip(train_files[toy], dist, idx):
            loo_rows.append({"toy": toy, "file": f, "nearest_train": train_files[toy][i], "distance": float(d)})
    write_csv(OUT / "train_nearest_other.csv", loo_rows)

    # Q2 test half + Q3 masks: selection split only
    near_rows, area_rows = [], []
    for toy in toys:
        for folder in sorted(split[toy]):
            numbers = split[toy][folder]["selection"]
            vecs, shares = [], []
            for n in numbers:
                im = reader.image(MAD_SIM / toy / "test" / folder / f"{n}.png")
                vecs.append(E.lowres(im))
                shares.append(E.render_stats(np.asarray(im))["object_share"])
                if folder != "good":
                    area, w, h = E.mask_area(reader, MAD_SIM / toy / "ground_truth" / folder / f"{n}_mask.png")
                    area_rows.append({"toy": toy, "defect": folder, "number": n, "width": w, "height": h, "area": area})
            dist, idx = E.nearest(train_vecs[toy], np.stack(vecs))
            for n, d, i, sh in zip(numbers, dist, idx, shares):
                p = pose_of[(toy, train_files[toy][i])]
                near_rows.append({"toy": toy, "folder": folder, "number": n, "nearest_train": train_files[toy][i],
                                  "distance": float(d), "nearest_elevation_deg": p["elevation_deg"],
                                  "nearest_azimuth_deg": p["azimuth_deg"], "object_share": sh})
    write_csv(OUT / "test_nearest_train.csv", near_rows)
    write_csv(OUT / "mask_areas_madsim.csv", area_rows)
    print(f"selection split done {time.time() - t0:.0f}s", flush=True)

    # Q3 for MVTec AD (all masks; MVTec is the public benchmark, not used to choose anything)
    mv_rows = []
    for cls in E.mvtec_classes():
        gt = MVTEC / cls / "ground_truth"
        for kind in sorted(p.name for p in gt.iterdir()):
            for f in E.natural(p.name for p in (gt / kind).iterdir()):
                area, w, h = E.mask_area(reader, gt / kind / f)
                mv_rows.append({"category": cls, "defect": kind, "file": f, "width": w, "height": h, "area": area})
    write_csv(OUT / "mask_areas_mvtec.csv", mv_rows)
    print(f"MVTec masks done {time.time() - t0:.0f}s", flush=True)
    return summarize(split, same_grid, cov, els, azs, radii)


def summarize(split, same_grid, cov, els, azs, radii) -> dict:
    counts = json.loads(Path("results/phase0/counts.json").read_text())
    renders = read_csv(OUT / "renders.csv")
    near = read_csv(OUT / "test_nearest_train.csv")
    loo = read_csv(OUT / "train_nearest_other.csv")
    areas = read_csv(OUT / "mask_areas_madsim.csv")
    mv = read_csv(OUT / "mask_areas_mvtec.csv")
    f = lambda rows, k: np.array([float(r[k]) for r in rows])

    sim = counts["mad_sim"]["classes"]
    test_by_type = {d: sum(s["test"].get(d, 0) for s in sim.values()) for d in (*E.DEFECTS, "good")}
    n_split = {name: {folder: sum(len(split[t][folder][name]) for t in split) for folder in (*E.DEFECTS, "good")}
               for name in ("selection", "calibration", "test")}
    test_d, train_d = f(near, "distance"), f(loo, "distance")
    by_folder = {fo: float(np.median(f([r for r in near if r["folder"] == fo], "distance"))) for fo in (*E.DEFECTS, "good")}
    nearest_el = f(near, "nearest_elevation_deg")

    gaps = [round((azs[(i + 1) % len(azs)] - azs[i]) % 360, 1) for i in range(len(azs))]
    return {
        "poses": {"same_grid_all_toys": same_grid, "views_per_toy": len(els) * len(azs),
                  "elevation_rings_deg": els, "azimuths_per_ring": len(azs),
                  "azimuths_deg": azs, "azimuth_gaps_deg": gaps,
                  "azimuth_gap_regular_deg": float(np.median(gaps)), "azimuth_gap_max_deg": max(gaps),
                  "azimuth_gap_max_between_deg": [azs[gaps.index(max(gaps))], azs[(gaps.index(max(gaps)) + 1) % len(azs)]],
                  "radii": radii, **cov},
        "renders": {"n": len(renders), "sizes": sorted({f"{r['width']}x{r['height']}" for r in renders}),
                    "channels": sorted({int(r["channels"]) for r in renders}),
                    "backgrounds": dict(sorted(__import__("collections").Counter(r["background"] for r in renders).items())),
                    "object_share_median": float(np.median(f(renders, "object_share"))),
                    "object_share_q1": float(np.percentile(f(renders, "object_share"), 25)),
                    "object_share_q3": float(np.percentile(f(renders, "object_share"), 75)),
                    "object_share_by_toy_median": {t: float(np.median(f([r for r in renders if r["toy"] == t], "object_share")))
                                                   for t in E.toys()}},
        "test_vs_train": {"n_test_selection": len(near), "median_test_to_nearest_train": float(np.median(test_d)),
                          "median_train_to_nearest_other_train": float(np.median(train_d)),
                          "ratio_of_medians": float(np.median(test_d) / np.median(train_d)),
                          "share_test_farther_than_train_p95": float((test_d > np.percentile(train_d, 95)).mean()),
                          "train_p95": float(np.percentile(train_d, 95)),
                          "median_by_folder": by_folder,
                          "share_nearest_view_below_equator": float((nearest_el < 0).mean()),
                          "object_share_test_median": float(np.median(f(near, "object_share"))),
                          "object_share_test_good_median": float(np.median(f([r for r in near if r["folder"] == "good"], "object_share"))),
                          "object_share_ratio_test_to_train": float(np.median(f(near, "object_share")) / np.median(f(renders, "object_share")))},
        "defect_area_madsim_selection": {d: E.summarize_areas(f([r for r in areas if r["defect"] == d], "area"))
                                         for d in E.DEFECTS},
        "defect_area_madsim_all_types": E.summarize_areas(f(areas, "area")),
        "defect_area_mvtec": {c: E.summarize_areas(f([r for r in mv if r["category"] == c], "area"))
                              for c in E.mvtec_classes()},
        "defect_area_mvtec_all": E.summarize_areas(f(mv, "area")),
        "balance": {"test_by_type": test_by_type, "test_total": sum(test_by_type.values()),
                    "train_total": sum(s["train"]["good"] for s in sim.values()),
                    "split_sizes": n_split,
                    "calibration_defective": sum(n_split["calibration"][d] for d in E.DEFECTS),
                    "calibration_good": n_split["calibration"]["good"],
                    "calibration_defective_min_per_toy": min(sum(len(split[t][d]["calibration"]) for d in E.DEFECTS) for t in split),
                    "good_test_per_toy": sorted({s["test"]["good"] for s in sim.values()})},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true", help="only redraw the figures from saved results")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    split = load_split()
    reader = GuardedReader("phase1", {"selection"}, split)
    if not args.figures:
        result = measure(reader, split)
        (OUT / "eda.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")
        print(f"Wrote {OUT / 'eda.json'}")
    from scripts import figures_phase1
    figures_phase1.draw(reader, split)
    reader.save_log(LOG, merge=args.figures)
    print(f"Read log: {LOG} ({len(set(reader.log))} files this run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
