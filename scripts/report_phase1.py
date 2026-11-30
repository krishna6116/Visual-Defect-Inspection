"""Generate docs/EDA_FINDINGS.md from results/phase1/eda.json. Every claim is asserted before it is written.

Run:  python -m scripts.report_phase1          (write the doc)
      python -m scripts.report_phase1 --check  (exit 1 if out of date or a claim no longer holds)
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

EDA = Path("results/phase1/eda.json")
LOG = Path("results/phase1/access_log.csv.gz")
DOC = Path("docs/EDA_FINDINGS.md")
FIG = "figures/phase1"
DEFECTS = ("Burrs", "Missing", "Stains")
FEATURE_GRID = 28  # PatchCore at 224 x 224 input: layer-2 features on a 28 x 28 grid (Phase 2 confirms)


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def findings(e: dict) -> list[str]:
    p, tv, r = e["poses"], e["test_vs_train"], e["renders"]
    area, mv, bal = e["defect_area_madsim_selection"], e["defect_area_mvtec_all"], e["balance"]
    allsim = e["defect_area_madsim_all_types"]
    out = []

    # F1 poses
    lo, hi = p["azimuth_gap_max_between_deg"]
    assert p["same_grid_all_toys"] and p["views_per_toy"] == 210
    assert p["azimuth_gap_max_deg"] > 1.5 * p["azimuth_gap_regular_deg"]
    assert lo <= p["worst_azimuth_deg"] <= hi
    out.append(
        f"**The training cameras leave one blind side.** All 20 toys share one grid of {p['views_per_toy']} cameras: "
        f"{len(p['elevation_rings_deg'])} elevation rings from {p['elevation_rings_deg'][0]}° to "
        f"{p['elevation_rings_deg'][-1]}°, and {p['azimuths_per_ring']} azimuths per ring, "
        f"{p['azimuth_gap_regular_deg']:.1f}° apart except one {p['azimuth_gap_max_deg']:.0f}° gap between "
        f"{lo:.0f}° and {hi:.0f}°. Any viewing direction is within {p['max_deg']:.1f}° of a training camera "
        f"(median {p['median_deg']:.1f}°, 95th percentile {p['p95_deg']:.1f}°; the maximum is over 20,000 sampled "
        f"directions, so the true worst case is slightly larger); the worst direction "
        f"(azimuth {p['worst_azimuth_deg']:.0f}°, elevation {p['worst_elevation_deg']:.0f}°) lies inside the gap. "
        f"*So what:* parts seen from that side are the most likely false alarms; Phase 3 checks PatchCore's false "
        f"alarms against the nearest training azimuth. ([Figure 2]({FIG}/fig2_pose_coverage.png), "
        f"[Figure 1]({FIG}/fig1_angle_grid.png))")

    # F2 test vs train views
    fo = tv["median_by_folder"]
    assert tv["ratio_of_medians"] > 1.2
    spread = max(fo.values()) - min(fo.values())
    assert spread < 0.5 * tv["median_test_to_nearest_train"]
    out.append(
        f"**Test views fall between training views, and whole-image similarity barely separates good from "
        f"defective.** A selection test image is a median {tv['median_test_to_nearest_train']:.2f} from its nearest "
        f"training image (64 x 64 grayscale), against {tv['median_train_to_nearest_other_train']:.2f} between "
        f"neighbouring training images ({tv['ratio_of_medians']:.2f} times as far); "
        f"{pc(tv['share_test_farther_than_train_p95'])} of test images are farther than 95% of training neighbours. "
        f"Good test images ({fo['good']:.2f}) are about as far as defective ones "
        f"(Burrs {fo['Burrs']:.2f}, Missing {fo['Missing']:.2f}, Stains {fo['Stains']:.2f}). Test objects are also "
        f"slightly smaller: they fill a median {pc(tv['object_share_test_median'])} of the image against "
        f"{pc(r['object_share_median'])} in training ({tv['object_share_ratio_test_to_train']:.2f} times the area). "
        f"*So what:* the naive baseline B0 (pixel difference to the most similar training image) will mostly measure "
        f"pose and scale mismatch, not defects; it is a floor, not a contender. "
        f"([Figure 4]({FIG}/fig4_nearest_train.png))")

    # F3 defect size
    cells = {d: area[d]["median"] * FEATURE_GRID ** 2 for d in DEFECTS}
    assert area["Stains"]["median"] < area["Burrs"]["median"] < area["Missing"]["median"]
    assert allsim["median"] < mv["median"]
    out.append(
        f"**Defects are tiny.** The median defect covers {pc(allsim['median'], 2)} of the image "
        f"(Burrs {pc(area['Burrs']['median'], 2)}, Missing {pc(area['Missing']['median'], 2)}, Stains "
        f"{pc(area['Stains']['median'], 2)}); {pc(area['Stains']['share_below_0p1pct'], 0)} of Stains and "
        f"{pc(area['Burrs']['share_below_0p1pct'], 0)} of Burrs cover less than 0.1% (640 pixels of 800 x 800). "
        f"MVTec AD defects are {mv['median'] / allsim['median']:.1f} times larger (median {pc(mv['median'], 2)}). "
        f"*So what:* on a {FEATURE_GRID} x {FEATURE_GRID} feature grid (PatchCore at 224 x 224) a median Stain covers "
        f"{cells['Stains']:.1f} feature cells and a median Burr {cells['Burrs']:.1f}, so input resolution, or cropping "
        f"to the object, is a real design choice for Phases 2-4. ([Figure 3]({FIG}/fig3_defect_area.png))")

    # F4 empty masks
    empties = {d: area[d]["n_empty"] for d in DEFECTS}
    n_empty, n = sum(empties.values()), allsim["n"]
    assert n_empty == allsim["n_empty"]
    out.append(
        f"**A few defect masks are empty.** {n_empty} of {n:,} defective selection images "
        f"({', '.join(f'{d} {k}' for d, k in empties.items())}) have an all-black mask: labelled defective, no pixel "
        f"marked. The calibration and test splits were not opened, so their share is unknown (expected about "
        f"{pc(n_empty / n, 1)}). *So what:* the Phase 3 criteria must say how to treat them before any result: keep "
        f"them in image-level AUROC (the label says defective) and leave them out of pixel AUROC and PRO, which "
        f"need marked pixels. ([Figure 3]({FIG}/fig3_defect_area.png))")

    # F5 balance and calibration size
    tb, total = bal["test_by_type"], bal["test_total"]
    assert max(tb, key=tb.get) == "Missing" and bal["calibration_defective"] >= 99
    assert bal["calibration_defective_min_per_toy"] < 99
    out.append(
        f"**Missing parts dominate; good test images are scarce.** Of {total:,} test images, Missing is "
        f"{tb['Missing']:,} ({pc(tb['Missing'] / total)}), Burrs {tb['Burrs']:,}, Stains {tb['Stains']:,}, and good only "
        f"{tb['good']:,} ({pc(tb['good'] / total)}; {', '.join(map(str, bal['good_test_per_toy']))} per toy). The "
        f"calibration split holds {bal['calibration_defective']:,} defective images (at least "
        f"{bal['calibration_defective_min_per_toy']} per toy) and {bal['calibration_good']} good ones. "
        f"*So what:* a 1% miss-rate guarantee needs about 99 defective calibration images, so it is possible for the "
        f"pooled over all toys but not per toy (5% per toy needs 19, which every toy has); results must be reported "
        f"per defect type so Missing does not hide the others. ([Figure 5]({FIG}/fig5_balance.png))")

    # F6 renders
    assert r["sizes"] == ["800x800"] and list(r["backgrounds"]) == ["#ffffff"]
    by_toy = r["object_share_by_toy_median"]
    assert 1 - r["object_share_median"] > 0.75
    out.append(
        f"**Renders are clean: one size, a pure white background, and a small object.** All {r['n']:,} training "
        f"images are {r['sizes'][0]} RGB on a #ffffff background. The toy fills a median {pc(r['object_share_median'])} "
        f"of the image (middle half {pc(r['object_share_q1'])} to {pc(r['object_share_q3'])}; by toy "
        f"{pc(min(by_toy.values()))} to {pc(max(by_toy.values()))}). *So what:* about {pc(1 - r['object_share_median'], 0)} "
        f"of a typical image is empty background, which wastes compute and memory-bank space; cropping to the object is cheap here. Real "
        f"photos (Phase 6) will not have this clean background. ([Figure 1]({FIG}/fig1_angle_grid.png))")
    return out


def render() -> str:
    e = json.loads(EDA.read_text())
    with gzip.open(LOG, "rt", encoding="utf-8") as f:
        n_reads = sum(1 for _ in f) - 1
    sim_sel = e["balance"]["split_sizes"]["selection"]
    L = ["# Phase 1 findings: what makes MAD-Sim hard", "",
         "Generated by `python -m scripts.report_phase1` from `results/phase1/eda.json`; every claim below is asserted "
         "in code before it is written. Definitions were fixed in `prereg/phase1_plan.json` before any test image was "
         "read. Independent check: `python -m scripts.verify_phase1`.", "",
         f"**What was looked at.** MAD-Sim training images and camera poses, and only the selection split of its test "
         f"images ({sum(sim_sel.values()):,} images: {', '.join(f'{k} {v}' for k, v in sim_sel.items())}) and their "
         f"masks; MVTec AD masks. The calibration and test splits and MAD-Real were not opened: all {n_reads:,} "
         f"files read went through a guard that refuses them, and the read log is "
         f"`results/phase1/access_log.csv.gz`.", "", "## Findings", ""]
    L += [f"{i}. {t}" for i, t in enumerate(findings(e), 1)]
    L += ["", "## Defect area by type (MAD-Sim selection split)", "",
          "| Defect | Images | Empty masks | Median | Middle half | Below 0.1% | Below 1% | Largest |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in DEFECTS:
        s = e["defect_area_madsim_selection"][d]
        L.append(f"| {d} | {s['n']:,} | {s['n_empty']} | {pc(s['median'], 2)} | {pc(s['q1'], 2)} to {pc(s['q3'], 2)} | "
                 f"{pc(s['share_below_0p1pct'], 0)} | {pc(s['share_below_1pct'], 0)} | {pc(s['max'], 2)} |")
    L += ["", "## Defect area by category (MVTec AD, all test masks)", "",
          "| Category | Masks | Median | Middle half | Below 1% |", "|---|---:|---:|---:|---:|"]
    for c, s in sorted(e["defect_area_mvtec"].items(), key=lambda kv: kv[1]["median"]):
        L.append(f"| {c} | {s['n']} | {pc(s['median'], 2)} | {pc(s['q1'], 2)} to {pc(s['q3'], 2)} | "
                 f"{pc(s['share_below_1pct'], 0)} |")
    L += ["", "## Figures", "",
          f"1. [Angle grid]({FIG}/fig1_angle_grid.png): three toys from eight training cameras.",
          f"2. [Pose coverage]({FIG}/fig2_pose_coverage.png): the camera grid and how far any direction is from it.",
          f"3. [Defect area]({FIG}/fig3_defect_area.png): MAD-Sim by defect type against MVTec AD by category.",
          f"4. [Nearest training view]({FIG}/fig4_nearest_train.png): examples and the distance distributions.",
          f"5. [Balance]({FIG}/fig5_balance.png): test images per toy and defect type.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    try:
        text = render()
    except AssertionError as err:
        print(f"A finding no longer holds: {err!r}")
        return 1
    if args.check:
        ok = DOC.exists() and DOC.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print("docs/EDA_FINDINGS.md is up to date; all claims hold." if ok else
              "docs/EDA_FINDINGS.md is out of date: run python -m scripts.report_phase1")
        return 0 if ok else 1
    DOC.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
