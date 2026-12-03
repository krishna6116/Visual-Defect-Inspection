"""Phase 3 analysis: primary metric with bootstrap intervals, B1 vs B0, per defect type, sanity check against the
MAD authors, and the pre-registered false-alarm analysis. Reads results/phase3/ and results/phase1/ only.

Run:  python -m scripts.analyze_phase3   -> results/phase3/baselines.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

from vdi import stats as S

OUT = Path("results/phase3")
CRIT = json.loads(Path("prereg/phase3_criteria.json").read_text())
GAP = (80.0, 120.0)


def load_rows(toy):
    with open(OUT / f"scores_{toy}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    per = json.loads((OUT / "per_toy.json").read_text())
    toys = sorted(per)
    authors = json.loads((OUT / "mad_authors_patchcore.json").read_text())
    rows = {t: load_rows(t) for t in toys}

    data = {t: ([int(r["label"]) for r in rows[t]], [float(r["b0_score"]) for r in rows[t]],
                [float(r["b1_score"]) for r in rows[t]]) for t in toys}
    boot = S.bootstrap_primary(data, n_boot=5000, seed=0)

    mean = lambda m, k: float(np.mean([per[t][m][k] for t in toys]))  # noqa: E731
    summary = {m: {k: mean(m, k) for k in ("image_auroc", "pixel_auroc", "pro", "image_auroc_Burrs",
                                            "image_auroc_Missing", "image_auroc_Stains")} for m in ("B0", "B1")}

    # sanity check against the MAD authors (their split and settings differ)
    gap = summary["B1"]["image_auroc"] - authors["image_auroc"]["mean"]
    per_toy_gap = {t: per[t]["B1"]["image_auroc"] - authors["image_auroc"][t] for t in toys}
    rho_toys = sps.spearmanr([per[t]["B1"]["image_auroc"] for t in toys], [authors["image_auroc"][t] for t in toys])

    # false-alarm analysis on good selection images (pre-registered, descriptive)
    with open("results/phase1/test_nearest_train.csv", encoding="utf-8") as f:
        near = {(r["toy"], r["folder"], int(r["number"])): r for r in csv.DictReader(f)}
    ranks, dists, in_gap = [], [], []
    for t in toys:
        good = [r for r in rows[t] if r["label"] == "0"]
        sc = np.array([float(r["b1_score"]) for r in good])
        rk = sps.rankdata(sc) / len(sc)  # within-toy rank, 0..1
        for r, q in zip(good, rk):
            n = near[(t, "good", int(r["number"]))]
            ranks.append(q)
            dists.append(float(n["distance"]))
            az = float(n["nearest_azimuth_deg"])
            in_gap.append(GAP[0] - 1e-9 <= az <= GAP[1] + 1e-9)
    ranks, dists, in_gap = np.array(ranks), np.array(dists), np.array(in_gap)
    top = ranks >= np.quantile(ranks, 0.8)
    rho = sps.spearmanr(ranks, dists)
    fa = {"n_good": int(len(ranks)), "spearman_rank_vs_distance": float(rho.statistic), "spearman_p": float(rho.pvalue),
          "share_in_gap_top20": float(in_gap[top].mean()), "share_in_gap_all": float(in_gap.mean()),
          "n_top20": int(top.sum()), "n_in_gap_all": int(in_gap.sum())}

    out = {"toys": len(toys), "n_selection_images": sum(per[t]["n_selection"] for t in toys),
           "n_defective_without_pixels": sum(per[t]["n_defective_without_pixels"] for t in toys),
           "summary": summary, "primary_bootstrap_B0_vs_B1": boot,
           "sanity_vs_authors": {"authors_mean_image_auroc": authors["image_auroc"]["mean"], "gap": gap,
                                 "investigate_if_gap_over": 10.0, "within_limit": abs(gap) <= 10.0,
                                 "per_toy_gap": per_toy_gap, "spearman_per_toy": float(rho_toys.statistic)},
           "false_alarms": fa,
           "cpu_seconds_total": float(sum(per[t]["cpu_seconds"]["toy_total"] for t in toys)),
           "b1_scoring_seconds_per_image_median": float(np.median([per[t]["cpu_seconds"]["b1_scoring_per_image"] for t in toys]))}
    (OUT / "baselines.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps({k: out[k] for k in ("summary", "sanity_vs_authors", "false_alarms")}, indent=1)[:2500])


if __name__ == "__main__":
    main()
