"""Phase 4 analysis: tune each candidate inside its grid, define C4, compare with B1 (paired bootstrap + Holm), decide.

Run:  python -m scripts.analyze_phase4 --c4-config   (after C1, C2, C3: choose their settings, write results/phase4/c4_config.json)
      python -m scripts.analyze_phase4               (after C4 and the timing pass: comparison and decision -> results/phase4/selection.json)
Rules: prereg/phase3_criteria.json (phase4) and prereg/phase4_addendum.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vdi import stats as S

OUT = Path("results/phase4")
CRIT = json.loads(Path("prereg/phase3_criteria.json").read_text())["phase4"]
GRIDS = {"C1": ["c1_224", "c1_448"], "C2": ["c2_rot4", "c2_rot8"], "C3": ["c3_k5", "c3_k10", "c3_k20"], "C4": ["c4"]}
TYPES = ("Burrs", "Missing", "Stains")


def toys():
    return sorted(json.loads(Path("prereg/split_madsim.json").read_text())["split"])


def read_scores(setting, toy):
    path = Path("results/phase3") / f"scores_{toy}.csv" if setting == "B1" else OUT / setting / f"scores_{toy}.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key = [(r["folder"], int(r["number"])) for r in rows]
    return key, [int(r["label"]) for r in rows], [float(r["b1_score" if setting == "B1" else "score"]) for r in rows]


def metrics(setting):
    ts = toys()
    if setting == "B1":
        per = json.loads(Path("results/phase3/per_toy.json").read_text())
        return {t: per[t]["B1"] for t in ts}
    return {t: json.loads((OUT / setting / f"metrics_{t}.json").read_text()) for t in ts}


def summary(setting):
    m = metrics(setting)
    keys = ["image_auroc", "pixel_auroc", "pro"] + [f"image_auroc_{d}" for d in TYPES]
    return {k: float(np.mean([m[t][k] for t in m])) for k in keys}


def tuned():
    out = {}
    for cand in ("C1", "C2", "C3"):
        scored = {s: summary(s)["image_auroc"] for s in GRIDS[cand]}
        best = max(GRIDS[cand], key=lambda s: (scored[s], -GRIDS[cand].index(s)))  # tie: earlier (cheaper) setting
        out[cand] = {"grid_primary": scored, "chosen": best}
    return out


def write_c4_config():
    t = tuned()
    c2, c3 = t["C2"]["chosen"], t["C3"]["chosen"]
    p2, p3 = t["C2"]["grid_primary"][c2], t["C3"]["grid_primary"][c3]
    partner = "C2" if p2 > p3 else "C3"  # tie goes to C3 (addendum)
    cfg = {"c1_size": int(t["C1"]["chosen"].split("_")[1]), "partner": partner,
           "c2_setting": c2.split("_")[1], "c3_k": int(c3.split("_k")[1]), "tuning": t}
    (OUT / "c4_config.json").write_text(json.dumps(cfg, indent=2) + "\n", newline="\n")
    print(json.dumps(cfg, indent=1))


def compare():
    t = tuned()
    cfg = json.loads((OUT / "c4_config.json").read_text())
    chosen = {c: t[c]["chosen"] for c in t} | {"C4": "c4"}
    timing = json.loads((OUT / "timing.json").read_text())
    ts = toys()
    boots, pvals = {}, {}
    for cand, setting in chosen.items():
        per_toy = {}
        for toy in ts:
            k_b, lab_b, s_b = read_scores("B1", toy)
            k_c, lab_c, s_c = read_scores(setting, toy)
            assert k_b == k_c and lab_b == lab_c, f"{setting} {toy}: images differ from B1"
            per_toy[toy] = (lab_b, s_b, s_c)
        boots[cand] = S.bootstrap_primary(per_toy, n_boot=5000, seed=0)
        pvals[cand] = boots[cand]["p_one_sided_b_not_better"]
    holm = S.holm(pvals, alpha=0.05)
    limit = CRIT["practicality_limit_seconds_per_image"]
    eligible = {c: holm[c]["reject"] and timing["median_seconds_per_image"][chosen[c]] <= limit for c in chosen}
    winners = [c for c in chosen if eligible[c]]
    winner = max(winners, key=lambda c: boots[c]["diff"]) if winners else "B1"
    out = {"b1": summary("B1"), "tuning": t, "c4_config": cfg, "chosen_settings": chosen,
           "summary": {c: summary(s) for c, s in chosen.items()},
           "all_settings": {s: summary(s) for g in GRIDS.values() for s in g},
           "bootstrap_vs_b1": boots, "holm": holm,
           "timing_median_seconds_per_image": timing["median_seconds_per_image"],
           "eligible": eligible, "winner": winner,
           "winner_setting": chosen.get(winner, "B1"),
           "rule": CRIT["decision_rule"]}
    (OUT / "selection.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps({k: out[k] for k in ("chosen_settings", "eligible", "winner")}, indent=1))
    for c in chosen:
        b = boots[c]
        print(f"{c} ({chosen[c]}): {100 * b['b']:.2f} vs B1 {100 * b['a']:.2f}  diff {100 * b['diff']:+.2f} "
              f"[{100 * b['diff_ci95'][0]:+.2f}, {100 * b['diff_ci95'][1]:+.2f}]  p {b['p_one_sided_b_not_better']:.4f} "
              f"Holm {holm[c]['p_holm']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--c4-config", action="store_true")
    args = ap.parse_args(argv)
    write_c4_config() if args.c4_config else compare()


if __name__ == "__main__":
    main()
