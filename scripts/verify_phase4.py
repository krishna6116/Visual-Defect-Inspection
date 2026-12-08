"""Phase 4 verification (prereg/phase4_addendum.json, verification_plan).

Run:  python -m scripts.verify_phase4            (all checks except the slow C2 rebuild; needs data/)
      python -m scripts.verify_phase4 --full     (also rebuilds one toy's C2 banks from scratch, about an hour)
      python -m scripts.verify_phase4 --no-data  (CI)

Second routes (does not import vdi.stats, vdi.metrics or scripts.analyze_phase4):
* per-toy image AUROC of every setting from its score file, rank formula of verify_phase2
* tuning inside each grid and the C4 recipe redone from those recomputed numbers
* bootstrap as an explicit resampling loop (seed 777, 2,000 resamples) and Holm written out here: same eligible set
  and same winner, intervals within 1.5 points
* timing: the practicality limit re-applied from timing.json; timing-pass scores equal stored scores
* read log: no calibration or test image, no MAD-Real
* git: criteria and addendum committed before the first Phase 4 results
* with data: features re-extracted for a sample (DINOv2 at both sizes, WideResNet for C2 variants) equal the cache
  exactly; one toy per cheap candidate re-scored from scratch gives identical scores
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys

import numpy as np

from scripts import verify_phase1 as V1
from scripts import verify_phase2 as V2

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase4")
CACHE = os.path.join(ROOT, "data", "features", "madsim")
GRIDS = {"C1": ["c1_224", "c1_448"], "C2": ["c2_rot4", "c2_rot8"], "C3": ["c3_k5", "c3_k10", "c3_k20"]}
results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def toys():
    return sorted(json.load(open(V1.SPLIT, encoding="utf-8"))["split"])


def rows(setting, toy):
    path = os.path.join(ROOT, "results", "phase3", f"scores_{toy}.csv") if setting == "B1" else os.path.join(RES, setting, f"scores_{toy}.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(setting):
    return "b1_score" if setting == "B1" else "score"


def per_toy_auroc(setting):
    return {t: 100 * V2.rank_auroc([int(r["label"]) for r in rows(setting, t)], [float(r[col(setting)]) for r in rows(setting, t)])
            for t in toys()}


def first_commit(path):
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], cwd=ROOT, capture_output=True, text=True).stdout.split()
    return out[-1] if out else None


def is_ancestor(a, b):
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0


# ---------- checks without data ----------

def check_order():
    crit, add = first_commit("prereg/phase3_criteria.json"), first_commit("prereg/phase4_addendum.json")
    res = first_commit("results/phase4/selection.json")
    ok = bool(crit and add) and is_ancestor(crit, add)
    detail = f"criteria {crit[:7] if crit else '-'} -> addendum {add[:7] if add else '-'}"
    if res:
        ok = ok and add != res and is_ancestor(add, res)
        detail += f" -> results {res[:7]}"
    else:
        detail += "; results not committed yet"
    check("V1 criteria and addendum committed before the first Phase 4 results", ok, detail)


def check_logs(split):
    bad, n = [], 0
    logdir = os.path.join(RES, "logs")
    for name in sorted(os.listdir(logdir)):
        with gzip.open(os.path.join(logdir, name), "rt", encoding="utf-8") as f:
            for line in list(f)[1:]:
                n += 1
                ds, path = line.rstrip("\n").split(",", 1)
                parts = path.split("/")
                if ds != "mad_sim" or "real" in path.lower():
                    bad.append(path)
                elif len(parts) == 4 and parts[1] in ("test", "ground_truth"):
                    if int(parts[3].split(".")[0].replace("_mask", "")) not in split[parts[0]][parts[2]]["selection"]:
                        bad.append(path)
                elif parts[1] != "train":
                    bad.append(path)
    check("V2 read logs: only training views and selection images", not bad, f"{n:,} reads in {len(os.listdir(logdir))} logs"
          + (f"; forbidden {bad[:3]}" if bad else ""))


def check_aurocs_and_tuning(sel, cfg):
    worst, recomputed = 0.0, {}
    for s in [x for g in GRIDS.values() for x in g] + ["c4"]:
        a = per_toy_auroc(s)
        stored = {t: json.load(open(os.path.join(RES, s, f"metrics_{t}.json"), encoding="utf-8"))["image_auroc"] for t in toys()}
        worst = max(worst, max(abs(a[t] - stored[t]) for t in a))
        recomputed[s] = float(np.mean(list(a.values())))
    check("V3 per-toy image AUROC of every setting recomputed with the rank formula", worst < 1e-9,
          f"{len(recomputed)} settings x 20 toys, worst diff {worst:.1e}")
    chosen = {c: max(g, key=lambda s: (recomputed[s], -g.index(s))) for c, g in GRIDS.items()}
    p2, p3 = recomputed[chosen["C2"]], recomputed[chosen["C3"]]
    partner = "C2" if p2 > p3 else "C3"
    ok = (chosen == {c: sel["chosen_settings"][c] for c in GRIDS} and cfg["c1_size"] == int(chosen["C1"].split("_")[1])
          and cfg["partner"] == partner)
    check("V4 tuning inside each grid and the C4 recipe redone independently", ok,
          f"chosen {chosen}, C4 = C1 {cfg['c1_size']} + {partner}")
    return chosen, recomputed


def holm(p: dict, alpha=0.05):
    order = sorted(p, key=p.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[k]))
        adj[k] = run
    return {k: adj[k] < alpha for k in p}, adj


def check_decision(sel, chosen):
    chosen = dict(chosen, C4="c4")
    rng = np.random.default_rng(777)
    ts = toys()
    data = {}
    for t in ts:
        rb = rows("B1", t)
        lab = np.array([int(r["label"]) for r in rb], bool)
        data[t] = (lab, np.array([float(r["b1_score"]) for r in rb]),
                   {c: np.array([float(r["score"]) for r in rows(s, t)]) for c, s in chosen.items()})
    diffs = {c: [] for c in chosen}
    for _ in range(2000):
        acc = {c: [] for c in chosen}
        accb = []
        for t in ts:
            lab, b1, cand = data[t]
            gi, di = np.nonzero(~lab)[0], np.nonzero(lab)[0]
            idx = np.r_[rng.choice(gi, len(gi)), rng.choice(di, len(di))]
            accb.append(V2.rank_auroc(lab[idx], b1[idx]))
            for c in chosen:
                acc[c].append(V2.rank_auroc(lab[idx], cand[c][idx]))
        for c in chosen:
            diffs[c].append(np.mean(acc[c]) - np.mean(accb))
    p = {c: float(np.mean(np.array(diffs[c]) <= 0)) for c in chosen}
    rej, adj = holm(p)
    timing = json.load(open(os.path.join(RES, "timing.json"), encoding="utf-8"))
    limit = json.load(open(os.path.join(ROOT, "prereg", "phase3_criteria.json"), encoding="utf-8"))["phase4"]["practicality_limit_seconds_per_image"]
    eligible = {c: rej[c] and timing["median_seconds_per_image"][chosen[c]] <= limit for c in chosen}
    est = {c: sel["bootstrap_vs_b1"][c]["diff"] for c in chosen}
    winner = max([c for c in chosen if eligible[c]], key=lambda c: est[c]) if any(eligible.values()) else "B1"
    ci_gap = max(abs(np.percentile(diffs[c], q) - sel["bootstrap_vs_b1"][c]["diff_ci95"][i]) * 100
                 for c in chosen for i, q in ((0, 2.5), (1, 97.5)))
    check("V5 decision redone with an explicit bootstrap loop and Holm written out: same eligible set and winner",
          eligible == sel["eligible"] and winner == sel["winner"] and ci_gap < 1.5,
          f"winner {winner}; eligible {[c for c in eligible if eligible[c]]}; Holm-adjusted p {dict((c, round(adj[c], 4)) for c in adj)}; "
          f"interval gap {ci_gap:.2f} points")
    check("V6 timing pass: scores equal the stored ones (max abs diff <= 1e-5)",
          max(timing["max_abs_score_difference"].values()) <= 1e-5,
          f"max {max(timing['max_abs_score_difference'].values()):.1e}")


def check_angle_coverage():
    """Recompute the angle-coverage cut points (sorted-list quantile) and every cell's mean AUROC (rank formula)."""
    path = os.path.join(RES, "angle_coverage.json")
    if not os.path.exists(path):
        return
    ac = json.load(open(path, encoding="utf-8"))
    with open(os.path.join(ROOT, "results", "phase1", "test_nearest_train.csv"), encoding="utf-8") as f:
        dist = {(r["toy"], r["folder"], int(r["number"])): float(r["distance"]) for r in csv.DictReader(f)}
    v = sorted(dist.values())

    def q(p):  # linear interpolation, as numpy's default
        pos = (len(v) - 1) * p
        lo = int(pos)
        return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (pos - lo)

    cuts = [q(1 / 3), q(2 / 3)]
    ok = all(abs(a - b) < 1e-12 for a, b in zip(cuts, ac["cut_points_distance"]))
    names = ("near", "middle", "far")
    worst, n = 0.0, 0
    for kind in ("detection", "false_alarms"):
        for g in names:
            vals = {m: [] for m in ac["methods"]}
            for t in toys():
                rb = rows("B1", t)
                grp = [names[(dist[(t, r["folder"], int(r["number"]))] > cuts[0]) + (dist[(t, r["folder"], int(r["number"]))] > cuts[1])]
                       for r in rb]
                lab = [int(r["label"]) for r in rb]
                keep = [(l == 0 or gg == g) if kind == "detection" else (l == 1 or gg == g) for l, gg in zip(lab, grp)]
                kl = [l for l, k in zip(lab, keep) if k]
                if not (0 < sum(kl) < len(kl)):
                    continue
                for m, s in ac["methods"].items():
                    sc = [float(r[col(s)]) for r in rows(s, t)]
                    vals[m].append(V2.rank_auroc(kl, [x for x, k in zip(sc, keep) if k]))
            cell = ac[kind][g]
            ok &= cell["toys"] == len(vals["B1"])
            for m in ac["methods"]:
                mine = float(np.mean(vals[m]))
                stored = cell["B1"] if m == "B1" else cell[m]["auroc"]
                worst = max(worst, abs(mine - stored))
                n += 1
    check("V11 angle-coverage breakdown: cut points and every cell's AUROC recomputed (sorted quantile, rank formula)",
          ok and worst < 1e-12, f"{n} cell values, worst diff {worst:.1e}")


def check_doc():
    r = subprocess.run([sys.executable, "-m", "scripts.report_phase4", "--check"], cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    check("V7 docs/MODEL_SELECTION.md regenerates identically", r.returncode == 0, out[-1] if out else "")


# ---------- checks with data ----------

def check_features(split):
    import torch
    from PIL import Image
    from scripts.run_phase3 import selection_items
    from vdi import features as Fe
    from vdi import pose as Q
    torch.set_num_threads(1)
    dino, wrn = Q.Dino(), Fe.Backbone()
    worst = 0.0
    for toy in ("03Mallard", "16Cat"):
        sel = selection_items(split, toy)
        files = sorted(os.listdir(os.path.join(V1.SIM, toy, "train", "good")), key=lambda s: int(s.split(".")[0]))
        for size in (224, 448):
            tr = np.load(os.path.join(CACHE, toy, f"c1_{size}_train.npy"), mmap_mode="r")
            te = np.load(os.path.join(CACHE, toy, f"c1_{size}_selection.npy"), mmap_mode="r")
            tf = Q.dino_transform(size)
            for i in (0, 105):
                f = dino(tf(Image.open(os.path.join(V1.SIM, toy, "train", "good", files[i])).convert("RGB"))[None]).numpy()[0]
                worst = max(worst, float(np.abs(f - tr[i]).max()))
            f = dino(tf(Image.open(sel[0]["path"]).convert("RGB"))[None]).numpy()[0]
            worst = max(worst, float(np.abs(f - te[0]).max()))
    check("V8 DINOv2 features re-extracted for a sample equal the cache", worst < 1e-5, f"max abs diff {worst:.1e}")

    worst, toy = 0.0, "01Gorilla"
    files = sorted(os.listdir(os.path.join(V1.SIM, toy, "train", "good")), key=lambda s: int(s.split(".")[0]))
    idx = np.load(os.path.join(CACHE, toy, "coreset_c2_rot8.npy"))
    bank = np.load(os.path.join(CACHE, toy, "bank_c2_rot8.npy"))
    order = np.sort(idx)
    for j in order[::4000][:4]:
        v, rem = divmod(int(j), 210 * 784)
        view, patch = divmod(rem, 784)
        im = Q.dihedral_variant(Image.open(os.path.join(V1.SIM, toy, "train", "good", files[view])), v)
        f = Fe.embed(wrn, Fe.to_input(im)[None]).numpy()[0, patch]
        worst = max(worst, float(np.abs(f - bank[np.searchsorted(order, j)]).max()))
    check("V9 C2 bank vectors re-derived from rotated or mirrored views equal the stored bank (sample)", worst < 1e-5,
          f"4 vectors of {toy}, max abs diff {worst:.1e}")


def check_rerun(full):
    """Re-score one toy per candidate in this process and compare with the stored score files exactly."""
    import shutil
    import tempfile
    from scripts import run_phase4 as R4
    tmp = tempfile.mkdtemp()
    saved_out, saved_save = R4.OUT, np.save
    R4.OUT = __import__("pathlib").Path(tmp)
    cache_abs = os.path.abspath(CACHE)

    def save_outside_cache(path, arr, *a, **k):  # never overwrite stored maps, banks or caches while re-scoring
        if not os.path.abspath(str(path)).startswith(cache_abs):
            saved_save(path, arr, *a, **k)

    np.save = save_outside_cache
    try:
        if os.path.exists(os.path.join(RES, "c4_config.json")):
            shutil.copy(os.path.join(RES, "c4_config.json"), os.path.join(tmp, "c4_config.json"))
        settings = ["c3"] + (["c2"] if full else []) + ["c4"]
        toy = "05Whale"
        for s in settings:
            R4.main(["--setting", s, "--toys", toy, "--worker", "verify"])
        same = True
        for name in os.listdir(tmp):
            d = os.path.join(tmp, name)
            if os.path.isdir(d) and name != "logs":
                a = open(os.path.join(d, f"scores_{toy}.csv"), encoding="utf-8").read()
                b = open(os.path.join(RES, name, f"scores_{toy}.csv"), encoding="utf-8").read().replace("\r\n", "\n")
                same &= a == b
        check("V10 re-scoring one toy from scratch in a single process gives identical score files",
              same, f"{toy}: {', '.join(settings)}")
    finally:
        R4.OUT, np.save = saved_out, saved_save
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    split = json.load(open(V1.SPLIT, encoding="utf-8"))["split"]
    sel = json.load(open(os.path.join(RES, "selection.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(RES, "c4_config.json"), encoding="utf-8"))
    check_order()
    check_logs(split)
    chosen, _ = check_aurocs_and_tuning(sel, cfg)
    check_decision(sel, chosen)
    check_angle_coverage()
    check_doc()
    if not args.no_data:
        check_features(split)
        check_rerun(args.full)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
