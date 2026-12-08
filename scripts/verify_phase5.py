"""Phase 5 verification (prereg/phase5_addendum.json verification_plan).

Run:  python -m scripts.verify_phase5            (all checks; needs data/ for the checksum and normalisation rerun)
      python -m scripts.verify_phase5 --no-data  (CI)

Second routes (does not import vdi.decide or vdi.stats):
* z-scores recomputed from raw scores and the stored held-out statistics (mean, sample sd from the 210 scores)
* low threshold by sorting and counting: k_max = floor(alpha * (n + 1) - 1), t = k_max-th smallest defect score
* high threshold by scanning candidates with bisect-based counting
* cost table by hand-written arithmetic; coverage simulation rerun with seed 123
* test miss rate, Clopper-Pearson interval from beta quantiles, review share, test AUROC with the rank formula
* git: criteria -> addendum -> erratum -> thresholds -> test results; thresholds unchanged since committed;
  read logs: no test image in any log written before the thresholds commit
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import os
import subprocess
import sys

import numpy as np

from scripts import verify_phase1 as V1
from scripts import verify_phase2 as V2

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase5")
results: list[tuple[str, bool, str]] = []
MIX, CAP = 0.05, 0.10


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def toys():
    return sorted(json.load(open(V1.SPLIT, encoding="utf-8"))["split"])


def first_commit(path):
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], cwd=ROOT, capture_output=True, text=True).stdout.split()
    return out[-1] if out else None


def is_anc(a, b):
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0


def norm_stats():
    out = {}
    for t in toys():
        v = json.load(open(os.path.join(RES, "norm", f"{t}.json"), encoding="utf-8"))["held_out_scores"]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        out[t] = (m, sd, len(v))
    return out


def split_rows(folder, ns):
    rows = []
    for t in toys():
        with open(os.path.join(RES, folder, f"scores_{t}.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["toy"] = t
                rows.append(r)
    # scores are float32; NumPy 2 keeps float32 when a Python float is subtracted, so z is computed the same way here
    worst = max(abs(float((np.float32(r["score"]) - ns[r["toy"]][0]) / ns[r["toy"]][1]) - float(r["z"])) for r in rows)
    return rows, worst


def low_threshold(defect, alpha):
    d = sorted(defect)
    k_max = math.floor(alpha * (len(d) + 1) - 1 + 1e-12)
    return d[0] if k_max < 0 else d[k_max]


def counts(sorted_vals, lo, hi):  # how many in [lo, hi)
    return bisect.bisect_left(sorted_vals, hi) - bisect.bisect_left(sorted_vals, lo)


def high_threshold(good, defect, t):
    g, d = sorted(good), sorted(defect)
    cands = sorted({t, *[x for x in g + d if x > t]}) + [float("inf")]
    best = t
    for h in cands:
        share = (1 - MIX) * counts(g, t, h) / len(g) + MIX * counts(d, t, h) / len(d)
        if share <= CAP + 1e-15:
            best = h
        else:
            break
    return best


def shares(good, defect, t, h):
    g, d = sorted(good), sorted(defect)
    return {"good_accept": bisect.bisect_left(g, t) / len(g), "good_review": counts(g, t, h) / len(g),
            "good_reject": (len(g) - bisect.bisect_left(g, h)) / len(g),
            "defect_accept": bisect.bisect_left(d, t) / len(d), "defect_review": counts(d, t, h) / len(d),
            "defect_reject": (len(d) - bisect.bisect_left(d, h)) / len(d)}


def costs(sh, miss):
    three = 1000 * (0.95 * (sh["good_review"] * 1 + sh["good_reject"] * 10) + 0.05 * (sh["defect_accept"] * miss + sh["defect_review"] * 1))
    single = 1000 * (0.95 * (sh["good_review"] + sh["good_reject"]) * 10 + 0.05 * sh["defect_accept"] * miss)
    return {"three_way": three, "single_threshold": single, "human_all": 1000.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    th = json.load(open(os.path.join(RES, "thresholds.json"), encoding="utf-8"))
    te_path = os.path.join(RES, "test_results.json")
    te = json.load(open(te_path, encoding="utf-8")) if os.path.exists(te_path) else None
    alpha = th["alpha"]

    # order and integrity
    c, a, e = (first_commit(f"prereg/{x}") for x in ("phase3_criteria.json", "phase5_addendum.json", "phase5_erratum.json"))
    t_c, r_c = first_commit("results/phase5/thresholds.json"), first_commit("results/phase5/test_results.json")
    ok = bool(c and a and e and t_c) and is_anc(c, a) and is_anc(a, e) and is_anc(e, t_c) and e != t_c
    if r_c:
        ok = ok and is_anc(t_c, r_c) and t_c != r_c
    unchanged = subprocess.run(["git", "diff", "--quiet", t_c or "HEAD", "HEAD", "--", "results/phase5/thresholds.json"], cwd=ROOT).returncode == 0
    check("P1 criteria -> addendum -> erratum -> thresholds -> test results; thresholds unchanged since committed", ok and unchanged,
          f"{(c or '-')[:7]} -> {(a or '-')[:7]} -> {(e or '-')[:7]} -> {(t_c or '-')[:7]} -> {(r_c or 'not yet')[:7]}")

    split = json.load(open(V1.SPLIT, encoding="utf-8"))["split"]
    bad = []
    for name in sorted(os.listdir(os.path.join(RES, "logs"))):
        with gzip.open(os.path.join(RES, "logs", name), "rt", encoding="utf-8") as f:
            for line in list(f)[1:]:
                ds, path = line.rstrip("\n").split(",", 1)
                parts = path.split("/")
                if "real" in path.lower():
                    bad.append(path)
                if ds == "mad_sim" and len(parts) == 4 and parts[1] in ("test", "ground_truth"):
                    n = int(parts[3].split(".")[0].replace("_mask", ""))
                    if n in split[parts[0]][parts[2]]["test"] and name != "access_test.csv.gz":
                        bad.append(f"{name}:{path}")
    check("P2 read logs: test images only in the one-time test log; no MAD-Real", not bad, f"{len(bad)} violations" + (f": {bad[:3]}" if bad else ""))

    ns = norm_stats()
    cal, worst_c = split_rows("calibration", ns)
    stored_ok = all(abs(json.load(open(os.path.join(RES, "norm", f"{t}.json")))["mean"] - ns[t][0]) < 1e-12 and
                    abs(json.load(open(os.path.join(RES, "norm", f"{t}.json")))["sd"] - ns[t][1]) < 1e-12 for t in toys())
    check("P3 normalisation statistics and calibration z-scores recomputed", stored_ok and worst_c < 1e-9 and all(v[2] == 210 for v in ns.values()),
          f"{len(cal)} calibration images, worst z diff {worst_c:.1e}")

    good = [float(r["z"]) for r in cal if r["label"] == "0"]
    defect = [float(r["z"]) for r in cal if r["label"] == "1"]
    t = low_threshold(defect, alpha)
    h = high_threshold(good, defect, t)
    check("P4 thresholds recomputed by sorting and counting", t == th["t_low"] and h == th["t_high"],
          f"t_low {t:.4f} vs {th['t_low']:.4f}, t_high {h:.4f} vs {th['t_high']:.4f}")
    sh = shares(good, defect, t, h)
    worst = max(abs(sh[k] - th["calibration_shares"][k]) for k in sh)
    cost_ok = all(abs(costs(sh, mc)[p] - th["calibration_cost_per_1000"][f"miss_cost_{mc}"][p]) < 1e-9
                  for mc in (20, 100, 500) for p in ("three_way", "single_threshold", "human_all"))
    check("P5 calibration shares and the cost table recomputed by hand arithmetic", worst < 1e-12 and cost_ok,
          f"review share at mix {(1 - MIX) * sh['good_review'] + MIX * sh['defect_review']:.4f}")

    sel = []
    for tt in toys():
        with open(os.path.join(ROOT, "results", "phase3", f"scores_{tt}.csv"), encoding="utf-8") as f:
            sel += [(float(r["b1_score"]) - ns[tt][0]) / ns[tt][1] for r in csv.DictReader(f) if r["label"] == "1"]
    pool = np.array(defect + sel)
    rng = np.random.default_rng(123)
    miss = []
    for _ in range(1000):
        p = rng.permutation(len(pool))
        tt = low_threshold(list(pool[p[:len(defect)]]), alpha)
        miss.append(float((pool[p[len(defect):]] < tt).mean()))
    sim = th["coverage_simulation"]
    check("P6 coverage simulation rerun with another seed: mean miss rate at most alpha and close to the stored one",
          np.mean(miss) <= alpha + 0.002 and abs(np.mean(miss) - sim["mean_miss_rate"]) < 0.002,
          f"mean {100 * np.mean(miss):.3f}% (stored {100 * sim['mean_miss_rate']:.3f}%)")

    if te is not None:
        from scipy import stats as sps
        test, worst_t = split_rows("test", ns)
        tg = [float(r["z"]) for r in test if r["label"] == "0"]
        td = [float(r["z"]) for r in test if r["label"] == "1"]
        k, n = sum(z < th["t_low"] for z in td), len(td)
        lo = 0.0 if k == 0 else float(sps.beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(sps.beta.ppf(0.975, k + 1, n - k))
        b = te["b_miss_rate"]
        dec_ok = all((("accept" if float(r["z"]) < th["t_low"] else "review" if float(r["z"]) < th["t_high"] else "reject") == r["decision"]) for r in test)
        check("P7 test: z-scores, decisions, miss rate and its exact interval recomputed",
              worst_t < 1e-9 and dec_ok and k == b["misses"] and n == b["n"] and abs(lo - b["clopper_pearson_95"][0]) < 1e-9 and abs(hi - b["clopper_pearson_95"][1]) < 1e-9,
              f"{k}/{n} = {100 * k / n:.2f}%, interval {100 * lo:.2f} to {100 * hi:.2f}%")
        st = shares(tg, td, th["t_low"], th["t_high"])
        rev = (1 - MIX) * st["good_review"] + MIX * st["defect_review"]
        cost_ok = all(abs(costs(st, mc)[p] - te["d_cost_per_1000"][f"miss_cost_{mc}"][p]["per_1000"]) < 1e-9
                      for mc in (20, 100, 500) for p in ("three_way", "single_threshold", "human_all"))
        per_toy = []
        for tt in toys():
            rr = [r for r in test if r["toy"] == tt]
            per_toy.append(V2.rank_auroc([int(r["label"]) for r in rr], [float(r["score"]) for r in rr]))
        check("P8 test: review share, cost table and mean per-toy AUROC recomputed",
              abs(rev - te["c_shares_at_mix"]["review_share"]) < 1e-12 and cost_ok
              and abs(np.mean(per_toy) - te["a_b1_test_image_auroc"]["mean"]) < 1e-12,
              f"review share {100 * rev:.2f}%, AUROC {100 * np.mean(per_toy):.2f}")

    r = subprocess.run([sys.executable, "-m", "scripts.report_phase5", "--check"], cwd=ROOT, capture_output=True, text=True)
    check("P9 docs/DECISIONS.md regenerates identically", r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")

    if not args.no_data:
        import hashlib
        frozen = json.load(open(os.path.join(ROOT, "models", "frozen_phase4.json"), encoding="utf-8"))
        bad = []
        for tt, files in frozen["bank_file_sha256"].items():
            for name, dig in files.items():
                with open(os.path.join(ROOT, "data", "features", "madsim", tt, name), "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != dig:
                        bad.append(f"{tt}/{name}")
        check("P10 frozen bank files still match their checksums", not bad, f"{sum(len(v) for v in frozen['bank_file_sha256'].values())} files")

    failed = [x for x in results if not x[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
