"""Phase 6 verification (prereg/phase6_addendum.json verification_plan).

Run:  python -m scripts.verify_phase6            (all checks; needs data/ for the recount, checksums and pixel metrics)
      python -m scripts.verify_phase6 --no-data  (CI)

Second routes (does not import vdi.metrics, vdi.stats or vdi.decide):
* z recomputed from raw scores and the Phase 5 held-out statistics (float32 arithmetic, as in verify_phase5)
* decisions recomputed from the committed thresholds; pooled and per-toy AUROC by the rank formula (Phase 2 code)
* miss rate by counting; Clopper-Pearson from beta quantiles; one-sided binomial p by summing the pmf
* review / scrap shares by bisect counting; KS statistic from the two empirical CDFs written out by hand
* pixel AUROC and PRO from masks re-made with Pillow and the saved maps (threshold grid, region loop)
* git: criteria, frozen model, Phase 5 thresholds and this addendum predate the unpack log, which predates the results
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import sys

import numpy as np

from scripts import verify_phase1 as V1
from scripts import verify_phase2 as V2
from scripts import verify_phase5 as V5

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase6")
P5 = os.path.join(ROOT, "results", "phase5")
REAL = os.path.join(ROOT, "data", "raw", "mad_real", "MAD-Real")
CACHE = os.path.join(ROOT, "data", "features", "madreal")
results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def rows_of(kind, toy):
    with open(os.path.join(RES, kind, f"scores_{toy}.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def binom_sf(k, n, p):  # P(X >= k)
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def ks_stat(a, b):
    a, b = sorted(a), sorted(b)
    pts = sorted(set(a) | set(b))
    return max(abs(bisect.bisect_right(a, x) / len(a) - bisect.bisect_right(b, x) / len(b)) for x in pts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    res = json.load(open(os.path.join(RES, "results.json"), encoding="utf-8"))
    th = json.load(open(os.path.join(P5, "thresholds.json"), encoding="utf-8"))
    t_low, t_high, alpha = th["t_low"], th["t_high"], th["alpha"]
    per_toy = res["per_toy"]
    real_toys = sorted(per_toy)

    # Q1 commit order
    c = {k: V5.first_commit(p) for k, p in {"criteria": "prereg/phase3_criteria.json", "frozen": "models/frozen_phase4.json",
                                            "thresholds": "results/phase5/thresholds.json", "addendum": "prereg/phase6_addendum.json",
                                            "unpack": "results/phase6/unpack_log.json", "results": "results/phase6/results.json"}.items()}
    if c["results"] is None:
        ok_order, det = all(c[k] and V5.is_anc(c[k], c["unpack"]) for k in ("criteria", "frozen", "thresholds", "addendum")), "results not committed yet"
    else:
        ok_order = all(c[k] and V5.is_anc(c[k], c["unpack"]) for k in ("criteria", "frozen", "thresholds", "addendum")) \
            and c["unpack"] != c["results"] and V5.is_anc(c["unpack"], c["results"])
        det = "criteria, frozen model, thresholds, addendum -> unpack log -> results"
    check("Q1 commit order: everything fixed before MAD-Real was unpacked", ok_order, det)
    unch = V5.first_commit("results/phase5/thresholds.json") and \
        os.popen(f'git -C "{ROOT}" log --format=%H -- results/phase5/thresholds.json').read().split() == [V5.first_commit("results/phase5/thresholds.json")]
    check("Q2 Phase 5 thresholds never changed after their commit", unch)

    # Q3 z and decisions
    ns = V5.norm_stats()
    worst, bad_dec, n_rows = 0.0, 0, 0
    for real in real_toys:
        m, sd, _ = ns[per_toy[real]["sim_toy"]]
        for r in rows_of("primary", real):
            z = float((np.float32(r["score"]) - m) / sd)
            worst = max(worst, abs(z - float(r["z"])))
            want = "accept" if float(r["z"]) < t_low else ("review" if float(r["z"]) < t_high else "reject")
            bad_dec += want != r["decision"]
            n_rows += 1
    check("Q3 primary z-scores recomputed from raw scores and MAD-Sim statistics; decisions from the committed thresholds",
          worst < 1e-9 and bad_dec == 0 and n_rows == res["n_good"] + res["n_defective"] == 271,
          f"{n_rows} images, worst z diff {worst:.1e}, {bad_dec} decision mismatches")

    # Q4 pooled and per-toy AUROC (rank formula)
    def pooled(kind):
        lab, z = [], []
        for real in real_toys:
            for r in rows_of(kind, real):
                lab.append(r["label"] == "1")
                z.append(float(r["z"]))
        return np.array(lab), np.array(z)
    lab, z = pooled("primary")
    lab_r, z_r = pooled("reference")
    d1 = abs(V2.rank_auroc(lab, z) - res["primary"]["pooled_image_auroc"])
    d2 = abs(V2.rank_auroc(lab_r, z_r) - res["reference"]["pooled_image_auroc"])
    d3 = max(abs(V2.rank_auroc([r["label"] == "1" for r in rows_of(k, t)], [float(r["score"]) for r in rows_of(k, t)])
                 - per_toy[t][f"{k}_image_auroc"]) for t in real_toys for k in ("primary", "reference"))
    lo, hi = res["primary"]["pooled_image_auroc_ci95"]
    check("Q4 pooled and per-toy image AUROC (primary and reference) by the rank formula",
          max(d1, d2, d3) < 1e-9 and lo <= res["primary"]["pooled_image_auroc"] <= hi,
          f"primary {100 * res['primary']['pooled_image_auroc']:.1f}, reference {100 * res['reference']['pooled_image_auroc']:.1f}")

    # Q5 miss rate, interval, binomial test
    defect, good = sorted(z[lab]), sorted(z[~lab])
    k, n = bisect.bisect_left(defect, t_low), len(defect)
    from scipy.stats import beta
    cp = [0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))]
    p = binom_sf(k, n, alpha)
    mr = res["primary"]["miss_rate"]
    check("Q5 miss rate by counting; Clopper-Pearson from beta quantiles; one-sided binomial p from the pmf",
          k == mr["misses"] and n == mr["n"] == 221 and max(abs(cp[0] - mr["clopper_pearson_95"][0]), abs(cp[1] - mr["clopper_pearson_95"][1])) < 1e-9
          and abs(p - mr["one_sided_binomial_p_rate_gt_alpha"]) < 1e-9 and (p >= 0.05) == mr["guarantee_holds"],
          f"{k}/{n} = {100 * k / n:.1f}%, p {p:.2g}, guarantee {'holds' if p >= 0.05 else 'broken'}")

    # Q6 shares
    sh = V5.shares(good, defect, t_low, t_high)
    rev = 0.95 * sh["good_review"] + 0.05 * sh["defect_review"]
    check("Q6 review and scrap shares at the 5% mix by bisect counting",
          abs(rev - res["primary"]["review_share_at_mix"]) < 1e-12 and abs(0.95 * sh["good_reject"] - res["primary"]["scrap_share_at_mix"]) < 1e-12,
          f"review {100 * rev:.1f}%, scrap {100 * 0.95 * sh['good_reject']:.1f}%")

    # Q7 drift KS
    cal = []
    for t in V5.toys():
        with open(os.path.join(P5, "calibration", f"scores_{t}.csv"), encoding="utf-8") as f:
            cal += [float(r["z"]) for r in csv.DictReader(f) if r["label"] == "0"]
    ks = ks_stat(good, cal)
    check("Q7 drift: KS statistic from hand-written empirical CDFs",
          abs(ks - res["drift_ks"]["statistic"]) < 1e-12 and res["drift_ks"]["drift_detected"] == (res["drift_ks"]["p"] < 0.01),
          f"D = {ks:.3f}, p {res['drift_ks']['p']:.2g}")

    # Q8 the generated doc carries the headline numbers
    doc = open(os.path.join(ROOT, "docs", "SIM_TO_REAL.md"), encoding="utf-8").read() if os.path.exists(os.path.join(ROOT, "docs", "SIM_TO_REAL.md")) else ""
    need = [f"{100 * res['primary']['pooled_image_auroc']:.1f}", f"{100 * res['reference']['pooled_image_auroc']:.1f}", f"{mr['misses']}/{mr['n']}"]
    check("Q8 docs/SIM_TO_REAL.md shows the headline numbers", doc and all(s in doc for s in need), ", ".join(need))

    if not args.no_data:
        files = sum(len(fs) for _, _, fs in os.walk(os.path.dirname(REAL)))
        log = json.load(open(os.path.join(RES, "unpack_log.json"), encoding="utf-8"))
        check("Q9 unpacked MAD-Real recounted from disk matches the unpack log", files == log["files"], f"{files} files")
        sys.path.insert(0, ROOT)
        from scripts.run_phase5 import check_frozen
        try:
            for t in V5.toys():
                check_frozen(t)
            ok = True
        except SystemExit:
            ok = False
        check("Q10 frozen bank files still match models/frozen_phase4.json", ok)
        from PIL import Image
        wa, wp = 0.0, 0.0
        for real in real_toys:
            rows = rows_of("primary", real)
            maps = np.load(os.path.join(CACHE, real, "maps_primary.npy"))
            masks = np.zeros(maps.shape, bool)
            for i, r in enumerate(rows):
                if r["label"] == "1":
                    im = Image.open(os.path.join(REAL, real, "ground_truth", r["folder"], f"{r['number']}.png")).convert("L")
                    w, h = im.size
                    s = 256 / min(w, h)
                    im = im.resize((round(w * s), round(h * s)), Image.Resampling.NEAREST)
                    left, top = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
                    masks[i] = np.asarray(im.crop((left, top, left + 224, top + 224))) > 0
            keep = np.array([r["label"] == "0" for r in rows]) | masks.reshape(len(masks), -1).any(1)
            wa = max(wa, abs(V2.rank_auroc(masks[keep].reshape(-1), maps[keep].reshape(-1).astype(np.float64), fast=True) - per_toy[real]["primary_pixel_auroc"]))
            wp = max(wp, abs(V2.pro_by_thresholds(masks[keep], maps[keep]) - per_toy[real]["primary_pro"]))
        check("Q11 pixel AUROC (rank formula) and PRO (threshold grid) from masks re-made with Pillow",
              wa < 1e-6 and wp < 0.005, f"worst pixel AUROC diff {wa:.1e}, worst PRO diff {100 * wp:.3f} points")

    n_ok = sum(r[1] for r in results)
    print(f"\n{n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
