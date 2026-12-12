"""Phase 6 verification (prereg/phase6_addendum.json verification_plan).

Run:  python -m scripts.verify_phase6            (all checks; needs data/ for the recount, checksums and pixel metrics)
      python -m scripts.verify_phase6 --full     (also refits the reference banks to recompute their held-out scaling, ~10 CPU min)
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
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)
    res = json.load(open(os.path.join(ROOT, "results", "phase6_madreal.json"), encoding="utf-8"))
    th = json.load(open(os.path.join(P5, "thresholds.json"), encoding="utf-8"))
    t_low, t_high, alpha = th["t_low"], th["t_high"], th["alpha"]
    per_toy = res["per_toy"]
    real_toys = sorted(per_toy)

    # Q1 commit order
    c = {k: V5.first_commit(p) for k, p in {"criteria": "prereg/phase3_criteria.json", "frozen": "models/frozen_phase4.json",
                                            "thresholds": "results/phase5/thresholds.json", "addendum": "prereg/phase6_addendum.json",
                                            "unpack": "results/phase6/unpack_log.json", "results": "results/phase6/results.json",
                                            "renamed": "results/phase6_madreal.json"}.items()}
    if c["results"] is None:
        ok_order, det = all(c[k] and V5.is_anc(c[k], c["unpack"]) for k in ("criteria", "frozen", "thresholds", "addendum")), "results not committed yet"
    else:
        ok_order = all(c[k] and V5.is_anc(c[k], c["unpack"]) for k in ("criteria", "frozen", "thresholds", "addendum")) \
            and c["unpack"] != c["results"] and V5.is_anc(c["unpack"], c["results"]) \
            and (c["renamed"] is None or V5.is_anc(c["results"], c["renamed"]))
        det = "criteria, frozen model, thresholds, addendum -> unpack log -> results (later renamed to the guide's file name)"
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

    # Q12 bootstrap intervals redrawn (seed 0, 2,000 resamples, good and defective separately)
    def quantile(v, q):
        v = sorted(v)
        pos = (len(v) - 1) * q
        lo_i = math.floor(pos)
        return v[lo_i] + (v[min(lo_i + 1, len(v) - 1)] - v[lo_i]) * (pos - lo_i)

    def boot_ci(labels, zz):
        labels = np.asarray(labels, bool)
        g, d = zz[~labels], zz[labels]
        rng = np.random.default_rng(0)
        y = np.r_[np.zeros(len(g), bool), np.ones(len(d), bool)]
        draws = [V2.rank_auroc(y, np.r_[rng.choice(g, len(g)), rng.choice(d, len(d))], fast=True) for _ in range(2000)]
        return [quantile(draws, 0.025), quantile(draws, 0.975)]
    z32 = np.array(z, dtype=np.float32)
    zr32 = np.array(z_r, dtype=np.float32)
    sim_lab, sim_z = [], []
    for real in real_toys:
        with open(os.path.join(P5, "test", f"scores_{per_toy[real]['sim_toy']}.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["folder"] in ("good", "Missing", "Stains"):
                    sim_lab.append(r["label"] == "1")
                    sim_z.append(float(r["z"]))
    sim_lab, sim_z = np.array(sim_lab), np.array(sim_z)
    worst_ci = 0.0
    for got, want in ((boot_ci(lab, z32), res["primary"]["pooled_image_auroc_ci95"]),
                      (boot_ci(lab_r, zr32), res["reference"]["pooled_image_auroc_ci95"]),
                      (boot_ci(sim_lab, sim_z), res["madsim_same_toys"]["pooled_image_auroc_ci95"])):
        worst_ci = max(worst_ci, abs(got[0] - want[0]), abs(got[1] - want[1]))
    check("Q12 bootstrap intervals (primary, reference, MAD-Sim column) redrawn with seed 0; rank AUROC, hand percentiles",
          worst_ci < 1e-9, f"worst bound diff {worst_ci:.1e}")

    # Q13 reference z from raw scores and the stored held-out statistics
    worst_r = 0.0
    for real in real_toys:
        m, sd = per_toy[real]["reference_held_out_mean"], per_toy[real]["reference_held_out_sd"]
        for r in rows_of("reference", real):
            worst_r = max(worst_r, abs((float(np.float32(r["score"])) - m) / sd - float(r["z"])))  # run: float32 scores minus a float64 mean
    check("Q13 reference z recomputed from raw scores and the stored held-out mean and sd", worst_r < 1e-12, f"worst diff {worst_r:.1e}")

    # Q14 MAD-Sim comparison column
    ms = res["madsim_same_toys"]
    sg, sd_ = sorted(sim_z[~sim_lab]), sorted(sim_z[sim_lab])
    ssh = V5.shares(sg, sd_, t_low, t_high)
    med = (sg[len(sg) // 2] + sg[(len(sg) - 1) // 2]) / 2
    diffs = [abs(V2.rank_auroc(sim_lab, sim_z) - ms["pooled_image_auroc"]), abs(ssh["defect_accept"] - ms["miss_rate"]),
             abs(0.95 * ssh["good_review"] + 0.05 * ssh["defect_review"] - ms["review_share_at_mix"]),
             abs(0.95 * ssh["good_reject"] - ms["scrap_share_at_mix"]), abs(med - ms["median_good_z"])]
    check("Q14 MAD-Sim comparison column (same 10 toys, Phase 5 test scores) recomputed", max(diffs) < 1e-9,
          f"AUROC {100 * ms['pooled_image_auroc']:.1f}, {len(sim_z)} images")

    # Q15 per defect type
    folders = np.array([r["folder"] for real in real_toys for r in rows_of("primary", real)])
    worst_t, ok_t = 0.0, True
    for d, v in res["by_type"].items():
        sel = folders == d
        toys_d = sorted(t for t in real_toys if d in per_toy[t]["defect_types"])
        ok_t &= toys_d == v["toys"] and int(sel.sum()) == v["n_defective"]
        y = np.r_[np.zeros((~lab).sum(), bool), np.ones(sel.sum(), bool)]
        dz = sorted(z[sel])
        sh_d = V5.shares(good, dz, t_low, t_high)
        got = [V2.rank_auroc(y, np.r_[z[~lab], z[sel]]), V2.rank_auroc(y, np.r_[z_r[~lab_r], z_r[sel]]),
               sum(per_toy[t]["primary_image_auroc"] for t in toys_d) / len(toys_d),
               sum(per_toy[t]["primary_pixel_auroc"] for t in toys_d) / len(toys_d),
               sum(per_toy[t]["primary_pro"] for t in toys_d) / len(toys_d),
               sh_d["defect_accept"], sh_d["defect_review"], sh_d["defect_reject"]]
        want = [v["primary_pooled_image_auroc_vs_all_good"], v["reference_pooled_image_auroc_vs_all_good"], v["mean_per_toy_image_auroc"],
                v["mean_per_toy_pixel_auroc"], v["mean_per_toy_pro"], v["miss_rate"], v["review_share_of_defects"], v["reject_share_of_defects"]]
        worst_t = max(worst_t, max(abs(a - b) for a, b in zip(got, want)))
    check("Q15 per-defect-type table recomputed (toys, counts, AUROC by rank formula, shares by counting, per-toy means)",
          ok_t and worst_t < 1e-9 and set(res["by_type"]) == {"Missing", "Stains"},
          ", ".join(f"{d} {100 * v['primary_pooled_image_auroc_vs_all_good']:.1f} / {100 * v['reference_pooled_image_auroc_vs_all_good']:.1f}"
                    for d, v in res["by_type"].items()))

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

    if args.full and not args.no_data:
        import torch
        from vdi import patchcore as P
        torch.set_num_threads(1)
        worst_m, worst_s = 0.0, 0.0
        for real in real_toys:
            ftr = torch.from_numpy(np.load(os.path.join(CACHE, real, "train.npy")))
            held = np.empty(len(ftr))
            for f in range(5):
                fold = np.arange(len(ftr)) % 5 == f
                held[fold], _ = P.PatchCore().fit(ftr[torch.from_numpy(~fold)]).score(ftr[torch.from_numpy(fold)])
            m = sum(held) / len(held)
            sd = math.sqrt(sum((x - m) ** 2 for x in held) / (len(held) - 1))
            worst_m = max(worst_m, abs(m - per_toy[real]["reference_held_out_mean"]))
            worst_s = max(worst_s, abs(sd - per_toy[real]["reference_held_out_sd"]))
            print(f"  refit {real}: held-out mean {m:.6f}", flush=True)
        check("Q16 reference held-out scaling refitted from the cached real training features (5 folds, seed 0)",
              worst_m < 1e-6 and worst_s < 1e-6, f"worst mean diff {worst_m:.1e}, worst sd diff {worst_s:.1e}")

    n_ok = sum(r[1] for r in results)
    print(f"\n{n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
