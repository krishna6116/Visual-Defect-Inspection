"""Phase 5: open the MAD-Sim test split ONCE and report (prereg/phase5_addendum.json test_split_report).

Refuses to run unless results/phase5/thresholds.json is committed and unchanged, the frozen bank checksums match,
and the test split has not been opened before (marker results/phase5/test/OPENED).

Run:  python -m scripts.open_test_phase5
Outputs: results/phase5/test/scores_<toy>.csv, results/phase5/test_results.json, read log results/phase5/logs/access_test.csv.gz
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps

from scripts.run_phase5 import CACHE, FOLDERS, OUT, _with_bank, check_frozen, frozen_bank
from vdi import decide as D
from vdi import features as Fe
from vdi import stats as S
from vdi.data import MAD_SIM, GuardedReader, load_split

TEST = OUT / "test"
MARK = TEST / "OPENED"


def preconditions() -> None:
    thr = "results/phase5/thresholds.json"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", thr], capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", thr]).returncode == 0
    if not (tracked and clean):
        sys.exit("thresholds.json must be committed and unchanged before the test split is opened")
    if MARK.exists():
        sys.exit(f"the test split was already opened ({MARK.read_text().strip()}); it is opened only once")


def main() -> int:
    preconditions()
    torch.set_num_threads(1)
    split = load_split()
    toys = sorted(split)
    for t in toys:
        check_frozen(t)
    TEST.mkdir(parents=True, exist_ok=True)
    MARK.write_text(f"opened {dt.datetime.now().isoformat(timespec='seconds')}\n", newline="\n")
    thr = json.loads((OUT / "thresholds.json").read_text())
    t_low, h = thr["t_low"], thr["t_high"]
    reader = GuardedReader("phase5-test", {"selection", "calibration", "test"}, split)
    backbone = Fe.Backbone()
    per_toy = {}
    for toy in toys:
        items = [(f, n) for f in FOLDERS for n in split[toy][f]["test"]]
        cache = CACHE / toy / "test.npy"
        out = []
        for s in range(0, len(items), 8):
            x = torch.stack([Fe.to_input(reader.image(MAD_SIM / toy / "test" / f / f"{n}.png")) for f, n in items[s:s + 8]])
            out.append(Fe.embed(backbone, x))
        feats = torch.cat(out)
        np.save(cache, feats.numpy())
        scores, _ = _with_bank(frozen_bank(toy)).score(feats)
        norm = json.loads((OUT / "norm" / f"{toy}.json").read_text())
        z = (scores - norm["mean"]) / norm["sd"]
        with open(TEST / f"scores_{toy}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["folder", "number", "label", "score", "z", "decision"])
            for (f, n), s, zz, dcs in zip(items, scores, z, D.decide(z, t_low, h)):
                w.writerow([f, n, int(f != "good"), repr(float(s)), repr(float(zz)), dcs])
        per_toy[toy] = (np.array([f != "good" for f, _ in items]), np.asarray(scores), z, np.array([f for f, _ in items]))
        print(f"test {toy:12s} {len(items)} images scored", flush=True)
    (OUT / "logs").mkdir(exist_ok=True)
    reader.save_log(OUT / "logs" / "access_test.csv.gz")

    # (a) B1 test AUROC (the frozen model is B1: no comparison)
    boot = S.bootstrap_primary({t: (l, s, s) for t, (l, s, _, _) in per_toy.items()}, n_boot=2000, seed=0)
    # (b) miss rate
    lab = np.concatenate([v[0] for v in per_toy.values()])
    z = np.concatenate([v[2] for v in per_toy.values()])
    fold = np.concatenate([v[3] for v in per_toy.values()])
    toy_of = np.concatenate([[t] * len(v[0]) for t, v in per_toy.items()])
    good, defect = z[~lab], z[lab]
    k, n = int((defect < t_low).sum()), int(len(defect))
    ci = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    one_sided_p = float(sps.binomtest(k, n, p=thr["alpha"], alternative="greater").pvalue)
    sh = D.band_shares(good, defect, t_low, h)
    # (d) costs with bootstrap
    rng = np.random.default_rng(0)
    policies = ("three_way", "single_threshold", "human_all")
    cost = {}
    for mc in D.MISS_COSTS:
        c = dict(D.COSTS, miss=mc)
        point = {p: D.cost_per_1000(sh, p, c) for p in policies}
        draws = {p: [] for p in policies}
        for _ in range(2000):
            g = rng.choice(good, len(good))
            d = rng.choice(defect, len(defect))
            bs = D.band_shares(g, d, t_low, h)
            for p in policies:
                draws[p].append(D.cost_per_1000(bs, p, c))
        cost[f"miss_cost_{int(mc)}"] = {p: {"per_1000": point[p], "ci95": np.percentile(draws[p], [2.5, 97.5]).tolist()}
                                        for p in policies}
    res = {"opened": MARK.read_text().strip(), "t_low": t_low, "t_high": h, "alpha": thr["alpha"],
           "n_test_good": int((~lab).sum()), "n_test_defective": n,
           "a_b1_test_image_auroc": {"mean": boot["a"], "ci95": boot["a_ci95"],
                                     "note": "frozen model is B1; Phase 4 comparison not applicable"},
           "b_miss_rate": {"misses": k, "n": n, "rate": k / n, "clopper_pearson_95": [ci.low, ci.high],
                           "one_sided_binomial_p_rate_gt_alpha": one_sided_p,
                           "by_type": {d: float((defect[fold[lab] == d] < t_low).mean()) for d in ("Burrs", "Missing", "Stains")},
                           "by_toy": {t: float((z[lab & (toy_of == t)] < t_low).mean()) for t in per_toy}},
           "c_shares_at_mix": {"review_share": D.review_share(sh), "scrap_share": (1 - D.DEFECT_MIX) * sh["good_reject"],
                               "test_shares": sh},
           "d_cost_per_1000": cost}
    (OUT / "test_results.json").write_text(json.dumps(res, indent=2) + "\n", newline="\n")
    print(json.dumps({k2: res[k2] for k2 in ("a_b1_test_image_auroc", "b_miss_rate", "c_shares_at_mix")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
