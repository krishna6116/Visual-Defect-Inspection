"""Phase 5, before the test split: normalisation and calibration scores (prereg/phase5_addendum.json + erratum).

Run:  python -m scripts.run_phase5 --stage normalise [--toys ...]   (5-fold held-out training-view scores per toy)
      python -m scripts.run_phase5 --stage calibrate [--toys ...]   (score the calibration split with the frozen bank)
      python -m scripts.run_phase5 --stage thresholds              (thresholds, shares, costs, coverage simulation)
Per-toy outputs (worker-safe): results/phase5/norm/<toy>.json, results/phase5/calibration/scores_<toy>.csv.
The test split is never read here (GuardedReader allows selection + calibration only).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from vdi import decide as D
from vdi import eda as E
from vdi import features as Fe
from vdi import patchcore as P
from vdi.data import MAD_SIM, GuardedReader, load_split

OUT = Path("results/phase5")
CACHE = Path("data/features/madsim")
FROZEN = json.loads(Path("models/frozen_phase4.json").read_text())
FOLDERS = ("Burrs", "Missing", "Stains", "good")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_frozen(toy: str) -> None:
    for name, digest in FROZEN["bank_file_sha256"][toy].items():
        if sha256(CACHE / toy / name) != digest:
            raise RuntimeError(f"{toy}/{name} does not match the frozen checksum")


def frozen_bank(toy: str) -> torch.Tensor:
    train = torch.from_numpy(np.load(CACHE / toy / "train.npy"))
    return train.reshape(-1, train.shape[-1])[torch.from_numpy(np.load(CACHE / toy / "b1_coreset_index.npy"))]


def normalise(toy: str) -> None:
    check_frozen(toy)
    t0 = time.process_time()
    train = torch.from_numpy(np.load(CACHE / toy / "train.npy"))
    n = train.shape[0]
    held = np.empty(n)
    for f in range(5):
        fold = np.arange(n) % 5 == f
        model = P.PatchCore().fit(train[torch.from_numpy(~fold)])
        held[fold], _ = model.score(train[torch.from_numpy(fold)])
    out = {"toy": toy, "held_out_scores": held.tolist(), "mean": float(held.mean()), "sd": float(held.std(ddof=1)),
           "cpu_seconds": time.process_time() - t0}
    (OUT / "norm").mkdir(parents=True, exist_ok=True)
    (OUT / "norm" / f"{toy}.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(f"normalise {toy:12s} mean {out['mean']:.4f} sd {out['sd']:.4f}  cpu {out['cpu_seconds']:.0f}s", flush=True)


def calibrate(toy: str, reader, split) -> None:
    check_frozen(toy)
    items = [(f, n) for f in FOLDERS for n in split[toy][f]["calibration"]]
    cache = CACHE / toy / "calibration.npy"
    t0 = time.process_time()
    if cache.exists():
        feats = torch.from_numpy(np.load(cache))
    else:
        backbone = Fe.Backbone()
        out = []
        for s in range(0, len(items), 8):
            x = torch.stack([Fe.to_input(reader.image(MAD_SIM / toy / "test" / f / f"{n}.png")) for f, n in items[s:s + 8]])
            out.append(Fe.embed(backbone, x))
        feats = torch.cat(out)
        np.save(cache, feats.numpy())
    scores, _ = _with_bank(frozen_bank(toy)).score(feats)
    norm = json.loads((OUT / "norm" / f"{toy}.json").read_text())
    (OUT / "calibration").mkdir(parents=True, exist_ok=True)
    with open(OUT / "calibration" / f"scores_{toy}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["folder", "number", "label", "score", "z"])
        for (f, n), s in zip(items, scores):
            w.writerow([f, n, int(f != "good"), repr(float(s)), repr(float((s - norm["mean"]) / norm["sd"]))])
    print(f"calibrate {toy:12s} {len(items)} images  cpu {time.process_time() - t0:.0f}s", flush=True)


def _with_bank(bank: torch.Tensor) -> P.PatchCore:
    m = P.PatchCore()
    m.bank = bank
    return m


def load_z(path_glob: str, score_col: str, toys: list[str], norm: dict):
    """(labels, z, toy, folder) pooled over toys from per-toy score files."""
    lab, z, ty, fo = [], [], [], []
    for t in toys:
        with open(path_glob.format(toy=t), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = float(r[score_col])
                lab.append(int(r["label"]))
                z.append(float(r["z"]) if "z" in r else (s - norm[t]["mean"]) / norm[t]["sd"])
                ty.append(t)
                fo.append(r["folder"])
    return np.array(lab, bool), np.array(z), np.array(ty), np.array(fo)


def thresholds(toys: list[str]) -> None:
    norm = {t: json.loads((OUT / "norm" / f"{t}.json").read_text()) for t in toys}
    lab_c, z_c, _, fo_c = load_z(str(OUT / "calibration" / "scores_{toy}.csv"), "score", toys, norm)
    lab_s, z_s, _, _ = load_z("results/phase3/scores_{toy}.csv", "b1_score", toys, norm)
    good, defect = z_c[~lab_c], z_c[lab_c]
    t_low = D.crc_low_threshold(defect)
    h = D.high_threshold(good, defect, t_low)
    sh = D.band_shares(good, defect, t_low, h)
    costs = {f"miss_cost_{int(mc)}": {p: D.cost_per_1000(sh, p, dict(D.COSTS, miss=mc))
                                      for p in ("three_way", "single_threshold", "human_all")} for mc in D.MISS_COSTS}
    sim = D.coverage_simulation(np.r_[defect, z_s[lab_s]], n_cal=len(defect))
    misses = sim.pop("misses")
    out = {"alpha": D.ALPHA, "capacity": D.CAPACITY, "defect_mix_assumption": D.DEFECT_MIX, "costs_assumption": D.COSTS,
           "n_calibration_good": int((~lab_c).sum()), "n_calibration_defective": int(lab_c.sum()),
           "t_low": t_low, "t_high": h, "calibration_shares": sh,
           "calibration_review_share_at_mix": D.review_share(sh),
           "calibration_scrap_share_at_mix": (1 - D.DEFECT_MIX) * sh["good_reject"],
           "calibration_miss_rate": sh["defect_accept"],
           "calibration_miss_rate_by_type": {d: float((defect[fo_c[lab_c] == d] < t_low).mean()) for d in ("Burrs", "Missing", "Stains")},
           "calibration_cost_per_1000": costs, "coverage_simulation": sim,
           "held_out_note": "held-out training scores come from banks of 4/5 the size, so z of good parts is slightly negative"}
    (OUT / "thresholds.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    np.save(OUT / "_coverage_misses.npy", np.array(misses))
    print(json.dumps({k: out[k] for k in ("t_low", "t_high", "calibration_shares", "calibration_review_share_at_mix",
                                          "calibration_miss_rate", "calibration_miss_rate_by_type", "coverage_simulation")}, indent=1))


def main(argv=None) -> int:
    split = load_split()
    toys = sorted(split)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["normalise", "calibrate", "thresholds"])
    ap.add_argument("--toys", nargs="+", default=toys, choices=toys)
    ap.add_argument("--worker", default="w1")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "thresholds":
        thresholds(toys)
        return 0
    reader = GuardedReader("phase5", {"selection", "calibration"}, split)
    for toy in args.toys:
        normalise(toy) if args.stage == "normalise" else calibrate(toy, reader, split)
    (OUT / "logs").mkdir(exist_ok=True)
    reader.save_log(OUT / "logs" / f"access_{args.stage}_{args.worker}.csv.gz", merge=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
