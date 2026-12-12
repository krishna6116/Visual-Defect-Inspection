"""Phase 6: the one-time final test on real photos (prereg/phase3_criteria.json phase6 + prereg/phase6_addendum.json).

Run:  python -m scripts.run_phase6                 (the one-time run; refuses nothing by itself, the unpack script guards MAD-Real)
      python -m scripts.run_phase6 --summary-only  (rebuild pooled results from saved scores; no image read)
Primary run: frozen PatchCore banks from MAD-Sim renders, Phase 5 per-toy scale and thresholds, unchanged.
Reference run: banks from MAD-Real's own good training photos (AUROC only).
Outputs: results/phase6/primary/scores_<toy>.csv, results/phase6/reference/scores_<toy>.csv, results/phase6_madreal.json,
maps in data/features/madreal/ (git-ignored), read log results/phase6/logs/access_phase6.csv.gz.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps

from scripts.run_phase5 import _with_bank, check_frozen, frozen_bank
from vdi import decide as D
from vdi import eda as E
from vdi import features as Fe
from vdi import metrics as M
from vdi import patchcore as P
from vdi import stats as S
from vdi.data import MAD_REAL, GuardedReader, load_split

OUT = Path("results/phase6")
CACHE = Path("data/features/madreal")
FOLDERS = ("Missing", "Stains", "good")
BATCH = 8
RESULTS = Path("results/phase6_madreal.json")  # the guide's file name


def sim_name(real: str, sim_toys) -> str:
    return next(t for t in sim_toys if t[2:] == real)


def items_of(toy: str) -> list[dict]:
    out = []
    for folder in FOLDERS:
        d = MAD_REAL / toy / "test" / folder
        if not d.exists():
            continue
        for name in E.natural(p.name for p in d.iterdir()):
            n = Path(name).stem
            out.append({"folder": folder, "number": int(n), "label": int(folder != "good"), "path": d / name,
                        "mask": None if folder == "good" else MAD_REAL / toy / "ground_truth" / folder / f"{n}.png"})
    return out


def embed_paths(reader, backbone, paths, cache: Path):
    if cache.exists():
        return torch.from_numpy(np.load(cache))
    out = []
    for s in range(0, len(paths), BATCH):
        out.append(Fe.embed(backbone, torch.stack([Fe.to_input(reader.image(p)) for p in paths[s:s + BATCH]])))
    f = torch.cat(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, f.numpy())
    return f


def pooled_auroc_ci(labels, z, seed=0, n=2000):
    labels, z = np.asarray(labels, bool), np.asarray(z, float)
    g, d = z[~labels], z[labels]
    rng = np.random.default_rng(seed)
    draws = [S.auroc(np.r_[np.zeros(len(g)), np.ones(len(d))], np.r_[rng.choice(g, len(g)), rng.choice(d, len(d))])
             for _ in range(n)]
    return S.auroc(labels, z), np.percentile(draws, [2.5, 97.5]).tolist()


def saved(kind: str, real_toys):
    """Labels, z (float32, as computed in the run) and defect folder from the saved per-image scores."""
    lab, z, fold = [], [], []
    for real in real_toys:
        with open(OUT / kind / f"scores_{real}.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lab.append(r["label"] == "1")
                z.append(float(r["z"]))
                fold.append(r["folder"])
    return np.array(lab), np.array(z, dtype=np.float32), np.array(fold)


def summarise(per_toy: dict, th: dict, real_toys, sim_toys) -> dict:
    """Pooled results from the saved per-image scores (no image is read)."""
    t_low, t_high = th["t_low"], th["t_high"]
    lab, z, fold = saved("primary", real_toys)
    lab_r, z_r, _ = saved("reference", real_toys)
    pooled, ci = pooled_auroc_ci(lab, z)
    pooled_r, ci_r = pooled_auroc_ci(lab_r, z_r)
    good, defect = z[~lab], z[lab]
    k, n = int((defect < t_low).sum()), int(len(defect))
    cp = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    p_bin = float(sps.binomtest(k, n, p=th["alpha"], alternative="greater").pvalue)
    sh = D.band_shares(good, defect, t_low, t_high)
    by_type = {}
    for d in sorted(set(fold[lab])):
        sel = fold == d
        toys = sorted(t for t, v in per_toy.items() if d in v["defect_types"])
        dsh = D.band_shares(good, z[sel], t_low, t_high)
        by_type[d] = {"n_defective": int(sel.sum()), "toys": toys,
                      "primary_pooled_image_auroc_vs_all_good": S.auroc(np.r_[np.zeros(len(good)), np.ones(sel.sum())], np.r_[good, z[sel]]),
                      "reference_pooled_image_auroc_vs_all_good": S.auroc(np.r_[np.zeros((~lab_r).sum()), np.ones(sel.sum())], np.r_[z_r[~lab_r], z_r[sel]]),
                      "mean_per_toy_image_auroc": float(np.mean([per_toy[t]["primary_image_auroc"] for t in toys])),
                      "mean_per_toy_pixel_auroc": float(np.mean([per_toy[t]["primary_pixel_auroc"] for t in toys])),
                      "mean_per_toy_pro": float(np.mean([per_toy[t]["primary_pro"] for t in toys])),
                      "miss_rate": dsh["defect_accept"], "review_share_of_defects": dsh["defect_review"],
                      "reject_share_of_defects": dsh["defect_reject"]}
    # same 10 toys on the MAD-Sim test split (Phase 5 scores), for comparison
    sim_lab, sim_z = [], []
    for real in real_toys:
        with open(f"results/phase5/test/scores_{sim_name(real, sim_toys)}.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["folder"] in ("good", "Missing", "Stains"):
                    sim_lab.append(r["label"] == "1")
                    sim_z.append(float(r["z"]))
    sim_lab, sim_z = np.array(sim_lab), np.array(sim_z)
    sim_pooled, sim_ci = pooled_auroc_ci(sim_lab, sim_z)
    sim_sh = D.band_shares(sim_z[~sim_lab], sim_z[sim_lab], t_low, t_high)
    cal_good = []
    for t in sim_toys:
        with open(f"results/phase5/calibration/scores_{t}.csv", encoding="utf-8") as fh:
            cal_good += [float(r["z"]) for r in csv.DictReader(fh) if r["label"] == "0"]
    ks = sps.ks_2samp(good, cal_good)
    return {"opened": json.loads((OUT / "unpack_log.json").read_text())["unpacked_at"],
            "t_low": t_low, "t_high": t_high, "alpha": th["alpha"],
            "n_good": int((~lab).sum()), "n_defective": n, "per_toy": per_toy,
            "primary": {"pooled_image_auroc": pooled, "pooled_image_auroc_ci95": ci,
                        "mean_per_toy_image_auroc": float(np.mean([v["primary_image_auroc"] for v in per_toy.values()])),
                        "mean_per_toy_pixel_auroc": float(np.mean([v["primary_pixel_auroc"] for v in per_toy.values()])),
                        "mean_per_toy_pro": float(np.mean([v["primary_pro"] for v in per_toy.values()])),
                        "miss_rate": {"misses": k, "n": n, "rate": k / n, "clopper_pearson_95": [cp.low, cp.high],
                                      "one_sided_binomial_p_rate_gt_alpha": p_bin, "guarantee_holds": p_bin >= 0.05,
                                      "by_type": {d: v["miss_rate"] for d, v in by_type.items()}},
                        "shares": sh, "review_share_at_mix": D.review_share(sh),
                        "scrap_share_at_mix": (1 - D.DEFECT_MIX) * sh["good_reject"],
                        "median_good_z": float(np.median(good)), "median_defective_z": float(np.median(defect))},
            "reference": {"pooled_image_auroc": pooled_r, "pooled_image_auroc_ci95": ci_r,
                          "mean_per_toy_image_auroc": float(np.mean([v["reference_image_auroc"] for v in per_toy.values()]))},
            "madsim_same_toys": {"pooled_image_auroc": sim_pooled, "pooled_image_auroc_ci95": sim_ci,
                                 "miss_rate": sim_sh["defect_accept"], "review_share_at_mix": D.review_share(sim_sh),
                                 "scrap_share_at_mix": (1 - D.DEFECT_MIX) * sim_sh["good_reject"],
                                 "median_good_z": float(np.median(sim_z[~sim_lab]))},
            "drift_ks": {"statistic": float(ks.statistic), "p": float(ks.pvalue), "alpha": 0.01, "drift_detected": bool(ks.pvalue < 0.01),
                         "n_real_good": int(len(good)), "n_sim_calibration_good": len(cal_good)},
            "by_type": by_type}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true",
                    help="rebuild the pooled results from the saved per-image scores and per-toy metrics; reads no image")
    if ap.parse_args(argv).summary_only:
        old = json.loads(RESULTS.read_text())
        th = json.loads(Path("results/phase5/thresholds.json").read_text())
        res = summarise(old["per_toy"], th, sorted(old["per_toy"]), sorted(load_split()))
        RESULTS.write_text(json.dumps(res, indent=2) + "\n", newline="\n")
        print(f"Rewrote {RESULTS} from saved scores")
        return 0
    return run()


def run() -> int:
    for path in ("results/phase6/unpack_log.json", "results/phase5/thresholds.json"):
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode or \
           subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode:
            sys.exit(f"{path} must be committed and unchanged")
    torch.set_num_threads(1)
    split = load_split()
    sim_toys = sorted(split)
    real_toys = sorted(p.name for p in MAD_REAL.iterdir() if p.is_dir())
    th = json.loads(Path("results/phase5/thresholds.json").read_text())
    t_low, t_high = th["t_low"], th["t_high"]
    reader = GuardedReader("phase6", {"mad_real"}, split)
    backbone = Fe.Backbone()
    per_toy, prim, ref = {}, {}, {}
    for real in real_toys:
        sim = sim_name(real, sim_toys)
        check_frozen(sim)
        items = items_of(real)
        feats = embed_paths(reader, backbone, [it["path"] for it in items], CACHE / real / "test.npy")
        # primary: frozen render bank, Phase 5 scale and thresholds
        scores, patch = _with_bank(frozen_bank(sim)).score(feats)
        norm = json.loads(Path(f"results/phase5/norm/{sim}.json").read_text())
        z = (scores - norm["mean"]) / norm["sd"]
        maps = P.heatmap(patch).astype(np.float32)
        np.save(CACHE / real / "maps_primary.npy", maps)
        masks = np.stack([Fe.to_mask(reader.image(it["mask"])).numpy() if it["mask"] else np.zeros((224, 224), bool) for it in items])
        has_px = masks.reshape(len(masks), -1).any(1)
        labels = np.array([it["label"] for it in items], bool)
        keep = ~labels | has_px
        dec = D.decide(z, t_low, t_high)
        # reference: bank from the toy's real good training photos
        train_paths = [MAD_REAL / real / "train" / "good" / n for n in E.natural(p.name for p in (MAD_REAL / real / "train" / "good").iterdir())]
        ftr = embed_paths(reader, backbone, train_paths, CACHE / real / "train.npy")
        held = np.empty(len(ftr))
        for f in range(5):
            fold = np.arange(len(ftr)) % 5 == f
            held[fold], _ = P.PatchCore().fit(ftr[torch.from_numpy(~fold)]).score(ftr[torch.from_numpy(fold)])
        ref_scores, _ = P.PatchCore().fit(ftr).score(feats)
        z_ref = (ref_scores - held.mean()) / held.std(ddof=1)
        for kind, sc, zz, extra in (("primary", scores, z, dec), ("reference", ref_scores, z_ref, None)):
            d = OUT / kind
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"scores_{real}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["folder", "number", "label", "has_pixels", "score", "z"] + (["decision"] if extra is not None else []))
                for i, it in enumerate(items):
                    w.writerow([it["folder"], it["number"], it["label"], int(has_px[i]), repr(float(sc[i])), repr(float(zz[i]))]
                               + ([extra[i]] if extra is not None else []))
        per_toy[real] = {"sim_toy": sim, "n_good": int((~labels).sum()), "n_defective": int(labels.sum()),
                         "defect_types": sorted({it["folder"] for it in items if it["label"]}),
                         "n_defective_without_pixels": int((labels & ~has_px).sum()),
                         "primary_image_auroc": M.image_auroc(labels, scores),
                         "primary_pixel_auroc": M.pixel_auroc(masks[keep], maps[keep]),
                         "primary_pro": M.pro_score(masks[keep], maps[keep]),
                         "primary_miss_rate": float((z[labels] < t_low).mean()),
                         "reference_image_auroc": M.image_auroc(labels, ref_scores),
                         "reference_held_out_mean": float(held.mean()), "reference_held_out_sd": float(held.std(ddof=1))}
        prim[real] = (labels, z, np.array([it["folder"] for it in items]))
        ref[real] = (labels, z_ref)
        print(f"{real:9s} (sim {sim}) primary AUROC {100 * per_toy[real]['primary_image_auroc']:5.1f}  "
              f"reference {100 * per_toy[real]['reference_image_auroc']:5.1f}  miss {100 * per_toy[real]['primary_miss_rate']:4.1f}%",
              flush=True)
    (OUT / "logs").mkdir(exist_ok=True)
    reader.save_log(OUT / "logs" / "access_phase6.csv.gz")

    res = summarise(per_toy, th, real_toys, sim_toys)
    RESULTS.write_text(json.dumps(res, indent=2) + "\n", newline="\n")
    print(json.dumps({k2: res[k2] for k2 in ("primary", "reference", "madsim_same_toys", "drift_ks", "by_type")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
