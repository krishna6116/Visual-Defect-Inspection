"""Phase 1 verification: every EDA number recomputed by a second route.

Run:  python -m scripts.verify_phase1            (all checks; needs data/raw/)
      python -m scripts.verify_phase1 --no-data  (CI: split, access log, summaries, findings doc)

Independent of vdi/eda.py, vdi/data.py and vdi/splits.py (imports none of them):
* split rebuilt from its seed with its own code; disjoint and complete; committed before the first results (git log)
* access log: no calibration/test image or MAD-Real file was read, and every selection image was
* counts with os.listdir; image sizes from PNG headers (main code: Pillow)
* poses with the math module (main code: NumPy); coverage from a latitude-longitude grid (main: Fibonacci sphere)
* mask areas decoded with Pillow (main code: torchvision's PNG decoder)
* nearest-training distances with NumPy brute force on a sample (main code: torch.cdist)
* every summary in eda.json recomputed from the CSVs with the statistics module
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import statistics
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "data", "raw", "mad_sim", "MAD-Sim")
MVTEC = os.path.join(ROOT, "data", "raw", "mvtec_ad")
RES = os.path.join(ROOT, "results", "phase1")
SPLIT = os.path.join(ROOT, "prereg", "split_madsim.json")
COUNTS = os.path.join(ROOT, "results", "phase0", "counts.json")
DEFECTS = ("Burrs", "Missing", "Stains")
FOLDERS = ("Burrs", "Missing", "Stains", "good")

results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def pct(values, q):  # numpy-style linear percentile, written out
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    lo = math.floor(pos)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (pos - lo)


# ---------- checks without data ----------

def check_split(doc, counts):
    sim = counts["mad_sim"]["classes"]
    rebuilt, ok_sizes = {}, True
    for t, toy in enumerate(sorted(sim)):
        rebuilt[toy] = {}
        for k, folder in enumerate(sorted(sim[toy]["test"])):
            n = sim[toy]["test"][folder]
            perm = list(np.random.default_rng([doc["seed"], t, k]).permutation(n))
            a, b = round(0.3 * n), round(0.2 * n)
            rebuilt[toy][folder] = {"selection": sorted(perm[:a]), "calibration": sorted(perm[a:a + b]),
                                    "test": sorted(perm[a + b:])}
            parts = doc["split"][toy][folder]
            members = parts["selection"] + parts["calibration"] + parts["test"]
            ok_sizes &= sorted(members) == list(range(n)) and len(set(members)) == n
    check("W1 split rebuilt from seed 20261130 equals prereg/split_madsim.json; disjoint and complete",
          rebuilt == doc["split"] and ok_sizes,
          f"{sum(len(f[s]) for t in doc['split'].values() for f in t.values() for s in ('selection',))} selection images")


def check_commit_order():
    def first_commit(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H %ct", "--", path], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return (out[-2], int(out[-1])) if out else None

    split_c = first_commit("prereg/split_madsim.json")
    res_c = first_commit("results/phase1/eda.json")
    if split_c is None:
        check("W2 split committed before Phase 1 results", False, "split not committed")
    elif res_c is None:
        check("W2 split committed before Phase 1 results", True, f"split in {split_c[0][:7]}; results not committed yet")
    else:
        anc = subprocess.run(["git", "merge-base", "--is-ancestor", split_c[0], res_c[0]], cwd=ROOT).returncode == 0
        check("W2 split committed before Phase 1 results", anc and split_c[0] != res_c[0],
              f"split {split_c[0][:7]} -> results {res_c[0][:7]}")


def check_access_log(doc):
    with gzip.open(os.path.join(RES, "access_log.csv.gz"), "rt", encoding="utf-8") as f:
        rows = [line.rstrip("\n").split(",", 1) for line in list(f)[1:]]
    bad, seen = [], set()
    for ds, path in rows:
        if "real" in path.lower():
            bad.append(path)
        if ds != "mad_sim":
            continue
        parts = path.split("/")
        if len(parts) == 4 and parts[1] in ("test", "ground_truth"):
            num = int(parts[3].split(".")[0].replace("_mask", ""))
            role = [s for s in ("selection", "calibration", "test") if num in doc["split"][parts[0]][parts[2]][s]]
            if role != ["selection"]:
                bad.append(path)
            seen.add((parts[0], parts[1], parts[2], num))
    expected = {(t, "test", f, n) for t in doc["split"] for f in FOLDERS for n in doc["split"][t][f]["selection"]}
    expected |= {(t, "ground_truth", f, n) for t in doc["split"] for f in DEFECTS for n in doc["split"][t][f]["selection"]}
    check("W3 access log: no calibration/test/MAD-Real file read; every selection image and mask was read",
          not bad and seen == expected, f"{len(rows)} files read, {len(bad)} forbidden" + (f": {bad[:3]}" if bad else ""))


def check_summaries(eda, doc, counts):
    renders, near, loo = load("renders.csv"), load("test_nearest_train.csv"), load("train_nearest_other.csv")
    areas, mv = load("mask_areas_madsim.csv"), load("mask_areas_mvtec.csv")
    fl = lambda rs, k: [float(r[k]) for r in rs]
    ok = []

    t, tr = fl(near, "distance"), fl(loo, "distance")
    tv = eda["test_vs_train"]
    ok.append(close(tv["median_test_to_nearest_train"], statistics.median(t)))
    ok.append(close(tv["median_train_to_nearest_other_train"], statistics.median(tr)))
    ok.append(close(tv["ratio_of_medians"], statistics.median(t) / statistics.median(tr)))
    ok.append(close(tv["train_p95"], pct(tr, 95)))
    ok.append(close(tv["share_test_farther_than_train_p95"], sum(x > pct(tr, 95) for x in t) / len(t)))
    for fo in FOLDERS:
        ok.append(close(tv["median_by_folder"][fo], statistics.median(fl([r for r in near if r["folder"] == fo], "distance"))))

    def same(summary, values):
        return (summary["n"] == len(values) and summary["n_empty"] == sum(v == 0 for v in values) and close(summary["median"], statistics.median(values))
                and close(summary["q1"], pct(values, 25)) and close(summary["q3"], pct(values, 75))
                and close(summary["share_below_1pct"], sum(v < 0.01 for v in values) / len(values))
                and close(summary["share_below_0p1pct"], sum(v < 0.001 for v in values) / len(values)))
    for d in DEFECTS:
        ok.append(same(eda["defect_area_madsim_selection"][d], fl([r for r in areas if r["defect"] == d], "area")))
    for c in eda["defect_area_mvtec"]:
        ok.append(same(eda["defect_area_mvtec"][c], fl([r for r in mv if r["category"] == c], "area")))
    os_ = fl(renders, "object_share")
    ok.append(close(eda["renders"]["object_share_median"], statistics.median(os_)))

    sim = counts["mad_sim"]["classes"]
    bal = eda["balance"]
    ok.append(bal["test_by_type"] == {f: sum(s["test"].get(f, 0) for s in sim.values()) for f in (*DEFECTS, "good")})
    cal = sum(len(doc["split"][t][d]["calibration"]) for t in doc["split"] for d in DEFECTS)
    ok.append(bal["calibration_defective"] == cal)
    ok.append(len(near) == sum(len(doc["split"][t][f]["selection"]) for t in doc["split"] for f in FOLDERS))
    check("W4 every summary in eda.json equals a recomputation from the CSVs (statistics module)", all(ok),
          f"{sum(ok)}/{len(ok)} values")


def check_doc():
    r = subprocess.run([sys.executable, "-m", "scripts.report_phase1", "--check"], cwd=ROOT,
                       capture_output=True, text=True)
    check("W5 docs/EDA_FINDINGS.md regenerates identically and its asserted claims hold", r.returncode == 0,
          (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")


# ---------- checks with data ----------

def png_wh(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def check_counts_sizes(eda, doc):
    toys = sorted(os.listdir(SIM))
    by_type = {f: 0 for f in FOLDERS}
    for toy in toys:
        for f in os.listdir(os.path.join(SIM, toy, "test")):
            by_type[f] += len(os.listdir(os.path.join(SIM, toy, "test", f)))
    train = sum(len(os.listdir(os.path.join(SIM, t, "train", "good"))) for t in toys)
    check("W6 counts re-walked with os.listdir equal eda.json", by_type == eda["balance"]["test_by_type"]
          and train == eda["balance"]["train_total"] == len(load("renders.csv")), f"{train} train, {sum(by_type.values())} test")

    sizes = set()
    for toy in toys:
        for f in os.listdir(os.path.join(SIM, toy, "train", "good")):
            sizes.add(png_wh(os.path.join(SIM, toy, "train", "good", f)))
        for folder in FOLDERS:
            for n in doc["split"][toy][folder]["selection"]:
                sizes.add(png_wh(os.path.join(SIM, toy, "test", folder, f"{n}.png")))
    want = {tuple(int(x) for x in s.split("x")) for s in eda["renders"]["sizes"]}
    check("W7 image sizes from PNG headers equal the sizes the main code read", sizes == want, str(sorted(sizes)))


def check_poses(eda):
    poses = load("poses.csv")
    worst, rings, dirs = 0.0, {}, {}
    for toy in sorted(os.listdir(SIM)):
        with open(os.path.join(SIM, toy, "transforms.json"), encoding="utf-8") as f:
            frames = json.load(f)["frames"]
        mine = {r["file"]: r for r in poses if r["toy"] == toy}
        for fr in frames:
            x, y, z = fr["transform_matrix"][0][3], fr["transform_matrix"][1][3], fr["transform_matrix"][2][3]
            r = math.sqrt(x * x + y * y + z * z)
            el, az = math.degrees(math.asin(z / r)), math.degrees(math.atan2(y, x))
            row = mine[os.path.basename(fr["file_path"])]
            worst = max(worst, abs(el - float(row["elevation_deg"])), abs(az - float(row["azimuth_deg"])))
            rings.setdefault(toy, set()).add(round(el))
            dirs.setdefault(toy, []).append((x / r, y / r, z / r))
    same = all(np.allclose(dirs[t], dirs[sorted(dirs)[0]], atol=1e-6) for t in dirs)
    check("W8 poses recomputed with math equal poses.csv; one 14-ring grid shared by all toys",
          worst < 1e-9 and same == eda["poses"]["same_grid_all_toys"] and
          all(len(v) == len(eda["poses"]["elevation_rings_deg"]) for v in rings.values()), f"max diff {worst:.1e} deg")

    cams = np.array(dirs["01Gorilla"])
    lat = np.radians(np.arange(-90, 90.001, 0.25))
    lon = np.radians(np.arange(-180, 180, 0.25))
    best_max, angles, weights = 0.0, [], []
    for la in lat:
        pts = np.stack([np.cos(la) * np.cos(lon), np.cos(la) * np.sin(lon), np.full_like(lon, np.sin(la))], 1)
        a = np.degrees(np.arccos(np.clip((pts @ cams.T).max(1), -1, 1)))
        best_max = max(best_max, float(a.max()))
        angles.append(a), weights.append(np.full(a.shape, max(np.cos(la), 1e-12)))
    a, w = np.concatenate(angles), np.concatenate(weights)
    order = np.argsort(a)
    wmed = float(a[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)])
    check("W9 sphere coverage re-estimated on a 0.25-degree latitude-longitude grid (area-weighted)",
          abs(best_max - eda["poses"]["max_deg"]) < 0.5 and abs(wmed - eda["poses"]["median_deg"]) < 0.5,
          f"max {best_max:.2f} vs {eda['poses']['max_deg']:.2f}, median {wmed:.2f} vs {eda['poses']['median_deg']:.2f}")


def check_masks():
    from PIL import Image
    bad = 0
    for name, base, key in (("mask_areas_madsim.csv", SIM, "madsim"), ("mask_areas_mvtec.csv", MVTEC, "mvtec")):
        for r in load(name):
            if key == "madsim":
                p = os.path.join(base, r["toy"], "ground_truth", r["defect"], f"{r['number']}_mask.png")
            else:
                p = os.path.join(base, r["category"], "ground_truth", r["defect"], r["file"])
            m = np.asarray(Image.open(p).convert("L"))
            if (m > 127).sum() / m.size != float(r["area"]):
                bad += 1
    n = len(load("mask_areas_madsim.csv")) + len(load("mask_areas_mvtec.csv"))
    check("W10 every mask area re-decoded with Pillow equals the CSV exactly", bad == 0, f"{n} masks, {bad} different")


def check_nearest(sample=150):
    from PIL import Image

    def vec(p):
        im = Image.open(p).convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float64).reshape(-1) / 255.0

    near = load("test_nearest_train.csv")
    rng = np.random.default_rng(7)
    pick = [near[i] for i in rng.choice(len(near), sample, replace=False)]
    cache, bad = {}, 0
    for r in pick:
        toy = r["toy"]
        if toy not in cache:
            files = sorted(os.listdir(os.path.join(SIM, toy, "train", "good")))
            cache[toy] = (files, np.stack([vec(os.path.join(SIM, toy, "train", "good", f)) for f in files]))
        files, mat = cache[toy]
        q = vec(os.path.join(SIM, toy, "test", r["folder"], f"{r['number']}.png"))
        d = np.sqrt(((mat - q) ** 2).sum(1))
        i = int(d.argmin())
        if files[i] != r["nearest_train"] or abs(d[i] - float(r["distance"])) > 1e-4:
            bad += 1
    check("W11 nearest training image recomputed by NumPy brute force (random sample)", bad == 0,
          f"{sample} test images over {len(cache)} toys, {bad} different")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    with open(SPLIT, encoding="utf-8") as f:
        doc = json.load(f)
    with open(COUNTS, encoding="utf-8") as f:
        counts = json.load(f)
    with open(os.path.join(RES, "eda.json"), encoding="utf-8") as f:
        eda = json.load(f)
    check_split(doc, counts)
    check_commit_order()
    check_access_log(doc)
    check_summaries(eda, doc, counts)
    check_doc()
    if not args.no_data:
        check_counts_sizes(eda, doc)
        check_poses(eda)
        check_masks()
        check_nearest()
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
