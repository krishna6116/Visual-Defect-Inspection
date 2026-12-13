"""Phase 7: ONNX export, INT8, float check, evaluation on the calibration split, timing (prereg/phase7_addendum.json).

Run, in order:
  python -m scripts.run_phase7 --stage export
  python -m scripts.run_phase7 --stage banks32    (float32 bank files, needed when the float model ships)
  python -m scripts.run_phase7 --stage float_check
  python -m scripts.run_phase7 --stage evaluate [--toys ...]   (worker-safe: one file per toy and variant)
  python -m scripts.run_phase7 --stage timing
  python -m scripts.run_phase7 --stage summary
Files: data/export/ (git-ignored), results/phase7/ (manifest, float check, scores, timing), results/phase7_speed.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase5 import check_frozen, frozen_bank
from vdi import decide as D
from vdi import export as X
from vdi import features as Fe
from vdi import patchcore as P
from vdi import stats as S
from vdi.data import MAD_SIM, GuardedReader, load_split

OUT = Path("results/phase7")
SPEED = Path("results/phase7_speed.json")
FOLDERS = ("Burrs", "Missing", "Stains", "good")
FILES = {"float": "inspector_fp32.onnx", "int8_bank32": "inspector_int8_bank32.onnx", "deployed": "inspector_int8.onnx"}
BANK = "bank_{toy}.f16"
BANK32 = "bank_{toy}.f32"  # the float model is float32 throughout (addendum rule)


def toys() -> list[str]:
    return sorted(load_split())


def calibration_items(split) -> list[tuple[str, str, int]]:
    return sorted((t, f, int(n)) for t in split for f in FOLDERS for n in split[t][f]["calibration"])


def fixed_sample(split) -> list[tuple[str, str, int]]:
    items = calibration_items(split)
    idx = np.random.default_rng(50).choice(len(items), 50, replace=False)
    return [items[i] for i in idx]


def image_of(reader, toy, folder, n) -> torch.Tensor:
    return X.to_unit(reader.image(MAD_SIM / toy / "test" / folder / f"{n}.png"))


@lru_cache(maxsize=1)
def bank32(toy: str) -> np.ndarray:
    return frozen_bank(toy).numpy()


def bank_for(variant: str, toy: str) -> np.ndarray:
    if variant == "deployed":
        return X.load_bank(X.EXPORT / BANK.format(toy=toy))
    return bank32(toy)


def committed(path: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0 and \
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0


def stage_export() -> None:
    torch.set_num_threads(1)
    bb = Fe.Backbone()
    X.export(bb, X.EXPORT / FILES["float"])
    base16 = X.export(bb, X.EXPORT / "_base_bank16.onnx", torch.float16)
    reader = GuardedReader("phase7", set(), load_split())
    calib = []
    for t in toys():
        names = sorted(p.name for p in (MAD_SIM / t / "train" / "good").iterdir())
        for i in np.random.default_rng(7).choice(len(names), 5, replace=False):
            calib.append(X.to_unit(reader.image(MAD_SIM / t / "train" / "good" / names[i])))
    X.quantize(base16, X.EXPORT / FILES["deployed"], calib, np.float16)
    X.quantize(X.EXPORT / FILES["float"], X.EXPORT / FILES["int8_bank32"], calib, np.float32)
    base16.unlink()
    for t in toys():
        check_frozen(t)
        X.save_bank(frozen_bank(t).numpy(), X.EXPORT / BANK.format(toy=t))
    OUT.mkdir(parents=True, exist_ok=True)
    write_manifest()
    files = list(X.EXPORT.iterdir())
    reader.save_log(OUT / "access_export.csv.gz")
    print(f"Exported {len(files)} files; quantiser calibrated on {len(calib)} good training images")


def write_manifest() -> None:
    files = sorted(p for p in X.EXPORT.iterdir() if p.is_file())
    manifest = {p.name: {"sha256": X.sha256(p), "mb": p.stat().st_size / 1e6} for p in files}
    (OUT / "export_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")


def stage_banks32() -> None:
    for t in toys():
        check_frozen(t)
        bank32(t).astype("<f4").tofile(X.EXPORT / BANK32.format(toy=t))
    write_manifest()
    print("Wrote 20 float32 bank files")


def stage_float_check() -> None:
    torch.set_num_threads(1)
    split = load_split()
    reader = GuardedReader("phase7", {"calibration"}, split)
    bb = Fe.Backbone()
    sess = {v: X.session(X.EXPORT / f) for v, f in FILES.items()}
    rows, banks = [], {}
    for toy, folder, n in sorted(fixed_sample(split)):
        if toy not in banks:
            banks = {toy: {v: bank_for(v, toy) for v in FILES}}
        x = image_of(reader, toy, folder, n)
        feats = Fe.embed(bb, ((x - torch.tensor(Fe.IMAGENET_MEAN)[:, None, None]) / torch.tensor(Fe.IMAGENET_STD)[:, None, None])[None])
        ref = P.nearest_distance(feats[0], torch.from_numpy(banks[toy]["float"])).numpy()
        r = {"toy": toy, "folder": folder, "number": n, "pytorch_score": float(ref.max())}
        for v in FILES:
            patch, score = X.run(sess[v], x, banks[toy][v])
            r[f"{v}_score"] = score
            r[f"{v}_max_patch_diff_vs_pytorch"] = float(np.abs(patch - ref).max())
        rows.append(r)
    worst = max(r["float_max_patch_diff_vs_pytorch"] for r in rows)
    out = {"n_images": len(rows), "tolerance": 1e-3, "worst_float_patch_diff": worst, "passes": worst <= 1e-3, "rows": rows}
    (OUT / "float_check.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    reader.save_log(OUT / "access_float_check.csv.gz")
    print(f"ONNX float vs PyTorch on 50 images: worst patch diff {worst:.2e} (tolerance 1e-3: {'pass' if out['passes'] else 'FAIL'})")


def stage_evaluate(toy_list) -> None:
    torch.set_num_threads(1)
    split = load_split()
    reader = GuardedReader("phase7", {"calibration"}, split)
    sess = {v: X.session(X.EXPORT / f) for v, f in FILES.items()}
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for toy in toy_list:
        items = [i for i in calibration_items(split) if i[0] == toy]
        banks = {v: bank_for(v, toy) for v in FILES}
        t0 = time.process_time()
        res = {v: [] for v in FILES}
        for _, folder, n in items:
            x = image_of(reader, toy, folder, n)
            for v in FILES:
                res[v].append(X.run(sess[v], x, banks[v])[1])
        for v in FILES:
            with open(OUT / "scores" / f"{v}_{toy}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["folder", "number", "label", "score"])
                for (_, folder, n), s in zip(items, res[v]):
                    w.writerow([folder, n, int(folder != "good"), repr(float(s))])
        print(f"evaluate {toy:12s} {len(items)} images  cpu {time.process_time() - t0:.0f}s", flush=True)
    reader.save_log(OUT / f"access_evaluate_{toy_list[0]}.csv.gz")


def time_variant(fn, n_warm=5, n_runs=100) -> dict:
    for _ in range(n_warm):
        fn()
    wall, cpu = [], []
    for _ in range(n_runs):
        w0, c0 = time.perf_counter(), time.process_time()
        fn()
        wall.append(time.perf_counter() - w0)
        cpu.append(time.process_time() - c0)
    return {"median_ms": 1000 * float(np.median(wall)), "p95_ms": 1000 * float(np.percentile(wall, 95)),
            "cpu_median_ms": 1000 * float(np.median(cpu)), "runs": n_runs}


def timings() -> dict:
    """Shared by this runner and scripts/time_phase7.py."""
    torch.set_num_threads(1)
    split = load_split()
    reader = GuardedReader("phase7", {"calibration"}, split)
    toy, folder, n = fixed_sample(split)[0]
    x = image_of(reader, toy, folder, n)
    xn = ((x - torch.tensor(Fe.IMAGENET_MEAN)[:, None, None]) / torch.tensor(Fe.IMAGENET_STD)[:, None, None])[None]
    bb = Fe.Backbone()
    bank32 = frozen_bank(toy)
    out = {"image": f"{toy}/{folder}/{n}", "bank_rows": len(bank32)}
    with torch.no_grad():
        out["pytorch"] = time_variant(lambda: P.nearest_distance(Fe.embed(bb, xn)[0], bank32))
        out["pytorch_network_only"] = time_variant(lambda: Fe.embed(bb, xn))
    for v, f in FILES.items():
        s = X.session(X.EXPORT / f)
        b = bank_for(v, toy)
        out[v] = time_variant(lambda: X.run(s, x, b))
        one = b[:1]
        out[f"{v}_network_only"] = time_variant(lambda: X.run(s, x, one))
    return out


def power_source() -> str:
    """'mains' or 'battery' on Windows (Win32_Battery.BatteryStatus 2 = on AC); 'unknown' elsewhere."""
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return {"2": "mains"}.get(out, "battery" if out else "unknown")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def stage_timing() -> None:
    before = power_source()
    t = timings()
    t["power"] = {"before": before, "after": power_source(),
                  "note": "The addendum asks for timings plugged in; if 'battery', this is a recorded deviation (the author chose to time on battery)."}
    (OUT / "timing.json").write_text(json.dumps(t, indent=1) + "\n", newline="\n")
    for k, v in t.items():
        if isinstance(v, dict) and "median_ms" in v:
            print(f"{k:28s} median {v['median_ms']:7.1f} ms  p95 {v['p95_ms']:7.1f} ms  cpu {v['cpu_median_ms']:7.1f} ms")


def scores_of(variant: str):
    norm = {t: json.loads(Path(f"results/phase5/norm/{t}.json").read_text()) for t in toys()}
    rows = []
    for t in toys():
        with open(OUT / "scores" / f"{variant}_{t}.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = float(r["score"])
                rows.append((t, r["folder"], int(r["number"]), r["label"] == "1", s, (s - norm[t]["mean"]) / norm[t]["sd"]))
    return rows


def stage_summary() -> None:
    th = json.loads(Path("results/phase5/thresholds.json").read_text())
    manifest = json.loads((OUT / "export_manifest.json").read_text())
    fc = json.loads((OUT / "float_check.json").read_text())
    timing = json.loads((OUT / "timing.json").read_text())
    per = {}
    for v in FILES:
        rows = scores_of(v)
        z = np.array([r[5] for r in rows])
        per[v] = {"rows": rows, "decisions": D.decide(z, th["t_low"], th["t_high"]),
                  "per_toy_auroc": {t: S.auroc([r[3] for r in rows if r[0] == t], [r[4] for r in rows if r[0] == t]) for t in toys()}}
        per[v]["primary"] = 100 * float(np.mean(list(per[v]["per_toy_auroc"].values())))
        lab = np.array([r[3] for r in rows])
        per[v]["pooled_z_auroc"] = 100 * S.auroc(lab, z)
        per[v]["shares"] = D.band_shares(z[~lab], z[lab], th["t_low"], th["t_high"])
    ref = per["float"]
    comp = {}
    bank16_effect = int((per["deployed"]["decisions"] != per["int8_bank32"]["decisions"]).sum())
    for v in ("int8_bank32", "deployed"):
        changed = int((per[v]["decisions"] != ref["decisions"]).sum())
        comp[v] = {"decisions_changed": changed, "n": len(ref["decisions"]), "share_changed": changed / len(ref["decisions"]),
                   "primary_drop_points": ref["primary"] - per[v]["primary"],
                   "max_abs_score_diff": float(max(abs(a[4] - b[4]) for a, b in zip(per[v]["rows"], ref["rows"]))),
                   "passes_rule": changed / len(ref["decisions"]) <= 0.01 and ref["primary"] - per[v]["primary"] <= 0.5}
    p3 = json.loads(Path("results/phase3/per_toy.json").read_text())
    ranked = sorted(p3, key=lambda t: (-p3[t]["B1"]["image_auroc"], t))
    demo = [ranked[0], ranked[9], ranked[-1]]
    ships = "deployed" if comp["deployed"]["passes_rule"] else "float"
    demo_files = [FILES[ships]] + [(BANK if ships == "deployed" else BANK32).format(toy=t) for t in demo]
    out = {"addendum": "prereg/phase7_addendum.json", "n_calibration_images": len(ref["decisions"]),
           "float_check": {k: fc[k] for k in ("n_images", "tolerance", "worst_float_patch_diff", "passes")},
           "metrics": {v: {"primary_mean_per_toy_auroc": per[v]["primary"], "pooled_z_auroc": per[v]["pooled_z_auroc"],
                           "shares": per[v]["shares"],
                           "decision_counts": {d: int((per[v]["decisions"] == d).sum()) for d in ("accept", "review", "reject")}}
                       for v in FILES},
           "comparison_vs_float": comp, "ships": ships,
           "decisions_changed_by_float16_bank_alone": bank16_effect,
           "files": manifest, "timing": timing,
           "demo": {"toys": demo, "rule": "best, 10th of 20 and worst Phase 3 selection B1 image AUROC",
                    "selection_auroc": {t: p3[t]["B1"]["image_auroc"] for t in demo},
                    "files": demo_files, "total_mb": sum(manifest[f]["mb"] for f in demo_files)}}
    SPEED.write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps({k: out[k] for k in ("float_check", "comparison_vs_float", "ships", "demo")}, indent=1))
    print({v: round(m["primary_mean_per_toy_auroc"], 2) for v, m in out["metrics"].items()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["export", "banks32", "float_check", "evaluate", "timing", "summary"])
    ap.add_argument("--toys", nargs="*")
    args = ap.parse_args(argv)
    if not committed("prereg/phase7_addendum.json"):
        sys.exit("commit prereg/phase7_addendum.json first")
    if args.stage == "export":
        stage_export()
    elif args.stage == "banks32":
        stage_banks32()
    elif args.stage == "float_check":
        stage_float_check()
    elif args.stage == "evaluate":
        stage_evaluate(args.toys or toys())
    elif args.stage == "timing":
        stage_timing()
    else:
        stage_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
