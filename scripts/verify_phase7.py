"""Phase 7 verification (prereg/phase7_addendum.json verification_plan).

Run:  python -m scripts.verify_phase7            (all checks; needs data/ and data/export/)
      python -m scripts.verify_phase7 --no-data  (CI)

Second routes (does not import vdi.stats or vdi.decide):
* per-toy AUROC by Phase 2's rank formula; decisions from the committed thresholds by comparison; changed share by counting
* z from raw scores and the Phase 5 held-out statistics; the rule outcome and the shipped model re-derived
* demo toys re-ranked from results/phase3/per_toy.json; total size re-added from the manifest
* the quantiser's read log contains training images only
* with data: re-hash every exported file; rerun PyTorch, ONNX float and the INT8 graphs on the 50 fixed images
  (float tolerance, reproduction of the saved scores, decision agreement); re-time with scripts/time_phase7.py
"""
from __future__ import annotations

import argparse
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
from scripts import verify_phase5 as V5

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase7")
results: list[tuple[str, bool, str]] = []
VARIANTS = ("float", "int8_bank32", "deployed")


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def load(variant):
    th = json.load(open(os.path.join(ROOT, "results", "phase5", "thresholds.json"), encoding="utf-8"))
    ns = V5.norm_stats()
    rows = []
    for t in V5.toys():
        with open(os.path.join(RES, "scores", f"{variant}_{t}.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s = float(r["score"])
                z = (s - ns[t][0]) / ns[t][1]
                d = "accept" if z < th["t_low"] else ("review" if z < th["t_high"] else "reject")
                rows.append({"toy": t, "folder": r["folder"], "number": int(r["number"]), "label": r["label"] == "1", "score": s, "z": z, "d": d})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    sp = json.load(open(os.path.join(ROOT, "results", "phase7_speed.json"), encoding="utf-8"))

    # Q1 commit order
    a, r = V5.first_commit("prereg/phase7_addendum.json"), V5.first_commit("results/phase7_speed.json")
    ok = a is not None and (r is None or (a != r and V5.is_anc(a, r)))
    check("Q1 the Phase 7 addendum was committed before the results", ok, "results not committed yet" if r is None else "addendum -> results")

    # Q2 metrics, decisions and the rule from the saved scores
    data = {v: load(v) for v in VARIANTS}
    worst, info = 0.0, []
    prim = {}
    for v in VARIANTS:
        per = []
        for t in V5.toys():
            rows = [x for x in data[v] if x["toy"] == t]
            per.append(100 * V2.rank_auroc([x["label"] for x in rows], [x["score"] for x in rows]))
        prim[v] = sum(per) / len(per)
        worst = max(worst, abs(prim[v] - sp["metrics"][v]["primary_mean_per_toy_auroc"]))
        counts = {d: sum(x["d"] == d for x in data[v]) for d in ("accept", "review", "reject")}
        worst = max(worst, max(abs(counts[d] - sp["metrics"][v]["decision_counts"][d]) for d in counts))
    ok_rule = True
    for v in ("int8_bank32", "deployed"):
        changed = sum(x["d"] != y["d"] for x, y in zip(data[v], data["float"]))
        c = sp["comparison_vs_float"][v]
        passes = changed / len(data["float"]) <= 0.01 and prim["float"] - prim[v] <= 0.5
        ok_rule &= changed == c["decisions_changed"] and passes == c["passes_rule"] and abs((prim["float"] - prim[v]) - c["primary_drop_points"]) < 1e-9
        info.append(f"{v}: {changed}/{len(data['float'])} changed, drop {prim['float'] - prim[v]:+.2f}")
    ships = "deployed" if sp["comparison_vs_float"]["deployed"]["passes_rule"] else "float"
    check("Q2 per-toy AUROC (rank formula), decisions, changed share and the rule re-derived from the saved scores",
          worst < 1e-9 and ok_rule and ships == sp["ships"] and len(data["float"]) == sp["n_calibration_images"] == 1113,
          "; ".join(info) + f"; ships {ships}")

    # Q3 demo toys and size
    p3 = json.load(open(os.path.join(ROOT, "results", "phase3", "per_toy.json"), encoding="utf-8"))
    order = sorted(p3.items(), key=lambda kv: (-kv[1]["B1"]["image_auroc"], kv[0]))
    demo = [order[0][0], order[9][0], order[-1][0]]
    net = {"float": "inspector_fp32.onnx", "deployed": "inspector_int8.onnx"}[ships]
    files = [net] + [f"bank_{t}.{'f16' if ships == 'deployed' else 'f32'}" for t in demo]
    mb = sum(sp["files"][f]["mb"] for f in files)
    check("Q3 demo toys (best, 10th, worst selection AUROC) and their total size", demo == sp["demo"]["toys"] and abs(mb - sp["demo"]["total_mb"]) < 1e-9,
          f"{', '.join(demo)}: {mb:.1f} MB")

    # Q4 quantiser calibration read training images only
    rows = list(csv.reader(gzip.open(os.path.join(RES, "access_export.csv.gz"), "rt", encoding="utf-8")))[1:]
    split = json.load(open(V1.SPLIT, encoding="utf-8"))["split"]
    from vdi.data import mad_sim_role
    roles = {mad_sim_role(rel, split) for kind, rel in rows if kind == "mad_sim"}
    check("Q4 the INT8 quantiser was calibrated on good training images only (read log)", roles == {"train"} and len(rows) == 100, f"{len(rows)} reads, roles {sorted(roles)}")

    # Q5 float check file is consistent
    fc = json.load(open(os.path.join(RES, "float_check.json"), encoding="utf-8"))
    w = max(x["float_max_patch_diff_vs_pytorch"] for x in fc["rows"])
    check("Q5 ONNX float vs PyTorch within 1e-3 on 50 images (recorded)", len(fc["rows"]) == 50 and w == fc["worst_float_patch_diff"] and w <= 1e-3, f"worst {w:.1e}")

    # Q6 doc
    doc_path = os.path.join(ROOT, "docs", "DEPLOYMENT.md")
    doc = open(doc_path, encoding="utf-8").read() if os.path.exists(doc_path) else ""
    need = [f"{c['decisions_changed']}/{c['n']}" for c in sp["comparison_vs_float"].values()] + [f"{sp['demo']['total_mb']:.1f} MB"]
    check("Q6 docs/DEPLOYMENT.md shows the headline numbers", doc and all(s in doc for s in need), ", ".join(need))

    if not args.no_data:
        sys.path.insert(0, ROOT)
        import hashlib
        bad = []
        for name, m in sp["files"].items():
            h = hashlib.sha256(open(os.path.join(ROOT, "data", "export", name), "rb").read()).hexdigest()
            bad += [name] if h != m["sha256"] else []
        check("Q7 exported files re-hashed", not bad, f"{len(sp['files'])} files" + (f", mismatched {bad}" if bad else ""))

        import torch
        from scripts.run_phase7 import FILES, bank_for, fixed_sample, image_of
        from vdi import export as X
        from vdi import features as Fe
        from vdi import patchcore as P
        from vdi.data import GuardedReader, load_split
        torch.set_num_threads(1)
        reader = GuardedReader("verify7", {"calibration"}, load_split())
        bb = Fe.Backbone()
        sess = {v: X.session(os.path.join(ROOT, "data", "export", f)) for v, f in FILES.items()}
        saved = {v: {(x["toy"], x["folder"], x["number"]): x for x in data[v]} for v in VARIANTS}
        wf, wrep, agree, n = 0.0, 0.0, 0, 0
        banks, cur = {}, None
        for toy, folder, num in sorted(fixed_sample(load_split())):
            if toy != cur:
                banks, cur = {v: bank_for(v, toy) for v in VARIANTS}, toy
            x = image_of(reader, toy, folder, num)
            xn = (x - torch.tensor(Fe.IMAGENET_MEAN)[:, None, None]) / torch.tensor(Fe.IMAGENET_STD)[:, None, None]
            ref = P.nearest_distance(Fe.embed(bb, xn[None])[0], torch.from_numpy(banks["float"])).numpy()
            for v in VARIANTS:
                patch, s = X.run(sess[v], x, banks[v])
                if v == "float":
                    wf = max(wf, float(np.abs(patch - ref).max()))
                wrep = max(wrep, abs(s - saved[v][(toy, folder, num)]["score"]))
            agree += saved["deployed"][(toy, folder, num)]["d"] == saved["float"][(toy, folder, num)]["d"]
            n += 1
        check("Q8 rerun on the 50 fixed images: ONNX float vs PyTorch, and every graph reproduces its saved scores",
              wf <= 1e-3 and wrep < 1e-5, f"float diff {wf:.1e}, worst reproduction diff {wrep:.1e}; deployed agrees with float on {agree}/{n} decisions")

        out = subprocess.run([sys.executable, "-m", "scripts.time_phase7"], cwd=ROOT, capture_output=True, text=True)
        t = json.loads(out.stdout.strip().splitlines()[-1])
        ratios = {v: t[v]["median_ms"] / sp["timing"][v]["median_ms"] for v in VARIANTS}
        check("Q9 re-timed with the separate timing script: every median within a factor of 2 of the recorded one",
              all(0.5 <= q <= 2 for q in ratios.values()), ", ".join(f"{v} {t[v]['median_ms']:.0f} ms (x{q:.2f})" for v, q in ratios.items()))

    n_ok = sum(r[1] for r in results)
    print(f"\n{n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
