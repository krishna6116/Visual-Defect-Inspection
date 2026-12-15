"""Phase 8 verification (prereg/phase8_plan.json, checks).

Run:  python -m scripts.verify_phase8                 (everything: data, network, live page in Playwright)
      python -m scripts.verify_phase8 --url URL       (another page address, e.g. a local server)
      python -m scripts.verify_phase8 --no-browser    (skip the Playwright run; re-check the saved evidence)
      python -m scripts.verify_phase8 --no-data       (CI: no data, no network, no browser)

Second routes (does not import scripts.build_web):
* every displayed number re-formatted here from the results files, and compared with web/results.json and with the
  text the live page actually shows
* the sample choice and the five fixed images re-drawn from the split with numpy's generator
* the published model files: hashes of the local exports, and Hugging Face's own SHA-256 headers for the hosted copies
* page vs Python: Python onnxruntime on the same PNGs; heatmaps by vdi.patchcore.heatmap (torch + scipy)
The browser is driven by scripts/browser_phase8.py in the separate Playwright environment (.venv-pw).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from scripts import verify_phase1 as V1
from scripts import verify_phase5 as V5

ROOT = V1.ROOT
RES = os.path.join(ROOT, "results", "phase8")
EVIDENCE = os.path.join(RES, "page_vs_python.json")
RUN = os.path.join(RES, "browser_run.json")
RAW = os.path.join(ROOT, "data", "phase8_browser_raw.json")  # full browser output incl. heatmaps (git-ignored)
SHOTS = os.path.join(ROOT, "docs", "figures", "phase8")
PW = os.path.join(ROOT, ".venv-pw", "Scripts", "python.exe")
TOL = 1e-3
results: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def j(*parts):
    return json.load(open(os.path.join(ROOT, *parts), encoding="utf-8"))


def expected_display() -> dict:
    """The page's numbers, formatted again from the results files (independent of scripts/build_web.py)."""
    p2 = j("results", "phase2", "metrics.json")
    t5 = j("results", "phase5", "test_results.json")
    p6 = j("results", "phase6_madreal.json")
    p7 = j("results", "phase7_speed.json")
    a, m, c = t5["a_b1_test_image_auroc"], t5["b_miss_rate"], t5["c_shares_at_mix"]
    d7 = p7["comparison_vs_float"]["deployed"]
    sh = p6["primary"]["shares"]
    values = [
        "%.2f" % (sum(x["image_auroc"] for x in p2.values()) / len(p2)),
        "%.1f (%.1f to %.1f)" % (100 * a["mean"], 100 * a["ci95"][0], 100 * a["ci95"][1]),
        "%.2f%% (%d of %s)" % (100 * m["rate"], m["misses"], format(m["n"], ",")),
        "%.1f%% (only %.1f%% accepted)" % (100 * c["test_shares"]["good_reject"], 100 * c["test_shares"]["good_accept"]),
        "%.1f%%" % (100 * c["review_share"]),
        "%.1f" % (100 * p6["primary"]["pooled_image_auroc"]),
        "%.0f%% of good, %.0f%% of defective" % (100 * sh["good_reject"], 100 * sh["defect_reject"]),
        "%.2f%% (%d of %s)" % (100 * d7["share_changed"], d7["decisions_changed"], format(d7["n"], ",")),
        "%.0f ms" % p7["timing"]["float"]["median_ms"],
    ]
    th = j("results", "phase5", "thresholds.json")
    sim = j("results", "phase0", "counts.json")["mad_sim"]["classes"]
    holm = j("results", "phase4", "selection.json")["holm"]
    return {"values": values, "dataset": {"toys": len(sim), "train_views": min(v["train"]["good"] for v in sim.values()),
                                          "test_good": t5["n_test_good"], "test_defective": t5["n_test_defective"]},
            "timeline_must_contain": [values[0], "%.2f%%" % (100 * m["rate"]), "%.1f" % (100 * p6["primary"]["pooled_image_auroc"]),
                                      "%.2f%%" % (100 * d7["share_changed"]), "Tested %d ideas" % len(holm),
                                      "none beat" if not any(x["reject"] for x in holm.values()) else "beat the baseline"], "real": "%.1f" % (100 * p6["primary"]["pooled_image_auroc"]),
            "render": "%.1f" % (100 * p6["madsim_same_toys"]["pooled_image_auroc"]),
            "int8": "%.2f%%" % (100 * d7["share_changed"]),
            "good_accept": "%.1f%%" % (100 * c["test_shares"]["good_accept"]), "good_reject": "%.1f%%" % (100 * c["test_shares"]["good_reject"]), "t_low": th["t_low"], "t_high": th["t_high"],
            "demo": p7["demo"]["toys"], "all_toys": all_toys(p7["demo"]["toys"]), "total_mb": "%.1f" % p7["demo"]["total_mb"], "files": p7["files"]}


def all_toys(demo) -> list[str]:
    """Post hoc: page order = the three pre-registered demo toys, then the rest by Phase 3 selection AUROC (re-ranked here)."""
    p3 = j("results", "phase3", "per_toy.json")
    ranked = sorted(p3, key=lambda t: (-p3[t]["B1"]["image_auroc"], t))
    return demo + [t for t in ranked if t not in demo]


def per_toy_pick(files, demo) -> list[str]:
    """Post hoc: two samples per added toy, one good and one defective.

    First version: default_rng(12) over the toy's five sorted samples. A fresh generator per toy gives the same position every
    time, and that position is always a good part, so a defective sample (default_rng([12, toy position])) was added in Phase 9."""
    out = []
    for i, toy in enumerate(dict.fromkeys(f.split("/")[1] for f in files)):
        if toy in demo:
            continue
        own = sorted(f for f in files if f.split("/")[1] == toy)
        out.append(own[int(np.random.default_rng(12).choice(len(own)))])
        bad = [f for f in own if "/good_" not in f]
        out.append(bad[int(np.random.default_rng([12, i]).choice(len(bad)))])
    return out


def sample_choice(demo) -> list[str]:
    split = json.load(open(V1.SPLIT, encoding="utf-8"))["split"]
    out = []
    for toy in demo:
        for folder in sorted(split[toy]):
            nums = sorted(int(n) for n in split[toy][folder]["test"])
            pick = np.random.default_rng(8).choice(nums, 2 if folder == "good" else 1, replace=False)
            out += [f"samples/{toy}/{folder}_{n}.png" for n in sorted(int(x) for x in pick)]
    return out


def fixed_five(files) -> list[str]:
    order = sorted(files, key=lambda f: (f.split("/")[1], f.split("/")[2]))
    return [order[i] for i in np.random.default_rng(5).choice(len(order), 5, replace=False)]


def decide(z, lo, hi):
    return "accept" if z < lo else "review" if z < hi else "reject"


def python_scores(files, cfg) -> dict:
    import torch
    from PIL import Image

    from vdi import export as X
    from vdi import patchcore as P
    sess = X.session(X.EXPORT / "inspector_fp32.onnx")
    banks, out = {}, {}
    for f in files:
        toy = f.split("/")[1]
        if toy not in banks:
            banks[toy] = np.fromfile(X.EXPORT / f"bank_{toy}.f32", dtype="<f4").reshape(-1, 1024)
        im = np.asarray(Image.open(os.path.join(ROOT, "web", f)).convert("RGB"), dtype=np.float32) / 255
        patch, score = X.run(sess, torch.from_numpy(im.transpose(2, 0, 1).copy()), banks[toy])
        t = next(x for x in cfg["toys"] if x["id"] == toy)
        z = (score - t["mean"]) / t["sd"]
        out[f] = {"score": score, "z": z, "decision": decide(z, cfg["t_low"], cfg["t_high"]), "patch": patch.reshape(-1),
                  "heat": P.heatmap(torch.from_numpy(patch.reshape(1, -1)))[0].reshape(-1)}
    return out


def browser_run(url, fixed, samples, cfg, per_toy=()) -> dict:
    """Copy the 15 full-size originals (test split, logged), then drive the page in the Playwright environment."""
    from vdi.data import MAD_SIM, GuardedReader, load_split
    tmp = tempfile.mkdtemp(prefix="vdi_phase8_")
    reader = GuardedReader("phase8", {"test"}, load_split())
    uploads = []
    for f in samples:
        toy, name = f.split("/")[1], f.split("/")[2]
        folder, num = name[:-4].rsplit("_", 1)
        dst = os.path.join(tmp, f"{toy}_{folder}_{num}.png")
        open(dst, "wb").write(reader.raw_bytes(MAD_SIM / toy / "test" / folder / f"{num}.png"))
        uploads.append({"toy": toy, "file": f, "path": dst})
    reader.save_log(Path(RES) / "access_samples.csv.gz", merge=True)
    plan = os.path.join(tmp, "plan.json")
    json.dump({"fixed": fixed, "uploads": uploads, "per_toy": list(per_toy)}, open(plan, "w"))
    raw = os.path.join(tmp, "run.json")
    subprocess.run([PW, os.path.join(ROOT, "scripts", "browser_phase8.py"), "--url", url, "--plan", plan, "--out", raw,
                    "--shots", SHOTS], check=True)
    shutil.copyfile(raw, RAW)
    run = json.load(open(raw))
    shutil.rmtree(tmp, ignore_errors=True)
    return run


def compare(run, py, cfg, exp) -> dict:
    """Page vs Python for the five fixed images, uploads (descriptive), and every displayed number."""
    fixed = []
    for r in run["fixed"]:
        p = py[r["file"]]
        fixed.append({"file": r["file"], "page_score": r["score"], "python_score": p["score"], "abs_diff": abs(r["score"] - p["score"]),
                      "page_decision": r["decision"], "python_decision": p["decision"],
                      "patch_max_diff": float(np.max(np.abs(np.asarray(r["patch"]) - p["patch"]))),
                      "heatmap_max_diff": float(np.max(np.abs(np.asarray(r["heatmap"]) - p["heat"]))), "page_ms": r["ms"]})
    ups = []
    for u in run["uploads"]:
        p = py[u["file"]]
        t = next(x for x in cfg["toys"] if x["id"] == u["toy"])
        ups.append({"file": u["file"], "page_upload_score": u["score"], "python_png_score": p["score"],
                    "abs_diff": abs(u["score"] - p["score"]), "abs_diff_z": abs(u["score"] - p["score"]) / t["sd"],
                    "same_decision": u["decision"] == p["decision"]})
    per = []
    for r in run.get("per_toy", []):
        p = py[r["file"]]
        per.append({"file": r["file"], "page_score": r["score"], "python_score": p["score"], "abs_diff": abs(r["score"] - p["score"]),
                    "page_decision": r["decision"], "python_decision": p["decision"],
                    "heatmap_max_diff": float(np.max(np.abs(np.asarray(r["heatmap"]) - p["heat"])))})
    d = run["displayed"]
    ranked = sorted(cfg["toys"], key=lambda t: t["rank"])
    want_rows = [[h["label"], v] for h, v in zip(cfg["headline"], exp["values"])]
    shown = {"headline_rows_equal": d["headline"] == want_rows,
             "note_has_numbers": all(any(s in n for n in d["note"]) for s in (exp["real"], exp["render"], exp["int8"], exp["good_accept"], exp["good_reject"])),
             "rule_has_thresholds": f"{exp['t_low']:.3f}" in d["rule"] and f"{exp['t_high']:.3f}" in d["rule"],
             "download_note_has_sizes": all(s in d["download_note"] for s in (f"{cfg['network']['mb']} MB", f"{cfg['toys'][0]['bank_mb']} MB")),
             "toys_listed": [v for v, _ in d["toys"]] == exp["demo"],
             "all_toys_listed": [v for v, _ in d["all_toys"]] == [t["id"] for t in ranked]
                                and all(f"AUROC {t['selection_auroc']}" in txt for t, (_, txt) in zip(ranked, d["all_toys"])),
             "timeline_equal": d["timeline"] == [[t["title"], t["text"]] for t in cfg["timeline"]],
             "dataset_facts": d["dataset"][:2] == [str(exp["dataset"]["toys"]), str(exp["dataset"]["train_views"])]
                              and format(exp["dataset"]["test_good"], ",") in d["dataset"][2] and format(exp["dataset"]["test_defective"], ",") in d["dataset"][2],
             "hero_chip_z": f"{cfg['hero']['z']:.2f}" in d["hero_chip"] and abs(cfg["hero"]["score"] - py[cfg["hero"]["file"]]["score"]) < 1e-9}
    return {"url": run["url"], "browser": run["browser"], "run_started": run["started"], "run_finished": run["finished"],
            "tolerance": TOL, "fixed": fixed, "per_toy": per, "uploads": ups, "displayed": shown,
            "desktop": run["desktop"], "mobile": run["mobile"], "throttled": run["throttled"]}


def check_evidence(ev, fixed):
    f = ev["fixed"]
    check("Q8 page vs Python ONNX: image score within 1e-3 and the same decision on the five fixed images",
          sorted(x["file"] for x in f) == sorted(fixed) and all(x["abs_diff"] <= TOL and x["page_decision"] == x["python_decision"] for x in f) and len(f) == 5,
          f"worst {max(x['abs_diff'] for x in f):.1e}; decisions " + ", ".join(x["page_decision"] for x in f))
    check("Q9 page heatmap vs vdi.patchcore.heatmap within 1e-3", all(x["heatmap_max_diff"] <= TOL for x in f),
          f"worst {max(x['heatmap_max_diff'] for x in f):.1e} (patch scores {max(x['patch_max_diff'] for x in f):.1e})")
    sh = ev["displayed"]
    check("Q10 every number the live page shows equals the results files", all(sh.values()), ", ".join(k for k, v in sh.items() if not v) or "headline, note, rule, sizes, toys")
    if "per_toy" in ev:
        p = ev["per_toy"]
        check("Q12 (post hoc) one good and one defective image of each of the 17 added toys: page vs Python within 1e-3, same decision, heatmap within 1e-3",
              len(p) == 34 and len({x["file"].split("/")[1] for x in p}) == 17 and sum("/good_" in x["file"] for x in p) == 17 and all(x["abs_diff"] <= TOL and x["page_decision"] == x["python_decision"] and x["heatmap_max_diff"] <= TOL for x in p),
              f"{len(p)} images; worst score {max(x['abs_diff'] for x in p):.1e}, heatmap {max(x['heatmap_max_diff'] for x in p):.1e}; decisions "
              + ", ".join(f"{k} {sum(x['page_decision'] == k for x in p)}" for k in ("accept", "review", "reject")))
    m, t = ev["mobile"], ev["throttled"]
    shots = all(os.path.exists(os.path.join(SHOTS, s)) for s in ("desktop_full.png", "mobile_top.png", "mobile_result.png"))
    check("Q11 phone-sized run and throttled run recorded (screenshots, load times)",
          shots and not m["horizontal_scroll"] and m["decision"] in ("accept", "review", "reject") and t["first_model_load_s"] > 0
          and not ev["desktop"]["console_errors"],
          f"phone load {m['load_s']:.0f} s; {t['network']}: " + (f"page {t['page_ready_s']:.1f} s, first model {t['first_model_load_s']:.0f} s, "
          if "page_ready_s" in t else "") + f"attempts: {'; '.join(t['attempts'])}")
    u = ev["uploads"]
    print(f"INFO  uploads resized in the browser vs Pillow PNG ({len(u)} images): score difference median "
          f"{np.median([x['abs_diff_z'] for x in u]):.2f} z, max {max(x['abs_diff_z'] for x in u):.2f} z; "
          f"same decision {sum(x['same_decision'] for x in u)}/{len(u)} (descriptive, no pass mark)")


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"Origin": "https://example.github.io", "User-Agent": "vdi-verify"})

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    try:
        r = urllib.request.build_opener(NoRedirect).open(req, timeout=60)
    except urllib.error.HTTPError as e:
        r = e
    return r.status if hasattr(r, "status") else r.code, {k.lower(): v for k, v in r.headers.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--url", default=None)
    ap.add_argument("--reuse-raw", action="store_true", help="compare the last saved browser run instead of driving the page again")
    args = ap.parse_args(argv)
    cfg = j("web", "results.json")
    exp = expected_display()
    url = args.url or open(os.path.join(ROOT, "docs", "app_url.txt")).read().strip()

    # Q1 plan before page code
    p, w = V5.first_commit("prereg/phase8_plan.json"), V5.first_commit("web/app.js")
    check("Q1 the Phase 8 plan was committed before the page code", p is not None and w is not None and p != w and V5.is_anc(p, w), "plan -> page")

    # Q2 displayed numbers in results.json, formatted again here
    ok = [h["value"] for h in cfg["headline"]] == exp["values"] and cfg["note"] == {"real_auroc": exp["real"], "render_auroc": exp["render"], "int8_changed": exp["int8"],
                                                                      "good_accept": exp["good_accept"], "good_reject": exp["good_reject"]}
    tl = " ".join(t["text"] for t in cfg["timeline"])
    ok = ok and cfg["dataset"] == exp["dataset"] and all(x in tl for x in exp["timeline_must_contain"])
    check("Q2 web/results.json numbers equal the results files (formatted again here; incl. dataset facts and timeline)", ok, " | ".join(exp["values"]))

    # Q3 model description: hashes, sizes, scale, thresholds, runtime pin
    man = exp["files"]
    p3 = j("results", "phase3", "per_toy.json")
    ok = (cfg["network"]["sha256"] == man["inspector_fp32.onnx"]["sha256"] and [t["id"] for t in cfg["toys"]] == exp["all_toys"]
          and [t["id"] for t in cfg["toys"] if t["featured"]] == exp["demo"]
          and all(t["selection_auroc"] == round(p3[t["id"]]["B1"]["image_auroc"], 1) and t["rank"] == 1 + sorted(p3, key=lambda x: (-p3[x]["B1"]["image_auroc"], x)).index(t["id"]) for t in cfg["toys"])
          and all(t["bank_sha256"] == man[t["bank"]]["sha256"] and t["bank"] == f"bank_{t['id']}.f32" and t["bank_rows"] * 4096 == round(man[t["bank"]]["mb"] * 1e6)
                  and (t["mean"], t["sd"]) == tuple(j("results", "phase5", "norm", f"{t['id']}.json")[k] for k in ("mean", "sd")) for t in cfg["toys"])
          and (cfg["t_low"], cfg["t_high"]) == (exp["t_low"], exp["t_high"]) and cfg["ort_version"] == "1.31.1"
          and "onnxruntime-web@${state.cfg.ort_version}" in open(os.path.join(ROOT, "web", "app.js"), encoding="utf-8").read())
    check("Q3 page model = Phase 7 float network + float32 banks of all 20 toys, 3 featured (hashes, scale, thresholds, ORT 1.31.1)", ok,
          f"{cfg['network']['file']} + {len(cfg['toys'])} banks")

    # Q4 sample choice
    samples = sample_choice(exp["all_toys"])
    featured = sample_choice(exp["demo"])
    ok = [s["file"] for s in cfg["samples"]] == samples and all(os.path.exists(os.path.join(ROOT, "web", s)) for s in samples)
    detail = f"{len(samples)} samples"
    if ok and not args.no_data:
        from PIL import Image
        from torchvision import transforms

        from vdi.data import MAD_SIM
        crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
        for s in cfg["samples"]:
            a = np.asarray(Image.open(os.path.join(ROOT, "web", s["file"])).convert("RGB"))
            b = np.asarray(crop(Image.open(MAD_SIM / s["toy"] / "test" / s["folder"] / f"{s['number']}.png").convert("RGB")))
            ok &= a.shape == (224, 224, 3) and np.array_equal(a, b)
        detail += ", pixels equal a fresh Resize(256) + CenterCrop(224)"
    check("Q4 sample images re-drawn (default_rng(8), test split)", ok, detail)

    fixed = fixed_five(featured)  # pre-registered: drawn from the three demo toys' samples only, unchanged
    per_toy = per_toy_pick(samples, exp["demo"])
    print("INFO  five fixed images: " + ", ".join(f.split("/", 1)[1] for f in fixed))

    if not args.no_data:
        # Q5 local exports
        bad = [f for f in [cfg["network"]["file"]] + [t["bank"] for t in cfg["toys"]]
               if hashlib.sha256(open(os.path.join(ROOT, "data", "export", f), "rb").read()).hexdigest() != man[f]["sha256"]]
        check("Q5 local model files hash to the Phase 7 manifest", not bad, ", ".join(bad) or f"{1 + len(cfg['toys'])} files")

        # Q6 hosted copies and the live page
        rows, base = [], cfg["model_base_url"]
        for f, sha in [(cfg["network"]["file"], cfg["network"]["sha256"])] + [(t["bank"], t["bank_sha256"]) for t in cfg["toys"]]:
            code, h = head(base + f)
            rows.append(h.get("x-linked-etag", "").strip('"') == sha and "access-control-allow-origin" in h and code in (200, 302))
        check("Q6 Hugging Face copies: SHA-256 headers match, cross-site downloads allowed", all(rows), f"{sum(rows)}/{len(rows)} files")
        live = urllib.request.urlopen(urllib.request.Request(url + "results.json?v=" + str(int(time.time())), headers={"User-Agent": "vdi-verify", "Cache-Control": "no-cache"}), timeout=60).read()
        check("Q7 the live page serves the committed web/results.json", json.loads(live) == cfg, url)

        if not args.no_browser:
            run = json.load(open(RAW)) if args.reuse_raw else browser_run(url, fixed, featured, cfg, per_toy)
            py = python_scores(featured + per_toy, cfg)
            ev = compare(run, py, cfg, exp)
            os.makedirs(RES, exist_ok=True)
            json.dump(ev, open(EVIDENCE, "w", encoding="utf-8"), indent=1)
            slim = {k: v for k, v in run.items() if k not in ("fixed",)}
            slim["fixed"] = [{k: v for k, v in r.items() if k not in ("patch", "heatmap")} for r in run["fixed"]]
            json.dump(slim, open(RUN, "w", encoding="utf-8"), indent=1)

    if os.path.exists(EVIDENCE):
        check_evidence(json.load(open(EVIDENCE, encoding="utf-8")), fixed)
    else:
        check("Q8-Q11 browser evidence exists", False, "run without --no-browser first")

    n = sum(ok for _, ok, _ in results)
    print(f"\n{n}/{len(results)} checks passed")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
