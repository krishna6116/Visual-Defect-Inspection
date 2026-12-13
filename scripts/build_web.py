"""Phase 8: generate web/results.json and web/samples/ from the results files (prereg/phase8_plan.json).

Run:  python -m scripts.build_web [--model-base URL]   (needs data/ for the sample images)
      python -m scripts.build_web --check               (exit 1 if web/results.json is out of date; no data needed)
No number is typed into the page: every displayed value is computed here from a results file, with its source.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WEB = Path("web")
OUT = WEB / "results.json"
DEFAULT_BASE = "https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo/resolve/main/"
ORT_VERSION = "1.31.1"


def j(path: str) -> dict:
    return json.loads(Path(path).read_text())


def samples(demo: list[str]) -> list[dict]:
    split = j("prereg/split_madsim.json")["split"]
    out = []
    for toy in demo:
        for folder in sorted(split[toy]):
            nums = sorted(int(n) for n in split[toy][folder]["test"])
            k = 2 if folder == "good" else 1
            for n in sorted(np.random.default_rng(8).choice(nums, k, replace=False).tolist()):
                out.append({"toy": toy, "file": f"samples/{toy}/{folder}_{n}.png", "folder": folder, "number": n,
                            "label": "good" if folder == "good" else f"defective ({folder.lower()})"})
    return out


def headline() -> list[dict]:
    p2 = j("results/phase2/metrics.json")
    mv = sum(v["image_auroc"] for v in p2.values()) / len(p2)
    p3 = j("results/phase3/baselines.json")["summary"]["B1"]["image_auroc"]
    t5 = j("results/phase5/test_results.json")
    a5, m5, s5 = t5["a_b1_test_image_auroc"], t5["b_miss_rate"], t5["c_shares_at_mix"]
    p6 = j("results/phase6_madreal.json")
    p7 = j("results/phase7_speed.json")
    c7 = p7["comparison_vs_float"]["deployed"]
    return [
        {"label": "Image AUROC on MVTec AD (our PatchCore; the paper reports 99.0)", "value": f"{mv:.2f}",
         "source": "results/phase2/metrics.json: mean of image_auroc over 15 categories"},
        {"label": "Image AUROC on toy assemblies from many angles (MAD-Sim test split)",
         "value": f"{100 * a5['mean']:.1f} ({100 * a5['ci95'][0]:.1f} to {100 * a5['ci95'][1]:.1f})",
         "source": "results/phase5/test_results.json: a_b1_test_image_auroc"},
        {"label": "Defective parts accepted on the test split (target: at most 1%)",
         "value": f"{100 * m5['rate']:.2f}% ({m5['misses']} of {m5['n']:,})", "source": "results/phase5/test_results.json: b_miss_rate"},
        {"label": "Good parts rejected on the test split (the price of so few misses)",
         "value": f"{100 * s5['test_shares']['good_reject']:.1f}% (only {100 * s5['test_shares']['good_accept']:.1f}% accepted)",
         "source": "results/phase5/test_results.json: c_shares_at_mix.test_shares"},
        {"label": "Parts sent to a person on the test split (capacity 10%)", "value": f"{100 * s5['review_share']:.1f}%",
         "source": "results/phase5/test_results.json: c_shares_at_mix.review_share"},
        {"label": "Image AUROC on real photos (MAD-Real, opened once)",
         "value": f"{100 * p6['primary']['pooled_image_auroc']:.1f}", "source": "results/phase6_madreal.json: primary.pooled_image_auroc"},
        {"label": "Real photos rejected by the render-trained thresholds",
         "value": f"{100 * p6['primary']['shares']['good_reject']:.0f}% of good, {100 * p6['primary']['shares']['defect_reject']:.0f}% of defective",
         "source": "results/phase6_madreal.json: primary.shares"},
        {"label": "Decisions changed by the INT8 model (limit 1%)",
         "value": f"{100 * c7['share_changed']:.2f}% ({c7['decisions_changed']} of {c7['n']:,})",
         "source": "results/phase7_speed.json: comparison_vs_float.deployed"},
        {"label": "Time per image on the author's laptop (ONNX float, one thread)",
         "value": f"{p7['timing']['float']['median_ms']:.0f} ms", "source": "results/phase7_speed.json: timing.float.median_ms"},
    ]


def details(head: list[dict]) -> dict:
    """Dataset facts and the build timeline; every number is read from a results file."""
    sim = j("results/phase0/counts.json")["mad_sim"]["classes"]
    t5 = j("results/phase5/test_results.json")
    holm = j("results/phase4/selection.json")["holm"]
    views = sorted({v["train"]["good"] for v in sim.values()})
    v = {h["label"]: h["value"] for h in head}
    mv = v["Image AUROC on MVTec AD (our PatchCore; the paper reports 99.0)"]
    miss = v["Defective parts accepted on the test split (target: at most 1%)"]
    real = v["Image AUROC on real photos (MAD-Real, opened once)"]
    int8 = v["Decisions changed by the INT8 model (limit 1%)"].split(" ")[0]
    n_ideas, n_win = len(holm), sum(x["reject"] for x in holm.values())
    return {
        "dataset": {"toys": len(sim), "train_views": views[0] if len(views) == 1 else f"{views[0]}-{views[-1]}",
                    "test_good": t5["n_test_good"], "test_defective": t5["n_test_defective"]},
        "timeline": [
            {"title": "Reproduce a benchmark", "text": f"Re-implemented PatchCore and matched the published MVTec AD result ({mv} vs 99.0 image AUROC)."},
            {"title": "Rules before results", "text": "Metrics, comparisons and decision rules were committed to git before the data they apply to was opened."},
            {"title": "Robustness to viewing angle", "text": f"Tested {n_ideas} ideas for parts seen from new angles; " + (f"{n_win} beat the baseline after Holm correction." if n_win else "none beat the baseline after Holm correction, so the baseline was kept.")},
            {"title": "Trust layer", "text": f"Conformal thresholds held missed defects at {miss.split(' ')[0]} on the untouched test split, at the cost of rejecting most good parts."},
            {"title": "Real photos", "text": f"One pre-registered test on real photos: AUROC fell to {real}. The gap is reported, not tuned away."},
            {"title": "Deployment", "text": f"Exported to one ONNX graph. A 4 times smaller INT8 version was rejected by a pre-set rule ({int8} of decisions changed)."},
            {"title": "This page", "text": "The full-precision model runs in your browser; an automated Playwright check compares it with Python on fixed images."},
        ]}


def build(model_base: str) -> dict:
    p7 = j("results/phase7_speed.json")
    if p7["ships"] != "float":
        sys.exit("Phase 8 plan assumes the float model ships")
    man = p7["files"]
    th = j("results/phase5/thresholds.json")
    demo = p7["demo"]["toys"]
    # post hoc (after the Phase 8 live check): all 20 toys. The three pre-registered demo toys stay first ("featured");
    # the other 17 follow in Phase 3 selection AUROC order (the same ranking Phase 7 used to pick the three).
    p3 = j("results/phase3/per_toy.json")
    ranked = sorted(p3, key=lambda t: (-p3[t]["B1"]["image_auroc"], t))
    roles = dict(zip(demo, ["best of 20", "typical", "weakest of 20"]))
    toys = []
    for t in demo + [x for x in ranked if x not in demo]:
        nm = j(f"results/phase5/norm/{t}.json")
        bank = f"bank_{t}.f32"
        toys.append({"id": t, "name": t[2:], "bank": bank, "bank_sha256": man[bank]["sha256"], "bank_mb": round(man[bank]["mb"], 1),
                     "bank_rows": int(round(man[bank]["mb"] * 1e6 / 4096)), "mean": nm["mean"], "sd": nm["sd"],
                     "selection_auroc": round(p3[t]["B1"]["image_auroc"], 1),
                     "rank": ranked.index(t) + 1, "featured": roles.get(t)})
    p6 = j("results/phase6_madreal.json")
    return {"generated_by": "python -m scripts.build_web", "ort_version": ORT_VERSION, "model_base_url": model_base,
            "network": {"file": "inspector_fp32.onnx", "sha256": man["inspector_fp32.onnx"]["sha256"],
                        "mb": round(man["inspector_fp32.onnx"]["mb"], 1)},
            "t_low": th["t_low"], "t_high": th["t_high"], "toys": toys, "samples": samples([t["id"] for t in toys]),
            "headline": (head := headline()), **details(head),
            "hero": j("results/phase8/hero.json") if Path("results/phase8/hero.json").exists() else None,
            "note": {"real_auroc": f"{100 * p6['primary']['pooled_image_auroc']:.1f}",
                     "render_auroc": f"{100 * p6['madsim_same_toys']['pooled_image_auroc']:.1f}",
                     "int8_changed": f"{100 * p7['comparison_vs_float']['deployed']['share_changed']:.2f}%",
                     # post hoc (after the first live check): why good samples usually show Reject
                     "good_accept": f"{100 * j('results/phase5/test_results.json')['c_shares_at_mix']['test_shares']['good_accept']:.1f}%",
                     "good_reject": f"{100 * j('results/phase5/test_results.json')['c_shares_at_mix']['test_shares']['good_reject']:.1f}%"},
            "heatmap": {"sigma": 4, "truncate": 4.0, "grid": 28, "size": 224,
                        # colours only: transparent at the accept threshold, fully red one band width above the reject threshold
                        "display_low_z": th["t_low"], "display_high_z": 2 * th["t_high"] - th["t_low"]}}


def write_samples(spec: dict) -> None:
    from PIL import Image
    from torchvision import transforms

    from vdi.data import MAD_SIM, GuardedReader, load_split
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    reader = GuardedReader("phase8", {"test"}, load_split())
    for s in spec["samples"]:
        out = WEB / s["file"]
        out.parent.mkdir(parents=True, exist_ok=True)
        im = crop(reader.image(MAD_SIM / s["toy"] / "test" / s["folder"] / f"{s['number']}.png").convert("RGB"))
        assert isinstance(im, Image.Image) and im.size == (224, 224)
        im.save(out, optimize=False, pnginfo=None)
    reader.save_log(Path("results/phase8/access_samples.csv.gz"))
    write_hero(spec)


HERO = {"toy": "08Sabertooth", "file": "samples/08Sabertooth/Missing_92.png"}


def write_hero(spec: dict) -> None:
    """web/hero.png: one sample with its heatmap, scored offline by the same ONNX file and coloured as app.js does."""
    import torch
    from PIL import Image

    from vdi import export as X
    from vdi import patchcore as P
    toy = next(t for t in spec["toys"] if t["id"] == HERO["toy"])
    im = np.asarray(Image.open(WEB / HERO["file"]).convert("RGB"), dtype=np.float32) / 255
    bank = np.fromfile(X.EXPORT / toy["bank"], dtype="<f4").reshape(-1, 1024)
    patch, score = X.run(X.session(X.EXPORT / spec["network"]["file"]), torch.from_numpy(im.transpose(2, 0, 1).copy()), bank)
    z = (score - toy["mean"]) / toy["sd"]
    dec = "accept" if z < spec["t_low"] else "review" if z < spec["t_high"] else "reject"
    Path("results/phase8/hero.json").write_text(json.dumps({**HERO, "score": score, "z": z, "decision": dec}, indent=1) + "\n")
    heat = P.heatmap(torch.from_numpy(patch.reshape(1, -1)))[0]
    h = spec["heatmap"]
    lo, hi = toy["mean"] + h["display_low_z"] * toy["sd"], toy["mean"] + h["display_high_z"] * toy["sd"]
    a = np.round(170 * np.clip((heat - lo) / (hi - lo), 0, 1))[..., None] / 255
    out = (im * 255) * (1 - a) + np.array([230, 30, 30]) * a
    Image.fromarray(np.round(out).astype(np.uint8)).resize((448, 448), Image.LANCZOS).save(WEB / "hero.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-base", default=DEFAULT_BASE)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        cur = json.loads(OUT.read_text())
        ok = cur == build(cur["model_base_url"])
        print("web/results.json is up to date." if ok else "web/results.json is out of date: run python -m scripts.build_web")
        return 0 if ok else 1
    spec = build(args.model_base)
    write_samples(spec)
    OUT.write_text(json.dumps(spec, indent=1) + "\n", newline="\n")
    print(f"Wrote {OUT} and {len(spec['samples'])} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
