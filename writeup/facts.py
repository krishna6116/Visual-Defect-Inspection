"""Phase 9: every number the write-up publishes, read from the results files, with unit and source.

Run:  python -m writeup.facts     (prints every fact with its source)
The renderer (writeup/report_phase9.py) takes numbers only from here; scripts/verify_phase9.py recomputes them its own way.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Fact:
    text: str    # as published
    unit: str
    source: str  # file: key


def _j(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def facts() -> dict[str, Fact]:
    F: dict[str, Fact] = {}

    def put(name, text, unit, source):
        assert name not in F, name
        F[name] = Fact(str(text), unit, source)

    def ci(pair, scale=100, sign=False):
        s = "+" if sign else ""
        return f"{scale * pair[0]:{s}.1f} to {scale * pair[1]:{s}.1f}"

    # Phase 0: data
    src = "results/phase0/counts.json"
    sim = _j(src)["mad_sim"]["classes"]
    put("toys", len(sim), "toys", f"{src}: mad_sim.classes (count)")
    put("train_views", min(v["train"]["good"] for v in sim.values()), "images per toy", f"{src}: mad_sim.classes.*.train.good")

    # Phase 2: reproduction
    src = "results/phase2/metrics.json"
    p2 = _j(src)
    put("mvtec", f"{sum(v['image_auroc'] for v in p2.values()) / len(p2):.2f}", "image AUROC", f"{src}: mean of image_auroc")
    put("mvtec_classes", len(p2), "categories", f"{src} (count)")
    put("mvtec_paper", f"{_j('prereg/phase2_reproduction.json')['targets_percent']['image_auroc']['mean']:.1f}", "image AUROC",
        "prereg/phase2_reproduction.json: targets_percent.image_auroc.mean (copied from the paper)")

    # Phase 3: baselines (selection split)
    src = "results/phase3/baselines.json"
    b = _j(src)
    bs = b["primary_bootstrap_B0_vs_B1"]
    for k, q in (("b0", "a"), ("b1", "b")):
        put(k, f"{100 * bs[q]:.1f}", "image AUROC", f"{src}: primary_bootstrap_B0_vs_B1.{q}")
        put(f"{k}_ci", ci(bs[f"{q}_ci95"]), "95% interval", f"{src}: primary_bootstrap_B0_vs_B1.{q}_ci95")
    put("authors", f"{b['sanity_vs_authors']['authors_mean_image_auroc']:.1f}", "image AUROC", f"{src}: sanity_vs_authors")
    for t in ("Burrs", "Missing", "Stains"):
        put(f"b1_{t}", f"{b['summary']['B1'][f'image_auroc_{t}']:.1f}", "image AUROC", f"{src}: summary.B1.image_auroc_{t}")
    put("n_boot", f"{bs['n_boot']:,}", "resamples", f"{src}: primary_bootstrap_B0_vs_B1.n_boot")

    # Phase 4: candidates (selection split)
    src = "results/phase4/selection.json"
    p4 = _j(src)
    for c in ("C1", "C2", "C3", "C4"):
        d = p4["bootstrap_vs_b1"][c]
        put(f"{c}", f"{100 * d['b']:.1f}", "image AUROC", f"{src}: bootstrap_vs_b1.{c}.b")
        put(f"{c}_ci", ci(d["b_ci95"]), "95% interval", f"{src}: bootstrap_vs_b1.{c}.b_ci95")
        put(f"{c}_diff", f"{100 * d['diff']:+.1f}", "points", f"{src}: bootstrap_vs_b1.{c}.diff")
        put(f"{c}_diff_ci", ci(d["diff_ci95"], sign=True), "95% interval", f"{src}: bootstrap_vs_b1.{c}.diff_ci95")
        put(f"{c}_holm", f"{p4['holm'][c]['p_holm']:.2f}", "p-value", f"{src}: holm.{c}.p_holm")
    put("n_candidates", len(p4["holm"]), "candidates", f"{src}: holm (count)")
    put("C1_Burrs", f"{p4['summary']['C1']['image_auroc_Burrs']:.1f}", "image AUROC", f"{src}: summary.C1.image_auroc_Burrs")
    put("C3_Missing", f"{p4['summary']['C3']['image_auroc_Missing']:.1f}", "image AUROC", f"{src}: summary.C3.image_auroc_Missing")

    # Phase 5: thresholds, then the test split (opened once)
    src = "results/phase5/thresholds.json"
    th = _j(src)
    put("alpha", f"{100 * th['alpha']:.0f}%", "target miss rate", f"{src}: alpha")
    put("min_cal", round(1 / th["alpha"]) - 1, "images", f"{src}: derived, 1 / alpha - 1")
    put("capacity", f"{100 * th['capacity']:.0f}%", "share of parts", f"{src}: capacity")
    put("mix", f"{100 * th['defect_mix_assumption']:.0f}%", "assumed defect share", f"{src}: defect_mix_assumption")
    for k in ("miss", "scrap_good", "review"):
        put(f"cost_{k}", f"{th['costs_assumption'][k]:.0f}", "assumed relative cost", f"{src}: costs_assumption.{k}")
    put("cal_defects", th["n_calibration_defective"], "images", f"{src}: n_calibration_defective")
    put("cal_good", th["n_calibration_good"], "images", f"{src}: n_calibration_good")
    src = "results/phase5/test_results.json"
    p5 = _j(src)
    a, m, s = p5["a_b1_test_image_auroc"], p5["b_miss_rate"], p5["c_shares_at_mix"]
    put("test_good", p5["n_test_good"], "images", f"{src}: n_test_good")
    put("test_defects", f"{m['n']:,}", "images", f"{src}: b_miss_rate.n")
    put("test_auroc", f"{100 * a['mean']:.1f}", "image AUROC", f"{src}: a_b1_test_image_auroc.mean")
    put("test_auroc_ci", ci(a["ci95"]), "95% interval", f"{src}: a_b1_test_image_auroc.ci95")
    put("miss", f"{100 * m['rate']:.2f}%", "share of defective parts", f"{src}: b_miss_rate.rate")
    put("misses", m["misses"], "images", f"{src}: b_miss_rate.misses")
    put("miss_ci", f"{100 * m['clopper_pearson_95'][0]:.2f}% to {100 * m['clopper_pearson_95'][1]:.2f}%", "95% interval", f"{src}: b_miss_rate.clopper_pearson_95")
    worst = max(m["by_toy"], key=m["by_toy"].get)
    put("worst_toy", worst[2:], "toy", f"{src}: b_miss_rate.by_toy (largest)")
    put("worst_toy_miss", f"{100 * m['by_toy'][worst]:.1f}%", "share of its defective parts", f"{src}: b_miss_rate.by_toy")
    put("good_reject", f"{100 * s['test_shares']['good_reject']:.1f}%", "share of good parts", f"{src}: c_shares_at_mix.test_shares.good_reject")
    put("good_accept", f"{100 * s['test_shares']['good_accept']:.1f}%", "share of good parts", f"{src}: c_shares_at_mix.test_shares.good_accept")
    put("review", f"{100 * s['review_share']:.1f}%", "share of parts", f"{src}: c_shares_at_mix.review_share")
    c = p5["d_cost_per_1000"]["miss_cost_100"]
    for k in ("three_way", "single_threshold", "human_all"):
        put(f"cost1000_{k}", f"{c[k]['per_1000']:,.0f}", "relative units per 1,000 parts", f"{src}: d_cost_per_1000.miss_cost_100.{k}")
        put(f"cost1000_{k}_ci", f"{c[k]['ci95'][0]:,.0f} to {c[k]['ci95'][1]:,.0f}", "95% interval", f"{src}: d_cost_per_1000.miss_cost_100.{k}.ci95")

    # Phase 6: real photos (opened once)
    src = "results/phase6_madreal.json"
    p6 = _j(src)
    pr = p6["primary"]
    put("real", f"{100 * pr['pooled_image_auroc']:.1f}", "pooled image AUROC", f"{src}: primary.pooled_image_auroc")
    put("real_ci", ci(pr["pooled_image_auroc_ci95"]), "95% interval", f"{src}: primary.pooled_image_auroc_ci95")
    put("render", f"{100 * p6['madsim_same_toys']['pooled_image_auroc']:.1f}", "pooled image AUROC", f"{src}: madsim_same_toys.pooled_image_auroc")
    put("render_ci", ci(p6["madsim_same_toys"]["pooled_image_auroc_ci95"]), "95% interval", f"{src}: madsim_same_toys.pooled_image_auroc_ci95")
    put("real_bank", f"{100 * p6['reference']['pooled_image_auroc']:.1f}", "pooled image AUROC", f"{src}: reference.pooled_image_auroc")
    put("real_bank_ci", ci(p6["reference"]["pooled_image_auroc_ci95"]), "95% interval", f"{src}: reference.pooled_image_auroc_ci95")
    put("real_good", p6["n_good"], "photos", f"{src}: n_good")
    put("real_defects", p6["n_defective"], "photos", f"{src}: n_defective")
    put("real_reject", f"{100 * pr['shares']['good_reject']:.0f}%", "share of good photos", f"{src}: primary.shares.good_reject")
    put("real_defect_reject", f"{100 * pr['shares']['defect_reject']:.0f}%", "share of defective photos", f"{src}: primary.shares.defect_reject")
    put("real_misses", pr["miss_rate"]["misses"], "photos", f"{src}: primary.miss_rate.misses")
    put("ks", f"{p6['drift_ks']['statistic']:.2f}", "Kolmogorov-Smirnov D", f"{src}: drift_ks.statistic")
    put("real_toys", len(p6["by_type"]["Missing"]["toys"]) + len(p6["by_type"]["Stains"]["toys"]), "toys", f"{src}: by_type.*.toys (count)")

    # Phase 7: deployment
    src = "results/phase7_speed.json"
    p7 = _j(src)
    d7 = p7["comparison_vs_float"]["deployed"]
    put("int8_changed", f"{100 * d7['share_changed']:.2f}%", "share of decisions", f"{src}: comparison_vs_float.deployed.share_changed")
    put("int8_count", f"{d7['decisions_changed']} of {d7['n']:,}", "decisions", f"{src}: comparison_vs_float.deployed")
    put("int8_limit", f"{_int8_limit():.0f}%", "share of decisions", "prereg/phase3_criteria.json: phase7")
    put("onnx_diff", f"{p7['float_check']['worst_float_patch_diff']:.4f}", "largest patch-score difference", f"{src}: float_check.worst_float_patch_diff")
    put("ms_torch", f"{p7['timing']['pytorch']['median_ms']:.0f} ms", "per image", f"{src}: timing.pytorch.median_ms")
    put("ms_float", f"{p7['timing']['float']['median_ms']:.0f} ms", "per image", f"{src}: timing.float.median_ms")
    put("ms_int8", f"{p7['timing']['deployed']['median_ms']:.0f} ms", "per image", f"{src}: timing.deployed.median_ms")
    put("mb_float", f"{p7['files']['inspector_fp32.onnx']['mb']:.1f} MB", "file size", f"{src}: files.inspector_fp32.onnx.mb")
    put("mb_int8", f"{p7['files']['inspector_int8.onnx']['mb']:.1f} MB", "file size", f"{src}: files.inspector_int8.onnx.mb")
    first = p7["files"]["inspector_fp32.onnx"]["mb"] + p7["files"]["bank_08Sabertooth.f32"]["mb"]
    put("mb_first", f"{first:.0f} MB", "first download", f"{src}: files (network + one toy's bank)")

    # Phase 8: demo
    src = "results/phase8/page_vs_python.json"
    p8 = _j(src)
    every = p8["fixed"] + p8["per_toy"]
    put("demo_diff", f"{max(x['abs_diff'] for x in every):.6f}", "largest score difference", f"{src}: fixed + per_toy abs_diff (largest)")
    put("demo_images", len(every), "images", f"{src}: fixed + per_toy (count)")
    put("demo_same", sum(x["page_decision"] == x["python_decision"] for x in every), "images", f"{src}: same decision (count)")
    put("demo_phone_s", f"{p8['mobile']['load_s']:.0f} s", "model load", f"{src}: mobile.load_s")
    put("demo_slow_s", f"{p8['throttled']['first_model_load_s']:.0f} s", "model load at 20 Mbit/s", f"{src}: throttled.first_model_load_s")
    return F


def _int8_limit() -> float:
    """The pre-registered limit, read from the sentence in the Phase 3 criteria (1% of decisions)."""
    import re
    text = json.dumps(_j("prereg/phase3_criteria.json")["phase7"])
    return float(re.search(r"(\d+(?:\.\d+)?)\s*%", text).group(1))


if __name__ == "__main__":
    for k, f in facts().items():
        print(f"{k:22} {f.text:22} {f.unit:34} {f.source}")
