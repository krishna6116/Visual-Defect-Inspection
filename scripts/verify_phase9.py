"""Phase 9 verifier: the write-up against the results, by a second route (prereg/phase9_scorecard.json).

Run:  python -m scripts.verify_phase9             (code checks; CI runs this)
      python -m scripts.verify_phase9 --network   (also external links and the live demo; needs .venv-pw and data/export)
      python -m scripts.verify_phase9 --release   (also the tag, the GitHub release and the repository settings)
Never imports writeup.facts: AUROCs, miss rate, shares, costs and INT8 changes are recomputed from per-image scores with the
rank formula of scripts/verify_phase2.py; only intervals, timings and file sizes are read from the results files.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

from scripts.verify_phase2 import rank_auroc
from writeup import report_phase9 as R
from writeup.labels import GROUPS, LABELS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVIDENCE = os.path.join(ROOT, "results", "phase9", "evidence.json")
PW = os.path.join(ROOT, ".venv-pw", "Scripts", "python.exe")
GENERATED = ["README.md", "docs/CASE_STUDY.md", "docs/RESULTS.md", "docs/RELEASE_NOTES.md"]
GH = "krishna6116/Visual-Defect-Inspection"


def path(rel):
    return os.path.join(ROOT, *rel.split("/"))


def read(rel):
    with open(path(rel), encoding="utf-8") as f:
        return f.read()


def j(rel):
    return json.loads(read(rel))


def rows(pattern):
    out = {}
    for f in sorted(glob.glob(path(pattern))):
        toy = os.path.basename(f)[:-4].split("_", 1)[1]
        with open(f, encoding="utf-8") as h:
            out[toy] = list(csv.DictReader(h))
    return out


def auroc(rs, key, kind=None):
    use = [r for r in rs if int(r["label"]) == 0 or kind is None or r["folder"] == kind]
    return 100 * rank_auroc(np.array([int(r["label"]) for r in use]), np.array([float(r[key]) for r in use]))


def mean_toys(tables, key, kind=None):
    vals = [auroc(rs, key, kind) for rs in tables.values() if kind is None or any(r["folder"] == kind for r in rs)]
    return sum(vals) / len(vals)


def span(pair, f="%.1f", scale=100.0):
    return (f % (scale * pair[0])) + " to " + (f % (scale * pair[1]))


def expected() -> dict[str, str]:
    """Every published fact, worked out here."""
    e = {}
    sim = j("results/phase0/counts.json")["mad_sim"]["classes"]
    e["toys"], e["train_views"] = str(len(sim)), str({v["train"]["good"] for v in sim.values()}.pop())
    mv = rows("results/phase2/scores_*.csv")
    e["mvtec"] = "%.2f" % mean_toys(mv, "image_score")
    e["mvtec_classes"] = str(len(mv))
    e["mvtec_paper"] = "%.1f" % j("prereg/phase2_reproduction.json")["targets_percent"]["image_auroc"]["mean"]

    p3, base = rows("results/phase3/scores_*.csv"), j("results/phase3/baselines.json")["primary_bootstrap_B0_vs_B1"]
    e["b0"], e["b1"] = "%.1f" % mean_toys(p3, "b0_score"), "%.1f" % mean_toys(p3, "b1_score")
    e["b0_ci"], e["b1_ci"] = span(base["a_ci95"]), span(base["b_ci95"])
    e["authors"] = "%.1f" % np.mean(list(j("results/phase3/mad_authors_patchcore.json")["image_auroc"].values()))
    for t in ("Burrs", "Missing", "Stains"):
        e[f"b1_{t}"] = "%.1f" % mean_toys(p3, "b1_score", t)
    sel = j("results/phase4/selection.json")
    ps = {c: sel["bootstrap_vs_b1"][c]["p_one_sided_b_not_better"] for c in ("C1", "C2", "C3", "C4")}
    running = 0.0
    for i, c in enumerate(sorted(ps, key=ps.get)):  # Holm step-down
        running = max(running, min(1.0, (len(ps) - i) * ps[c]))
        e[f"{c}_holm"] = "%.2f" % running
    for c in ps:
        t = rows(f"results/phase4/{sel['chosen_settings'][c]}/scores_*.csv")
        m = mean_toys(t, "score")
        e[c], e[f"{c}_diff"] = "%.1f" % m, "%+.1f" % (m - mean_toys(p3, "b1_score"))
        e[f"{c}_ci"] = span(sel["bootstrap_vs_b1"][c]["b_ci95"])
        e[f"{c}_diff_ci"] = span(sel["bootstrap_vs_b1"][c]["diff_ci95"], "%+.1f")
        if c == "C1":
            e["C1_Burrs"] = "%.1f" % mean_toys(t, "score", "Burrs")
        if c == "C3":
            e["C3_Missing"] = "%.1f" % mean_toys(t, "score", "Missing")
    e["n_candidates"] = str(len(ps))

    th, crit = j("results/phase5/thresholds.json"), j("prereg/phase3_criteria.json")
    lo, hi, mix, cost = th["t_low"], th["t_high"], th["defect_mix_assumption"], th["costs_assumption"]
    e["alpha"], e["capacity"], e["mix"] = "%.0f%%" % (100 * th["alpha"]), "%.0f%%" % (100 * th["capacity"]), "%.0f%%" % (100 * mix)
    e["cost_miss"], e["cost_scrap_good"], e["cost_review"] = ("%.0f" % cost[k] for k in ("miss", "scrap_good", "review"))
    cal = [r for rs in rows("results/phase7/scores/float_*.csv").values() for r in rs]
    e["cal_defects"], e["cal_good"] = (str(sum(int(r["label"]) == y for r in cal)) for y in (1, 0))
    n = 1
    while 1 / (n + 1) > th["alpha"] + 1e-12:  # conformal risk control needs (0 misses + 1) / (n + 1) <= alpha
        n += 1
    e["min_cal"] = str(n)

    test = rows("results/phase5/test/scores_*.csv")
    flat = [r for rs in test.values() for r in rs]
    good, bad = ([float(r["z"]) for r in flat if int(r["label"]) == y] for y in (0, 1))
    e["test_good"], e["test_defects"] = str(len(good)), format(len(bad), ",")
    e["test_auroc"] = "%.1f" % mean_toys(test, "score")
    t5 = j("results/phase5/test_results.json")
    e["test_auroc_ci"] = span(t5["a_b1_test_image_auroc"]["ci95"])
    miss = sum(z < lo for z in bad)
    e["misses"], e["miss"] = str(miss), "%.2f%%" % (100 * miss / len(bad))
    e["miss_ci"] = "%.2f%% to %.2f%%" % tuple(100 * x for x in t5["b_miss_rate"]["clopper_pearson_95"])
    by = {t: sum(float(r["z"]) < lo for r in rs if int(r["label"])) / sum(int(r["label"]) for r in rs) for t, rs in test.items()}
    worst = max(by, key=by.get)
    e["worst_toy"], e["worst_toy_miss"] = worst[2:], "%.1f%%" % (100 * by[worst])
    ga, gr = sum(z < lo for z in good) / len(good), sum(z >= hi for z in good) / len(good)
    br = sum(lo <= z < hi for z in bad) / len(bad)
    review = (1 - mix) * (1 - ga - gr) + mix * br
    e["good_accept"], e["good_reject"], e["review"] = "%.1f%%" % (100 * ga), "%.1f%%" % (100 * gr), "%.1f%%" % (100 * review)
    shipped = mix * miss / len(bad) * cost["miss"]
    e["cost1000_three_way"] = format(round(1000 * (shipped + (1 - mix) * gr * cost["scrap_good"] + review * cost["review"])), ",")
    e["cost1000_single_threshold"] = format(round(1000 * (shipped + (1 - mix) * (1 - ga) * cost["scrap_good"])), ",")
    e["cost1000_human_all"] = format(round(1000 * cost["review"]), ",")
    for k in ("three_way", "single_threshold"):
        e[f"cost1000_{k}_ci"] = " to ".join(format(round(x), ",") for x in t5["d_cost_per_1000"]["miss_cost_100"][k]["ci95"])

    real, p6 = rows("results/phase6/primary/scores_*.csv"), j("results/phase6_madreal.json")
    rf = [r for rs in real.values() for r in rs]
    e["real_toys"] = str(len(real))
    e["real_good"], e["real_defects"] = (str(sum(int(r["label"]) == y for r in rf)) for y in (0, 1))
    e["real"] = "%.1f" % auroc(rf, "z")
    e["render"] = "%.1f" % auroc([r for t, rs in test.items() if t[2:] in real for r in rs if r["folder"] != "Burrs"], "z")  # no real photo shows burrs
    e["real_bank"] = "%.1f" % auroc([r for rs in rows("results/phase6/reference/scores_*.csv").values() for r in rs], "z")
    e["real_ci"] = span(p6["primary"]["pooled_image_auroc_ci95"])
    e["render_ci"] = span(p6["madsim_same_toys"]["pooled_image_auroc_ci95"])
    e["real_bank_ci"] = span(p6["reference"]["pooled_image_auroc_ci95"])
    for k, y in (("real_reject", 0), ("real_defect_reject", 1)):
        z = [float(r["z"]) for r in rf if int(r["label"]) == y]
        e[k] = "%.0f%%" % (100 * sum(x >= hi for x in z) / len(z))
    e["real_misses"] = str(sum(float(r["z"]) < lo for r in rf if int(r["label"])))
    e["ks"] = "%.2f" % p6["drift_ks"]["statistic"]

    changed = total = 0
    fl, q8 = rows("results/phase7/scores/float_*.csv"), rows("results/phase7/scores/deployed_*.csv")
    for toy, rs in fl.items():
        nm = j(f"results/phase5/norm/{toy}.json")
        other = {(r["folder"], r["number"]): r for r in q8[toy]}
        for r in rs:
            za, zb = ((float(x["score"]) - nm["mean"]) / nm["sd"] for x in (r, other[r["folder"], r["number"]]))
            band = [0 if z < lo else 1 if z < hi else 2 for z in (za, zb)]
            changed += band[0] != band[1]
            total += 1
    e["int8_changed"], e["int8_count"] = "%.2f%%" % (100 * changed / total), f"{changed} of {total:,}"
    e["int8_limit"] = re.search(r"more than (\d+%) of", crit["phase7"]["int8_rule"]).group(1)
    p7 = j("results/phase7_speed.json")
    e["onnx_diff"] = "%.4f" % p7["float_check"]["worst_float_patch_diff"]
    for k, v in (("ms_torch", "pytorch"), ("ms_float", "float"), ("ms_int8", "deployed")):
        e[k] = "%.0f ms" % p7["timing"][v]["median_ms"]
    man = j("results/phase7/export_manifest.json")
    e["mb_float"], e["mb_int8"] = ("%.1f MB" % man[f"inspector_{k}.onnx"]["mb"] for k in ("fp32", "int8"))
    e["mb_first"] = "%.0f MB" % (man["inspector_fp32.onnx"]["mb"] + man["bank_08Sabertooth.f32"]["mb"])
    p8 = j("results/phase8/page_vs_python.json")
    im = p8["fixed"] + p8["per_toy"]
    e["demo_images"], e["demo_same"] = str(len(im)), str(sum(x["page_decision"] == x["python_decision"] for x in im))
    e["demo_diff"] = "%.6f" % max(abs(x["page_score"] - x["python_score"]) for x in im)
    e["demo_phone_s"], e["demo_slow_s"] = "%.0f s" % p8["mobile"]["load_s"], "%.0f s" % p8["throttled"]["first_model_load_s"]
    return e


# ---- the documents -------------------------------------------------------------------------------------------------------------

STRUCTURAL = [r"```.*?```", r"`[^`]*`", r"\]\([^)]*\)", r"https?://\S+", r"(?m)^\d+\. ", r"Step \d", r"Phase \d", r"WideResNet-50", r"INT8", r"DINOv2",
              r"CC BY-NC-SA 4\.0", r"CVPR 2022", r"NeurIPS 2023", r"Summer 2027", r"May 2028", r"v?1\.0\.0", r"Python 3\.14", r"about 8 GB", r"about 90 seconds",
              r"1,000 parts", r"95% interval", r"Intervals are 95%", r"100 is perfect(,| and) 50", r"\bC[1-4]\b", r"mp4"]
NUMBER = re.compile(r"(?<![\w.,])[-+]?\d[\d,]*(?:\.\d+)?%?")


def numbers(text):
    for p in STRUCTURAL:
        text = re.sub(p, " ", text, flags=re.S)
    return [m.group().rstrip(",") for m in NUMBER.finditer(text)]


def claims(e):
    """(document, sentence fragment) pairs: label and number together."""
    out = [("README.md", f"{e['test_auroc']} image AUROC on unseen images ({e['test_auroc_ci']})"),
           ("README.md", f"**Missed defects:** {e['miss']} on unseen images, for a target of {e['alpha']}. The price: {e['good_reject']} of good parts"),
           ("README.md", f"**Real photos:** the score fell from {e['render']} on renders to {e['real']}"),
           ("README.md", f"My PatchCore scores {e['mvtec']} mean image AUROC"), ("README.md", f"The paper reports {e['mvtec_paper']}."),
           ("README.md", f"| Defective parts accepted | {e['miss']} ({e['misses']} of {e['test_defects']}) | at most {e['alpha']} |"),
           ("README.md", f"| Parts sent to a person | {e['review']} | at most {e['capacity']} |"),
           ("README.md", f"| Cost per 1,000 parts, this rule (assumed costs) | {e['cost1000_three_way']} | |"),
           ("README.md", f"| Cost per 1,000 parts, a person checks every part | {e['cost1000_human_all']} | |"),
           ("README.md", f"{e['render']} ({e['render_ci']}) on renders to {e['real']} ({e['real_ci']}) on photos"),
           ("README.md", f"changed {e['int8_changed']} of decisions, over the {e['int8_limit']} limit"),
           ("docs/CASE_STUDY.md", f"| Accept / person / reject (this project) | {e['cost1000_three_way']} ({e['cost1000_three_way_ci']}) |"),
           ("docs/CASE_STUDY.md", f"| One threshold, no person | {e['cost1000_single_threshold']} ({e['cost1000_single_threshold_ci']}) |"),
           ("docs/CASE_STUDY.md", f"| Pooled image AUROC (95% interval) | {e['render']} ({e['render_ci']}) | {e['real']} ({e['real_ci']}) |"),
           ("docs/CASE_STUDY.md", f"it changed {e['int8_count']} decisions ({e['int8_changed']})"),
           ("docs/CASE_STUDY.md", f"| ONNX, full precision (shipped) | {e['mb_float']} | {e['ms_float']} |"),
           ("docs/CASE_STUDY.md", f"gave {e['real_bank']} ({e['real_bank_ci']})"),
           ("docs/RELEASE_NOTES.md", f"{e['miss']} of defective test parts missed for a target of {e['alpha']}, while {e['good_reject']} of good parts"),
           ("docs/RELEASE_NOTES.md", f"{e['real']} image AUROC against {e['render']} on renders")]
    for doc in ("README.md", "docs/CASE_STUDY.md"):
        out.append((doc, f"| **{e['b1']}** ({e['b1_ci']}) | reference |"))
        out += [(doc, f"({c}) | {e[c]} ({e[c + '_ci']}) | {e[c + '_diff']} ({e[c + '_diff_ci']}) | {e[c + '_holm']} |") for c in ("C1", "C2", "C3", "C4")]
    return out


def tracked(pattern="*"):
    r = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", pattern], cwd=ROOT, capture_output=True, text=True, check=True)
    return r.stdout.split("\n")[:-1]


def broken_links(texts):
    files = set(tracked())
    known = files | {"/".join(f.split("/")[:i]) for f in files for i in range(1, f.count("/") + 1)}
    bad = []
    for rel, text in texts.items():
        text = re.sub(r"```.*?```", " ", text, flags=re.S)
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"(https?:|mailto:|#)", target):
                continue
            full = os.path.normpath(os.path.join(os.path.dirname(rel), target.split("#")[0])).replace("\\", "/")
            if full not in known:
                bad.append(f"{rel} -> {target}")
    return bad


def section(text, word):
    m = re.search(rf"(?m)^## [^\n]*{word}[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.S)
    return m.group(1) if m else ""


def code_checks(docs, e, spec, md) -> dict[str, tuple[bool, str]]:
    """S1-S5 and S8 on the given texts (so planted errors can be tried on copies)."""
    out = {}
    fresh = R.render()
    stale = [d for d in R.FILES if docs[d] != fresh[d]]
    allowed = {t for v in e.values() for t in NUMBER.findall(v)}
    unexplained = [f"{d}: {n}" for d in GENERATED if d != "docs/RESULTS.md" for n in numbers(docs[d]) if n not in allowed]
    table = {}
    for block in re.split(r"(?m)^## ", docs["docs/RESULTS.md"])[1:]:
        title = block.split("\n", 1)[0]
        table[title] = {c[0].strip(): c[1].strip() for c in (ln.strip("|").split("|") for ln in block.split("\n") if ln.startswith("| ")) if c[0].strip() != "What"}
    wrong = [f"RESULTS {n}: {table.get(g, {}).get(LABELS[n])} != {e[n]}" for g, names in GROUPS for n in names if table.get(g, {}).get(LABELS[n]) != e[n]]
    extra = sum(len(x) for x in table.values()) - sum(len(n) for _, n in GROUPS)
    lost = [f"{d}: {c[:60]}" for d, c in claims(e) if c not in docs[d]]
    bad = stale + unexplained + wrong + lost + (["RESULTS has extra rows"] if extra else [])
    out["S1"] = (not bad, "; ".join(bad[:3]) or f"{len(e)} facts recomputed, {sum(len(numbers(docs[d])) for d in GENERATED[:2] + GENERATED[3:])} numbers explained, {len(claims(e))} claims in context")

    pool = {**{d: docs[d] for d in R.FILES}, "description": spec["release"]["description"]}
    hits = [f"{d}: '{m.group()}'" for d, t in pool.items() for p in spec["forbidden"] for m in [re.search(p, t, flags=re.I)] if m]
    out["S2"] = (not hits, "; ".join(hits[:3]) or f"{len(spec['forbidden'])} patterns")

    bl = broken_links(md)
    out["S3"] = (not bl, "; ".join(bl[:3]) or f"{len(md)} markdown files, every relative link resolves")

    head = docs["README.md"].split("\n## ")[0]
    para = [p for p in head.split("\n\n") if not p.startswith("# ")][0]
    words = len(re.sub(r"\]\([^)]*\)|[*\[\]!|]", " ", head).split())
    need = {"pitch": len(para) <= 200 and para.count(". ") == 0, "demo link": read("docs/app_url.txt").strip() in head, "gif": "docs/figures/phase9/demo.gif" in head,
            "headlines": all(x in head for x in (e["test_auroc"], e["miss"], e["good_reject"], e["real"])), "stack": "**Tech stack:**" in head, "words": words <= 220}
    out["S4"] = (all(need.values()), ", ".join(k for k, v in need.items() if not v) or f"pitch {len(para)} characters, {words} words before the first heading")

    gaps = []
    for d in ("README.md", "docs/CASE_STUDY.md"):
        t, lim = docs[d], section(docs[d], "Limitations").lower()
        says = {"no candidate won": re.search(r"None beat PatchCore after correcting|The rule said no, so PatchCore stayed", t), "good parts rejected": e["good_reject"] in t,
                "by hand cheaper": re.search(r"checking every part by hand is (far )?cheaper", t), "over capacity": e["review"] in t and e["capacity"] in t,
                "real photos": e["real"] in t and re.search(r"(every|all)[^.]{0,60}photo[^.]{0,80}reject", t, flags=re.I | re.S),
                "INT8 not shipped": re.search(r"so it was not shipped|so the full-precision model shipped", t)}
        gaps += [f"{d}: {k}" for k, v in says.items() if not v] + [f"{d} limitation: {k}" for k, v in spec["limitations"].items() if v.lower() not in lim]
    out["S5"] = (not gaps, "; ".join(gaps[:3]) or f"six findings and {len(spec['limitations'])} limitations in both documents")

    idx = docs["docs/README.md"]
    want = [f.split("/")[1] for f in tracked("docs/*") if f.count("/") == 1 and f != "docs/README.md"] + ["../" + f for f in tracked("notebooks/*.ipynb")]
    lines = dict(re.findall(r"\]\(([^)]+)\): ([^\n]+)", idx))
    miss = [w for w in want if w not in lines or len(lines[w].split()) < 4]
    out["S8"] = (not miss, "missing: " + ", ".join(miss[:4]) if miss else f"{len(want)} files indexed")
    return out


def planted(docs, e, spec, md):
    """Six deliberate errors; each must be caught by its check."""
    def edit(d, a, b):
        assert docs[d].count(a) >= 1, (d, a)
        return {**docs, d: docs[d].replace(a, b, 1)}
    good = (f"{float(e['good_reject'][:-1]) - 10:.1f}%")
    cases = [("README headline changed", "S1", edit("README.md", f"The price: {e['good_reject']}", f"The price: {good}"), md),
             ("interval changed", "S1", edit("docs/CASE_STUDY.md", f"({e['real_ci']})", "(55.5 to 67.8)"), md),
             ("typed extra number", "S1", edit("docs/CASE_STUDY.md", "## The problem\n", "## The problem\n\nIt saves 37% of inspection time.\n"), md),
             ("broken link", "S3", docs, {**md, "README.md": md["README.md"].replace("docs/CASE_STUDY.md", "docs/CASE_STUDIES.md", 1)}),
             ("overclaim", "S2", edit("README.md", "## The problem", "The model is robust to viewing angle.\n\n## The problem"), md),
             ("limitation removed", "S5", edit("README.md", "- **The datasets are non-commercial**", "- **The datasets are public**"), md)]
    # each planted text must fail for its own reason, not only because the file is no longer byte-identical
    base = code_checks(docs, e, spec, md)
    real_render, missed = R.render, [f"{sid} already fails" for sid in ("S1", "S2", "S3", "S5") if not base[sid][0]]
    for name, sid, d, m in cases:
        R.render = lambda d=d: d
        try:
            if code_checks(d, e, spec, m)[sid][0]:
                missed.append(name)
        finally:
            R.render = real_render
    return missed, len(cases)


# ---- network and release -------------------------------------------------------------------------------------------------------

def external_links(docs, spec):
    urls = sorted({u.rstrip(".,)") for d in R.FILES for u in re.findall(r"https?://[^\s)\"'<>`]+", re.sub(r"```.*?```", " ", docs[d], flags=re.S))})
    bad, skipped = [], []
    for u in urls:
        if any(x in u for x in spec["link_exceptions"]):
            skipped.append(u)
            continue
        try:
            code = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "vdi-verify"}), timeout=60).status
        except urllib.error.HTTPError as err:
            code = err.code
        if code != 200:
            bad.append(f"{u} ({code})")
    return {"checked": len(urls) - len(skipped), "bad": bad, "exceptions": skipped}


DEMO = r"""
import json, sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(); errs = []
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(sys.argv[1]); pg.wait_for_function("document.body.dataset.ready === 'page'", timeout=60000)
    pg.click(f'#samples button[data-file="{sys.argv[2]}"]')
    pg.wait_for_function("document.body.dataset.ready === 'result' || /^Error/.test(document.getElementById('status').textContent)", timeout=600000)
    r = pg.evaluate("window.__lastResult") or {}
    cfg = pg.evaluate("fetch('results.json', {cache: 'no-store'}).then(r => r.json())")
    print(json.dumps({"score": r.get("score"), "decision": r.get("decision"), "console_errors": errs, "cfg": cfg}))
    b.close()
"""


def live_demo():
    from scripts.verify_phase8 import python_scores
    url, f = read("docs/app_url.txt").strip(), "samples/08Sabertooth/Missing_92.png"
    r = json.loads(subprocess.run([PW, "-c", DEMO, url, f], capture_output=True, text=True, check=True).stdout)
    cfg = j("web/results.json")
    py = python_scores([f], cfg)[f]
    return {"url": url, "file": f, "page_score": r["score"], "python_score": float(py["score"]), "page_decision": r["decision"], "python_decision": py["decision"],
            "console_errors": r["console_errors"], "serves_committed_results": r["cfg"] == cfg}


def api(p):
    req = urllib.request.Request(f"https://api.github.com/repos/{GH}{p}", headers={"User-Agent": "vdi-verify", "Accept": "application/vnd.github+json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def release_check(spec, docs):
    rel = spec["release"]
    repo, notes = api(""), api(f"/releases/tags/{rel['tag']}")
    sha = subprocess.run(["git", "rev-parse", f"{rel['tag']}^{{commit}}"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    runs = api(f"/actions/runs?head_sha={sha}")["workflow_runs"] if sha else []
    on_main = subprocess.run(["git", "merge-base", "--is-ancestor", sha, "origin/main"], cwd=ROOT).returncode == 0 if sha else False
    boxes = re.findall(r"(?m)^- \[( |x)\]", read("docs/PHASE9_CHECKLIST.md"))
    ok = {"tag on main": on_main, "CI green on the tag": any(r["name"] == "CI" and r["conclusion"] == "success" for r in runs),
          "release body": notes["body"].replace("\r\n", "\n").strip() == docs["docs/RELEASE_NOTES.md"].strip(), "description": repo["description"] == rel["description"],
          "homepage": repo["homepage"] == rel["homepage"], "topics": sorted(repo["topics"]) == sorted(rel["topics"]), "checklist ticked": bool(boxes) and set(boxes) == {"x"}}
    return all(ok.values()), ", ".join(k for k, v in ok.items() if not v) or f"{rel['tag']} at {sha[:7]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", action="store_true")
    ap.add_argument("--release", action="store_true")
    a = ap.parse_args(argv)
    spec = j("prereg/phase9_spec.json")
    names = {c["id"]: c["name"] for c in j("prereg/phase9_scorecard.json")["checks"]}
    docs = {d: read(d) for d in R.FILES}
    md = {f: read(f) for f in tracked("*.md")}
    e = expected()
    res = code_checks(docs, e, spec, md)

    ci = read(".github/workflows/ci.yml")
    block = re.search(r"## Run locally.*?```bash\n(.*?)```", docs["README.md"], flags=re.S).group(1)
    got = subprocess.run([sys.executable, path("scripts/readme_commands.py")], capture_output=True, text=True, encoding="utf-8").stdout
    res["S6"] = ("readme-commands:" in ci and "scripts/readme_commands.py" in ci and got.strip() == block.strip(), f"CI job runs the README's {len(block.strip().splitlines())} commands as written")
    missed, n = planted(docs, e, spec, md)
    res["S9"] = (not missed, "not caught: " + ", ".join(missed) if missed else f"{n}/{n} planted errors caught")

    if a.network:
        ev = {"run": time.strftime("%Y-%m-%d %H:%M"), "links": external_links(docs, spec), "demo": live_demo()}
        os.makedirs(os.path.dirname(EVIDENCE), exist_ok=True)
        with open(EVIDENCE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(ev, f, indent=1)
            f.write("\n")
    if os.path.exists(EVIDENCE):
        ev = j("results/phase9/evidence.json")
        ln, d = ev["links"], ev["demo"]
        res["S3"] = (res["S3"][0] and not ln["bad"], res["S3"][1] + (f"; external: {'; '.join(ln['bad'][:3])}" if ln["bad"] else f"; {ln['checked']} external links answer ({ev['run']})"))
        res["S7"] = (abs(d["page_score"] - d["python_score"]) <= 1e-3 and d["page_decision"] == d["python_decision"] and not d["console_errors"] and d["serves_committed_results"],
                     f"score difference {abs(d['page_score'] - d['python_score']):.1e}, {d['page_decision']} in both ({ev['run']})")
    else:
        res["S7"] = (False, "no evidence yet: run with --network")
    if a.release:
        res["S10"] = release_check(spec, docs)
    order = [s for s in names if s in res]
    for s in order:
        print(f"{'PASS' if res[s][0] else 'FAIL'}  {s} {names[s]}  ({res[s][1]})")
    if "S10" not in res:
        print("----  S10 Release  (checked with --release, after the tag)")
    ok = sum(res[s][0] for s in order)
    print(f"{ok}/{len(order)} checks passed")
    return 0 if ok == len(order) else 1


if __name__ == "__main__":
    raise SystemExit(main())
