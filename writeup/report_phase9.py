"""Phase 9: render README.md, the case study, the results page, the release notes and the docs index from writeup/facts.py.

Run:  python -m writeup.report_phase9            (write)
      python -m writeup.report_phase9 --check    (exit 1 if any file is out of date)
No result is typed here: numbers come from facts(); the text around them is checked by scripts/verify_phase9.py.
"""
from __future__ import annotations

import argparse

from writeup.facts import ROOT, facts
from writeup.labels import DOCS, GROUPS, LABELS, NOTEBOOKS

REPO = "https://github.com/krishna6116/Visual-Defect-Inspection"
CI = f"{REPO}/actions/workflows/ci.yml"
LINKEDIN = "https://www.linkedin.com/in/krishnakumar-balasundaram-3a92b6422"
HF = "https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo"


WORDS = {"2": "two", "3": "three", "4": "four", "5": "five"}


class V:
    """v.name -> the published text of a fact."""

    def __init__(self):
        self.all = facts()

    def __getattr__(self, k):
        return self.all[k].text


def _url() -> str:
    return (ROOT / "docs/app_url.txt").read_text().strip()


def results_table(v) -> list[str]:
    cand = (("C1", "DINOv2 features instead of WideResNet-50"), ("C2", "Memory also holds rotated training views"),
            ("C3", "Compare only with training views from a similar angle"), ("C4", "C1 and C3 combined"))
    return ["| Method | Image AUROC (95% interval) | Difference from PatchCore (95% interval) | Holm-adjusted p |", "|---|---|---|---|",
            f"| Naive: difference from the most similar good image | {v.b0} ({v.b0_ci}) | | |",
            f"| **PatchCore (kept)** | **{v.b1}** ({v.b1_ci}) | reference | |"] + [
            f"| {name} ({k}) | {getattr(v, k)} ({getattr(v, k + '_ci')}) | {getattr(v, k + '_diff')} ({getattr(v, k + '_diff_ci')}) "
            f"| {getattr(v, k + '_holm')} |" for k, name in cand]


def limitations(v) -> list[str]:
    return [f"- **It rejects most good parts.** Keeping missed defects near {v.alpha} with this detector means {v.good_reject} of good "
            "parts are rejected. The ranking underneath the thresholds is not good enough yet.",
            "- **It learned from computer renders only.** On real photos of the same toys the thresholds do not transfer. A real line "
            "would need its own good images and a fresh calibration.",
            f"- **The real-photo test set is small:** {v.real_good} good and {v.real_defects} defective photos, so its interval is wide.",
            f"- **The miss-rate target is pooled over all toys,** not promised for each one: {v.worst_toy_miss} of the defects of one toy "
            f"({v.worst_toy}) were accepted. It is an average, and it assumes new parts look like the calibration parts.",
            f"- **Human review went over capacity:** {v.review} of parts on the test images against a planned {v.capacity}. Only the miss "
            "rate has a statistical guarantee.",
            f"- **Costs and the {v.mix} defect share are assumptions,** not factory data, and reviewers are assumed to be always right.",
            "- **The datasets are non-commercial** (CC BY-NC-SA 4.0), so this is a study project, not a product or a certified "
            "inspection system."]


def readme(v) -> str:
    url = _url()
    L = ["# Visual Defect Inspection", "",
         "A visual inspector that learns from images of good parts only, marks what looks wrong, and decides whether to accept, "
         "reject or ask a person.", "",
         f"[![CI]({CI}/badge.svg)]({CI})", "",
         f"**[▶ Try the demo]({url})** (runs in your browser, no upload, about {v.mb_first} on first load) · "
         "[Case study](docs/CASE_STUDY.md) · [All results](docs/RESULTS.md) · [Docs](docs/README.md)", "",
         "![The demo: choosing a toy, then a sample image, and reading the heatmap and the decision](docs/figures/phase9/demo.gif)", "",
         f"- **Finding defects from many angles:** {v.test_auroc} image AUROC on unseen images ({v.test_auroc_ci}), where 100 is "
         "perfect and 50 is a coin flip.",
         f"- **Missed defects:** {v.miss} on unseen images, for a target of {v.alpha}. The price: {v.good_reject} of good parts were "
         "rejected too.",
         f"- **Real photos:** the score fell from {v.render} on renders to {v.real}, and every photo was rejected.", "",
         "**Tech stack:** Python · PyTorch · PatchCore · DINOv2 · scikit-learn · ONNX Runtime · onnxruntime-web (WebAssembly) · "
         "JavaScript · Playwright · pytest · GitHub Actions", "",
         "## The problem", "",
         "Factories have thousands of images of good parts and very few of defects, so a normal classifier has little to learn from. "
         "Anomaly detection turns the question around: learn what good looks like and flag everything else.", "",
         "That works well when every part is photographed from the same side. This project asks three harder questions:", "",
         "1. What happens when parts arrive at many different angles?",
         "2. Can a score become a decision with a controlled rate of missed defects?",
         "3. Does a model trained on computer renders still work on real photos?", "",
         "## Results", "",
         f"**Step 1: is the method built correctly?** My PatchCore scores {v.mvtec} mean image AUROC on MVTec AD, the standard "
         f"fixed-angle benchmark. The paper reports {v.mvtec_paper}.", "",
         f"**Step 2: many angles.** On {v.toys} toy assemblies seen from many angles, the same method drops to {v.b1}. I tested "
         f"{v.n_candidates} ideas to fix that, all named before any was scored:", ""]
    L += results_table(v)
    L += ["", f"None beat PatchCore after correcting for {v.n_candidates} comparisons, so PatchCore was kept. (Measured on the images "
          "set aside for choosing a method. The last column is a p-value corrected for testing several ideas: small means convincing.)", "",
          "**Step 3: decisions.** Two thresholds turn the score into accept, reject or send to a person. They were fixed before the "
          "test images were opened, once:", "",
          "| On unseen test images | Result | Plan |", "|---|---|---|",
          f"| Defective parts accepted | {v.miss} ({v.misses} of {v.test_defects}) | at most {v.alpha} |",
          f"| Good parts rejected | {v.good_reject} | no target was set |",
          f"| Parts sent to a person | {v.review} | at most {v.capacity} |",
          f"| Cost per 1,000 parts, this rule (assumed costs) | {v.cost1000_three_way} | |",
          f"| Cost per 1,000 parts, a person checks every part | {v.cost1000_human_all} | |", "",
          "At this detector quality, checking every part by hand is cheaper. The target for missed defects is within reach, but only "
          "by throwing away good parts.", "",
          f"**Step 4: real photos, opened once.** On {v.real_toys} of the toys the score fell from {v.render} ({v.render_ci}) on "
          f"renders to {v.real} ({v.real_ci}) on photos. All {v.real_good} good and all {v.real_defects} defective photos were "
          "rejected. (The photos show no burrs, so burrs are left out of the render score too.) A simple drift check flagged the change, which is how a real line would know to recalibrate.", "",
          f"**Step 5: deployment.** The smaller INT8 model ({v.mb_int8} instead of {v.mb_float}) changed {v.int8_changed} of "
          f"decisions, over the {v.int8_limit} limit I had set, so it was not shipped. The full-precision model runs in the browser "
          f"and gave the same decision as Python on all {v.demo_images} checked images.", "",
          "## How it works", "",
          "```mermaid", "flowchart LR", "  A[Image] --> B[WideResNet-50 features<br/>one vector per patch]",
          "  B --> C[Distance to the nearest patch<br/>in a memory of good parts]", "  C --> D[Heatmap and image score]",
          "  D --> E{Two thresholds}", "  E -->|low score| F[Accept]", "  E -->|in between| G[Send to a person]",
          "  E -->|high score| H[Reject]", "```", "",
          "How I kept the results honest:", "",
          "- **Rules first.** Metrics, candidate methods, thresholds and pass marks were committed to git ([prereg/](prereg)) before "
          "the data they apply to was opened.",
          "- **Test data opened once.** The thresholds and the model were frozen before the test images and the real photos were scored.",
          "- **Everything checked twice.** Each phase has a verification script that recomputes its numbers a different way, and CI "
          "runs the parts that need no data.",
          "- **No typed results.** This README is generated from the results files.", "",
          "## Limitations", ""] + limitations(v)
    L += ["", "## Run locally", "", "Python 3.14, CPU only. Tests and checks that need no data:", "",
          "```bash", "python -m venv .venv && . .venv/bin/activate   # Windows: .venv\\Scripts\\activate",
          "pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu",
          "pip install -r requirements-lock.txt", "pytest -q", "python -m scripts.verify_phase8 --no-data",
          "python -m scripts.verify_phase9", "```", "",
          "To rebuild from the datasets (about 8 GB; non-commercial licenses, see [docs/DATASETS.md](docs/DATASETS.md)):", "",
          "```bash", "python -m scripts.download_data      # checks every archive against data/checksums.sha256",
          "python -m scripts.verify_phase0      # independent recount and re-hash", "```", "",
          "## Repository", "",
          "| Folder | What is in it |", "|---|---|",
          "| [vdi/](vdi) | The library: features, PatchCore, metrics, decisions, export |",
          "| [prereg/](prereg) | Rules committed before the results they govern |",
          "| [scripts/](scripts) | Run, report and verify scripts for each phase |",
          "| [results/](results) | Small result files every number comes from |",
          "| [docs/](docs/README.md) | Reports, case study, learning log |",
          "| [notebooks/](notebooks) | One notebook per phase, with what I learned |",
          "| [web/](web) | The browser demo |", "",
          "## Author", "",
          "**Krishnakumar Balasundaram**, MS Business Analytics candidate at the Isenberg School of Management, UMass Amherst "
          "(expected May 2028). B.E. Mechanical Engineering, with industry experience in production, quality control and operations "
          "analytics in manufacturing.", "",
          f"[LinkedIn]({LINKEDIN}) · [GitHub](https://github.com/krishna6116) · [Live demo]({url}) · [Case study](docs/CASE_STUDY.md)", "",
          "Open to Summer 2027 internships in data analytics, operations and supply chain analytics, quality analytics, healthcare "
          "analytics and AI product roles.", "",
          "## License and credits", "",
          "Code: MIT, see [LICENSE](LICENSE). The sample images in `web/samples/`, the figures made from dataset images and the "
          f"[model files]({HF}) are derived from the datasets and stay under CC BY-NC-SA 4.0 (non-commercial). Data: MVTec AD "
          "(Bergmann et al.), MAD-Sim and MAD-Real (Zhou et al., PAD, NeurIPS 2023). Method: PatchCore (Roth et al., CVPR 2022)."]
    return "\n".join(L) + "\n"


def case_study(v) -> str:
    url = _url()
    L = ["# Case study: an inspector that only ever sees good parts", "",
         f"*Krishnakumar Balasundaram · [live demo]({url}) · [code]({REPO}) · [all results](RESULTS.md)*", "",
         "## In short", "",
         "I built a visual inspector that learns from good parts only and tested it under conditions closer to a real line: many "
         f"angles, decisions with consequences, and real photos. It missed {v.miss} of defects for a target of {v.alpha}, but only by "
         f"rejecting {v.good_reject} of good parts, and its thresholds did not survive the move from renders to photos. The useful "
         "result is knowing where and why it fails, because every rule was fixed before the data was opened.", "",
         "## The problem", "",
         "On a production line, good parts are everywhere and defects are rare and varied. Anomaly detection fits that: learn what "
         "good looks like, then flag what does not. On the standard benchmark, MVTec AD, this is close to solved. But there each part "
         "is photographed from a fixed position. I wanted to know what happens when it is not.", "",
         "## Step 1: earn the right to compare", "",
         "PatchCore turns each small patch of an image into a list of numbers using a pretrained network, remembers the patches of "
         "good parts, and scores a new patch by its distance to the closest remembered one. I wrote it from the paper and its "
         f"published settings, and fixed a tolerance first. Mean image AUROC over {v.mvtec_classes} categories: {v.mvtec}, against "
         f"{v.mvtec_paper} in the paper. Without this step, a low score later could simply have been a bug.", "",
         "## Step 2: what many angles do", "",
         f"MAD-Sim has {v.toys} toy assemblies, each with {v.train_views} good training views. PatchCore falls to {v.b1} ({v.b1_ci}). "
         f"The dataset's authors report {v.authors} for their own run, so the drop is not specific to my code.", "",
         "Two things can go wrong. A good patch seen from a new angle can be far from everything in memory, which raises a false "
         "alarm. And a part with a piece missing can still look normal patch by patch, because some other angle had a similar patch. "
         f"By defect type, stains are found well ({v.b1_Stains}), missing pieces ({v.b1_Missing}) and burrs ({v.b1_Burrs}) are not.", "",
         f"## Step 3: {WORDS[v.n_candidates]} ideas, no winner", "",
         "I wrote down the candidates, the metric and the decision rule before scoring any of them:", ""]
    L += results_table(v)
    L += ["", "![Each candidate against PatchCore, with intervals](figures/phase4/candidates.png)", "",
          f"Some ideas helped a particular defect. DINOv2 features raised burrs from {v.b1_Burrs} to {v.C1_Burrs}, and comparing with "
          f"similar angles raised missing pieces from {v.b1_Missing} to {v.C3_Missing}. Both lost ground elsewhere. The best candidate "
          f"was ahead by {v.C3_diff} points with an interval of {v.C3_diff_ci}. It would have been easy to call that an improvement. "
          "The rule said no, so PatchCore stayed.", "",
          "## Step 4: from a score to a decision", "",
          "A score is not a decision. Two thresholds split parts into accept, send to a person, and reject. The low one matters most, "
          f"because a defective part below it gets shipped. I set it with conformal risk control on {v.cal_defects} defective "
          "calibration images, a method that keeps the average miss rate at or below a chosen level as long as new parts resemble the "
          f"calibration parts. The level was {v.alpha}.", "",
          "Then I opened the test images, once:", "",
          f"- **Detection:** {v.test_auroc} image AUROC ({v.test_auroc_ci}).",
          f"- **Missed defects:** {v.misses} of {v.test_defects}, or {v.miss} (95% interval {v.miss_ci}). That is slightly above the "
          f"{v.alpha} target and consistent with it.",
          f"- **Good parts:** only {v.good_accept} accepted and {v.good_reject} rejected.",
          f"- **Human review:** {v.review} of parts, over the {v.capacity} capacity. Only {v.cal_good} good calibration images were "
          "available to set that threshold.", "",
          f"I priced it with assumed costs (a missed defect {v.cost_miss}, a scrapped good part {v.cost_scrap_good}, one review "
          f"{v.cost_review}) at an assumed {v.mix} defect share:", "",
          "| Policy | Cost per 1,000 parts (95% interval) |", "|---|---|",
          f"| Accept / person / reject (this project) | {v.cost1000_three_way} ({v.cost1000_three_way_ci}) |",
          f"| One threshold, no person | {v.cost1000_single_threshold} ({v.cost1000_single_threshold_ci}) |",
          f"| A person checks every part | {v.cost1000_human_all} |", "",
          "The rule beats a single threshold, but checking every part by hand is far cheaper. A guarantee does not make a weak "
          "detector useful; it moves the errors from the customer to the scrap bin.", "",
          "## Step 5: real photos", "",
          f"The last test used {v.real_good} good and {v.real_defects} defective real photos of {v.real_toys} of the toys. The model "
          "and thresholds were frozen and the protocol was committed before the archive was unpacked.", "",
          "| | Renders, same toys | Real photos |", "|---|---|---|",
          f"| Pooled image AUROC (95% interval) | {v.render} ({v.render_ci}) | {v.real} ({v.real_ci}) |", "",
          "No real photo shows burrs, so burrs are left out of the render score as well.", "",
          "Every photo, good or defective, scored above the reject threshold. No defect was missed, but only because nothing was "
          "accepted.", "",
          "![Score shift from renders to real photos](figures/phase6/score_shift.png)", "",
          "The photos look unusual to a memory that holds only renders, whether or not the part is defective. A drift check on good "
          f"parts separated photos from renders completely (Kolmogorov-Smirnov D = {v.ks}), so a simple monitor would have raised the "
          f"alarm. Rebuilding the memory from real good photos gave {v.real_bank} ({v.real_bank_ci}). That overlaps the first result, "
          "so the move from renders to photos explains the broken thresholds but not the weak ranking.", "",
          "## Step 6: shipping it", "",
          "The whole inspector, network and nearest-patch search, became one ONNX file.", "",
          "| Version | Network file | Time per image (one thread, laptop on battery) |", "|---|---|---|",
          f"| PyTorch | | {v.ms_torch} |", f"| ONNX, full precision (shipped) | {v.mb_float} | {v.ms_float} |",
          f"| ONNX, INT8 | {v.mb_int8} | {v.ms_int8} |", "",
          f"INT8 was smaller and faster, but it changed {v.int8_count} decisions ({v.int8_changed}). My limit was {v.int8_limit}, set "
          "before any export, so the full-precision model shipped.", "",
          f"The demo runs that file on the visitor's own device: no server and no upload. On {v.demo_images} checked images the page "
          f"and Python agreed on every decision, with scores at most {v.demo_diff} apart.", "",
          "## What I would do with a factory's own camera", "",
          "1. **Collect good images from the real line first,** across shifts and lighting, and build the memory from those.",
          "2. **Fix the angle where possible.** The same method is near perfect on fixed views, so a simple fixture may be worth more "
          "than a better model.",
          f"3. **Calibrate on real defects,** and count them first. A {v.alpha} target needs at least {v.min_cal} defective examples.",
          "4. **Start beside the inspectors,** ranking parts for attention instead of rejecting them.",
          "5. **Monitor the scores of good parts** from day one and recalibrate when they drift.", "",
          "## Limitations", ""] + limitations(v)
    L += ["", "## What I learned", "",
          "- Reproducing a published number first is what makes every later comparison believable.",
          "- A rule written in advance matters most when a result is tempting but not quite good enough.",
          "- A statistical guarantee is only as useful as the model under it, and only lasts while new data looks like the "
          "calibration data."]
    return "\n".join(L) + "\n"


def results_doc(v) -> str:
    L = ["# Results", "",
         "Every published number with its unit and the file it comes from, generated by `python -m writeup.report_phase9`. "
         "`python -m scripts.verify_phase9` recomputes them independently. Image AUROC is in percent: 100 is perfect, 50 is chance. "
         "Intervals are 95%.", ""]
    for title, names in GROUPS:
        L += [f"## {title}", "", "| What | Value | Unit | Source |", "|---|---|---|---|"]
        L += [f"| {LABELS[n]} | {v.all[n].text} | {v.all[n].unit} | `{v.all[n].source}` |" for n in names]
        L.append("")
    return "\n".join(L).rstrip() + "\n"


def release_notes(v) -> str:
    L = ["# Visual Defect Inspection v1.0.0", "",
         f"First release: a visual inspector trained on good parts only, tested across angles and on real photos, with a "
         f"[browser demo]({_url()}).", "",
         "## What is in it", "",
         f"- **PatchCore reproduced:** {v.mvtec} mean image AUROC on MVTec AD (paper {v.mvtec_paper}).",
         f"- **{v.n_candidates} pre-registered ideas for handling angles:** none beat PatchCore ({v.b1} on {v.toys} multi-angle toys) "
         "after Holm correction, so it was kept.",
         f"- **Accept / send to a person / reject decisions:** {v.miss} of defective test parts missed for a target of {v.alpha}, while "
         f"{v.good_reject} of good parts were rejected.",
         f"- **One test on real photos:** {v.real} image AUROC against {v.render} on renders of the same toys; every photo was rejected.",
         f"- **Browser demo of all {v.toys} toys:** the full-precision model on the visitor's device. INT8 changed {v.int8_changed} of "
         f"decisions (limit {v.int8_limit}) and was not shipped.",
         "- **An independent verification script for every phase.**", "",
         "## Known limitations", ""] + limitations(v)
    L += ["", "## Files", "",
          "- `demo.webm`: a captioned screen recording of the live demo, about 90 seconds, no sound.",
          f"- Model files are on [Hugging Face]({HF}), not in this release.", "",
          "Code is MIT. Sample images and model files are derived from MAD-Sim and stay under CC BY-NC-SA 4.0."]
    return "\n".join(L) + "\n"


def docs_index(v) -> str:
    L = ["# Documentation", "", "Reports are generated from the results files, so their numbers match the code.", ""]
    for title, items in DOCS:
        L += [f"## {title}", ""] + [f"- [{f}]({f}): {d}" for f, d in items] + [""]
    L += ["## Notebooks", "", "Each ends with a table of what was done, why, and what it changed.", ""]
    L += [f"- [{f}](../notebooks/{f}): {d}" for f, d in NOTEBOOKS]
    return "\n".join(L) + "\n"


FILES = {"README.md": readme, "docs/CASE_STUDY.md": case_study, "docs/RESULTS.md": results_doc,
         "docs/RELEASE_NOTES.md": release_notes, "docs/README.md": docs_index}


def render() -> dict[str, str]:
    v = V()
    return {k: fn(v) for k, fn in FILES.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    stale = []
    for rel, text in render().items():
        p = ROOT / rel
        if args.check:
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                stale.append(rel)
        else:
            p.write_text(text, encoding="utf-8", newline="\n")
            print("Wrote", rel)
    if args.check:
        print("Write-up is up to date." if not stale else
              "Out of date: " + ", ".join(stale) + " (run python -m writeup.report_phase9)")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
