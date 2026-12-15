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


BADGES = '![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white) ![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime%20Web-5C2D91?logo=webassembly&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black) ![Playwright](https://img.shields.io/badge/Playwright-2EAD33?logo=playwright&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white) ![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-222222?logo=githubpages&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)'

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
         f"[![CI]({CI}/badge.svg)]({CI}) " + BADGES, "",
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
         "[TL;DR](#tldr) · [At a glance](#project-at-a-glance) · [Results](#results-at-a-glance) · [The problem](#the-problem) · "
         "[How it works](#how-it-works) · [Skills](#skills-demonstrated) · [Status](#status) · [Limitations](#limitations-and-what-i-would-do-next) · "
         "[Run it](#run-locally) · [Author](#author)", "",
         "## TL;DR", "",
         "- **Problem:** factories have thousands of images of good parts and very few of defects, parts often reach the camera at "
         "different angles, and a score on its own does not tell the line what to do with a part.",
         f"- **Built end to end:** PatchCore reproduced from the paper, {v.n_candidates} pre-registered ideas for handling many "
         "angles, conformal thresholds that accept, reject or send a part to a person, a single test on real photos, and an ONNX "
         "model that runs on the visitor's own device, with an independent verifier for every phase in CI.",
         f"- **Reproduced first:** {v.mvtec} mean image AUROC on MVTec AD, against {v.mvtec_paper} in the paper.",
         f"- **A controlled miss rate, at a price:** {v.miss} of defective test parts were accepted for a target of {v.alpha}, but "
         f"{v.good_reject} of good parts were rejected, so with the assumed costs a person checking every part is cheaper.",
         f"- **Renders to real photos:** the score fell from {v.render} to {v.real}, and a simple drift check flagged the change "
         "before any defect label was needed.", "",
         f"The honest summary: the method is built correctly and missed defects stayed close to the target ({v.miss} against "
         f"{v.alpha}, a difference that could be chance), but the "
         "detector underneath is not yet good enough for a real line. The value of the project is knowing exactly where and why.", "",
         "## Project at a glance", "",
         "| | |", "|---|---|",
         "| **What it does** | Learns what good parts look like from images of good parts only, draws a heatmap of what looks "
         "wrong, and turns the score into accept, send to a person, or reject |",
         f"| **Data** | MVTec AD ({v.mvtec_classes} categories, fixed camera) to check the method; MAD-Sim ({v.toys} toy "
         f"assemblies, {v.train_views} good training views each, many angles) to test it; MAD-Real ({v.real_good} good and "
         f"{v.real_defects} defective photos of {v.real_toys} toys) for the move to real photos. Every archive is checked "
         "against committed checksums |",
         "| **Computer vision** | PatchCore: WideResNet-50 patch features and a memory of good patches; DINOv2 features, rotated "
         "training views and similar-angle memory tried as alternatives |",
         "| **Statistics** | Rank-based AUROC, paired bootstrap intervals, Holm correction for several comparisons, conformal risk "
         "control for the miss rate, Clopper-Pearson intervals and a Kolmogorov-Smirnov drift check |",
         "| **Decision analysis** | Two thresholds, a planned review capacity, and a cost model with assumed costs that compares "
         "this rule with a single threshold and with a person checking every part |",
         f"| **Deployment** | The network and the nearest-patch search exported as one ONNX file and run on the visitor's device "
         f"with onnxruntime-web; a smaller INT8 version was tested and rejected by a rule set in advance; page and Python agree on "
         f"{v.demo_same} of {v.demo_images} checked images |",
         "| **Engineering** | Rules committed to git before the data they govern, a verifier per phase that recomputes every "
         "number by a second route, pytest, GitHub Actions, and a README generated from the results files and checked for "
         "typed numbers, broken links and overclaims |", "",
         "## Results at a glance", "",
         "| What | Result | Compared with |", "|---|---|---|",
         f"| Reproduction on MVTec AD | {v.mvtec} mean image AUROC | {v.mvtec_paper} in the PatchCore paper |",
         f"| Many angles, MAD-Sim (selection images) | PatchCore {v.b1} ({v.b1_ci}) | naive baseline {v.b0}; best of "
         f"{v.n_candidates} ideas {v.C3}, Holm-adjusted p {v.C3_holm}, not adopted |",
         f"| Many angles, unseen test images | {v.test_auroc} image AUROC ({v.test_auroc_ci}) | |",
         f"| Defective parts accepted | {v.miss} ({v.miss_ci}) | target {v.alpha}, fixed before the test |",
         f"| Good parts rejected | {v.good_reject} | no target was set |",
         f"| Parts sent to a person | {v.review} | planned capacity {v.capacity} |",
         f"| Cost per 1,000 parts (assumed costs) | {v.cost1000_three_way} | {v.cost1000_human_all} if a person checks every part |",
         f"| Real photos, pooled image AUROC | {v.real} ({v.real_ci}) | {v.render} ({v.render_ci}) on renders of the same toys |",
         f"| Smaller INT8 model | changed {v.int8_changed} of decisions, not shipped | limit of {v.int8_limit} set before export |",
         f"| Browser against Python | same decision on {v.demo_same} of {v.demo_images} images | |", "",
         "Every number on this page is generated from the results files and checked on every push; the main scores and rates "
         "are recomputed by independent code. "
         "Full results with their source files: [docs/RESULTS.md](docs/RESULTS.md).", "",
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
          "```mermaid", "flowchart LR", "    A[Image] --> B[WideResNet-50 features<br/>one vector per patch]",
          "    B --> C[Distance to the nearest patch<br/>in a memory of good parts]", "    C --> D[Heatmap and image score]",
          "    D --> E{Two thresholds}", "    E -->|low score| F[Accept]", "    E -->|in between| G[Send to a person]",
          "    E -->|high score| H[Reject]", "```", "",
          "1. **Features:** a pretrained network turns each small patch of the image into a list of numbers.",
          "2. **Memory of good parts:** the patches of the good training images are stored; a new patch is scored by its distance "
          "to the closest stored one, which gives the heatmap, and the worst patch gives the image score.",
          "3. **Decision:** a low threshold, set with conformal risk control on defective calibration images, keeps missed defects "
          "near the target; a second, higher threshold separates parts to reject from parts to send to a person.",
          "4. **Drift check:** a Kolmogorov-Smirnov test compares the scores of new good parts with those of the good parts the "
          "thresholds were set on; on the real photos it flagged the change.",
          "5. **Deployment:** the network and the memory search run as one ONNX file on the visitor's device, with no server and "
          "no upload.", "",
          "## What makes this trustworthy", "",
          "- **Rules first.** Metrics, candidate methods, thresholds and pass marks were committed to git ([prereg/](prereg)) before "
          "the data they apply to was opened.",
          "- **Test data opened once.** The thresholds and the model were frozen before the test images and the real photos were scored.",
          "- **Everything checked twice.** Each phase has a verification script that recomputes its numbers a different way, and CI "
          "runs the parts that need no data.",
          "- **Honest about misses.** The review share went over its planned capacity, the INT8 model failed its own rule and the "
          "real photos broke the thresholds; all three are published as they came out.",
          "- **No typed results.** This README is generated from the results files, and CI fails if it contains a number the "
          "results do not, a broken link or an overclaim.", "",
          "## Skills demonstrated", "",
          "Computer vision and anomaly detection · Model evaluation and statistics · Experiment design and pre-registration · "
          "Decision analysis under uncertainty · Quality control and inspection · Drift monitoring · Model export and on-device "
          "inference (ONNX, WebAssembly) · Reproducible research · Automated testing and CI/CD (pytest, GitHub Actions)", "",
          "| Job function | What this project shows | Proof |", "|---|---|---|",
          "| Quality analytics | Turning a defect score into accept, send to a person or reject, with a controlled miss rate, a "
          "review capacity and a cost per 1,000 parts | [vdi/decide.py](vdi/decide.py) · [docs/DECISIONS.md](docs/DECISIONS.md) |",
          "| Data science and statistics | Paired bootstrap, Holm correction, conformal risk control, Clopper-Pearson intervals, "
          "rank-based AUROC | [vdi/stats.py](vdi/stats.py) · [vdi/metrics.py](vdi/metrics.py) |",
          "| Machine learning and computer vision | PatchCore written from the paper and reproduced within a tolerance fixed in "
          "advance; feature extractors compared | [vdi/patchcore.py](vdi/patchcore.py) · [vdi/features.py](vdi/features.py) · "
          "[docs/REPRODUCTION.md](docs/REPRODUCTION.md) |",
          "| Experiment design | Candidates and the decision rule named before scoring; separate selection, calibration and test "
          "images; test images opened once | [prereg/](prereg) · [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md) |",
          "| Model monitoring | A drift check on good parts that flagged the move from renders to real photos | "
          "[docs/SIM_TO_REAL.md](docs/SIM_TO_REAL.md) |",
          "| Deployment | ONNX export, an INT8 rule set before export, and the model running in a web page checked against "
          "Python | [vdi/export.py](vdi/export.py) · [web/app.js](web/app.js) · [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |",
          "| Operations and product thinking | Comparing the rule with a person checking every part, and what a factory would "
          "need before using it | [docs/CASE_STUDY.md](docs/CASE_STUDY.md) |",
          "| Engineering practice | A verifier per phase, documents generated from results, planted-error tests in CI | "
          "[.github/workflows/ci.yml](.github/workflows/ci.yml) · [scripts/verify_phase9.py](scripts/verify_phase9.py) · "
          "[writeup/report_phase9.py](writeup/report_phase9.py) |", "",
          "## Status", "",
          "| Phase | State |", "|---|---|",
          "| Phase 0 Data | Done: three datasets downloaded and checked against committed checksums, licenses recorded; "
          "[datasets](docs/DATASETS.md) |",
          "| Phase 1 Exploration | Done: camera angles and defect sizes explored, and the selection, calibration and test split "
          "committed before any model ran; [findings](docs/EDA_FINDINGS.md) |",
          f"| Phase 2 Reproduction | Done: my PatchCore {v.mvtec} on MVTec AD against {v.mvtec_paper} in the paper; "
          "[reproduction](docs/REPRODUCTION.md) |",
          f"| Phase 3 Baselines | Done: naive baseline {v.b0} and PatchCore {v.b1} on {v.toys} multi-angle toys; "
          "[baselines](docs/BASELINES.md) |",
          f"| Phase 4 Angles | Done: {v.n_candidates} pre-registered ideas, none adopted after Holm correction; "
          "[model selection](docs/MODEL_SELECTION.md) |",
          f"| Phase 5 Decisions | Done: test images opened once; {v.miss} of defects missed for a {v.alpha} target, {v.good_reject} "
          f"of good parts rejected, {v.review} sent to a person against {v.capacity} planned; [decisions](docs/DECISIONS.md) |",
          f"| Phase 6 Real photos | Done: {v.real} on real photos against {v.render} on renders, every photo rejected, drift "
          "flagged; [sim to real](docs/SIM_TO_REAL.md) |",
          f"| Phase 7 Deployment | Done: one ONNX file; INT8 changed {v.int8_changed} of decisions against a {v.int8_limit} limit, "
          "so the full-precision model shipped; [deployment](docs/DEPLOYMENT.md) |",
          f"| Phase 8 Browser demo | Done: the [live demo]({url}) runs on the visitor's device and agrees with Python on "
          f"{v.demo_same} of {v.demo_images} images; [demo](docs/DEMO.md) |",
          "| Phase 9 Write-up | Done: this README, the case study, results and release notes, generated from the results files and "
          "checked by an independent verifier; [results](docs/RESULTS.md) |", "",
          "## Limitations and what I would do next", ""] + limitations(v)
    L += ["", "**Next:** collect good images from a real line and build the memory from those, fix the camera angle where "
          "possible, calibrate on real defects, start beside the inspectors as a ranking aid instead of rejecting parts, and "
          "watch the scores of good parts from day one. Details in the [case study](docs/CASE_STUDY.md).", "",
          "## Run locally", "", "Python 3.14, CPU only. Tests and checks that need no data:", "",
          "```bash", "python -m venv .venv && . .venv/bin/activate  # Windows: .venv\\Scripts\\activate",
          "pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu",
          "pip install -r requirements-lock.txt", "pytest -q", "python -m scripts.verify_phase8 --no-data",
          "python -m scripts.verify_phase9", "```", "",
          "CI runs this block exactly as written on a fresh runner. It also runs every other check that needs no data:", "",
          "```bash", "python -m scripts.verify_phase0 --no-data", "python -m scripts.verify_phase1 --no-data",
          "python -m scripts.verify_phase2 --no-data", "python -m scripts.verify_phase3 --no-data",
          "python -m scripts.verify_phase4 --no-data", "python -m scripts.verify_phase5 --no-data",
          "python -m scripts.verify_phase6 --no-data", "python -m scripts.report_phase6 --check",
          "python -m scripts.verify_phase7 --no-data", "python -m scripts.report_phase7 --check",
          "python -m scripts.build_web --check", "python -m scripts.report_phase8 --check",
          "python -m writeup.report_phase9 --check", "```", "",
          "To rebuild from the datasets (about 8 GB; non-commercial licenses, see [docs/DATASETS.md](docs/DATASETS.md)):", "",
          "```bash", "python -m scripts.download_data  # checks every archive against data/checksums.sha256; if a link moves, it names the official page",
          "python -m scripts.verify_phase0  # independent recount and re-hash", "```", "",
          "## Repository", "",
          "| Folder | What is in it |", "|---|---|",
          "| [vdi/](vdi) | The library: features, PatchCore, metrics, decisions, export |",
          "| [prereg/](prereg) | Rules committed before the results they govern |",
          "| [scripts/](scripts) | Run, report and verify scripts for each phase |",
          "| [results/](results) | Small result files every number comes from |",
          "| [docs/](docs/README.md) | Reports, case study, learning log |",
          "| [notebooks/](notebooks) | One notebook per phase, with what I learned |",
          "| [web/](web) | The browser demo |",
          "| [writeup/](writeup) | The facts and the renderer that write this README and the docs |",
          "| [tests/](tests) | pytest suite, including a check that every document is current |",
          f"| [models/](models) | The frozen model settings; the model files are on [Hugging Face]({HF}) |",
          "| [data/](data) | Dataset checksums; the images are downloaded, not committed |",
          "| [.github/](.github) | CI and GitHub Pages workflows |", "",
          "## How this was built", "",
          "Built with Claude Code as a coding assistant. I set the goals, chose between the options at each phase and reviewed "
          "every rule and published claim; the verification scripts re-check the numbers.", "",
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
