# Visual Defect Inspection

A visual inspector that learns from images of good parts only, marks what looks wrong, and decides whether to accept, reject or ask a person.

[![CI](https://github.com/krishna6116/Visual-Defect-Inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna6116/Visual-Defect-Inspection/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white) ![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime%20Web-5C2D91?logo=webassembly&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black) ![Playwright](https://img.shields.io/badge/Playwright-2EAD33?logo=playwright&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white) ![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-222222?logo=githubpages&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)

**[▶ Try the demo](https://krishna6116.github.io/Visual-Defect-Inspection/)** (runs in your browser, no upload, about 167 MB on first load) · [Case study](docs/CASE_STUDY.md) · [All results](docs/RESULTS.md) · [Docs](docs/README.md)

![The demo: choosing a toy, then a sample image, and reading the heatmap and the decision](docs/figures/phase9/demo.gif)

- **Finding defects from many angles:** 78.9 image AUROC on unseen images (76.4 to 81.4), where 100 is perfect and 50 is a coin flip.
- **Missed defects:** 1.05% on unseen images, for a target of 1%. The price: 81.2% of good parts were rejected too.
- **Real photos:** the score fell from 83.8 on renders to 59.5, and every photo was rejected.

**Tech stack:** Python · PyTorch · PatchCore · DINOv2 · scikit-learn · ONNX Runtime · onnxruntime-web (WebAssembly) · JavaScript · Playwright · pytest · GitHub Actions

[TL;DR](#tldr) · [At a glance](#project-at-a-glance) · [Results](#results-at-a-glance) · [The problem](#the-problem) · [How it works](#how-it-works) · [Skills](#skills-demonstrated) · [Status](#status) · [Limitations](#limitations-and-what-i-would-do-next) · [Run it](#run-locally) · [Author](#author)

## TL;DR

- **Problem:** factories have thousands of images of good parts and very few of defects, parts often reach the camera at different angles, and a score on its own does not tell the line what to do with a part.
- **Built end to end:** PatchCore reproduced from the paper, 4 pre-registered ideas for handling many angles, conformal thresholds that accept, reject or send a part to a person, a single test on real photos, and an ONNX model that runs on the visitor's own device, with an independent verifier for every phase in CI.
- **Reproduced first:** 99.02 mean image AUROC on MVTec AD, against 99.0 in the paper.
- **A controlled miss rate, at a price:** 1.05% of defective test parts were accepted for a target of 1%, but 81.2% of good parts were rejected, so with the assumed costs a person checking every part is cheaper.
- **Renders to real photos:** the score fell from 83.8 to 59.5, and a simple drift check flagged the change before any defect label was needed.

The honest summary: the method is built correctly and missed defects stayed close to the target (1.05% against 1%, a difference that could be chance), but the detector underneath is not yet good enough for a real line. The value of the project is knowing exactly where and why.

## Project at a glance

| | |
|---|---|
| **What it does** | Learns what good parts look like from images of good parts only, draws a heatmap of what looks wrong, and turns the score into accept, send to a person, or reject |
| **Data** | MVTec AD (15 categories, fixed camera) to check the method; MAD-Sim (20 toy assemblies, 210 good training views each, many angles) to test it; MAD-Real (50 good and 221 defective photos of 10 toys) for the move to real photos. Every archive is checked against committed checksums |
| **Computer vision** | PatchCore: WideResNet-50 patch features and a memory of good patches; DINOv2 features, rotated training views and similar-angle memory tried as alternatives |
| **Statistics** | Rank-based AUROC, paired bootstrap intervals, Holm correction for several comparisons, conformal risk control for the miss rate, Clopper-Pearson intervals and a Kolmogorov-Smirnov drift check |
| **Decision analysis** | Two thresholds, a planned review capacity, and a cost model with assumed costs that compares this rule with a single threshold and with a person checking every part |
| **Deployment** | The network and the nearest-patch search exported as one ONNX file and run on the visitor's device with onnxruntime-web; a smaller INT8 version was tested and rejected by a rule set in advance; page and Python agree on 39 of 39 checked images |
| **Engineering** | Rules committed to git before the data they govern, a verifier per phase that recomputes every number by a second route, pytest, GitHub Actions, and a README generated from the results files and checked for typed numbers, broken links and overclaims |

## Results at a glance

| What | Result | Compared with |
|---|---|---|
| Reproduction on MVTec AD | 99.02 mean image AUROC | 99.0 in the PatchCore paper |
| Many angles, MAD-Sim (selection images) | PatchCore 77.5 (74.2 to 80.6) | naive baseline 51.6; best of 4 ideas 78.9, Holm-adjusted p 0.33, not adopted |
| Many angles, unseen test images | 78.9 image AUROC (76.4 to 81.4) | |
| Defective parts accepted | 1.05% (0.69% to 1.53%) | target 1%, fixed before the test |
| Good parts rejected | 81.2% | no target was set |
| Parts sent to a person | 12.7% | planned capacity 10% |
| Cost per 1,000 parts (assumed costs) | 7,892 | 1,000 if a person checks every part |
| Real photos, pooled image AUROC | 59.5 (50.5 to 67.8) | 83.8 (80.8 to 86.7) on renders of the same toys |
| Smaller INT8 model | changed 1.53% of decisions, not shipped | limit of 1% set before export |
| Browser against Python | same decision on 39 of 39 images | |

Every number on this page is generated from the results files and checked on every push; the main scores and rates are recomputed by independent code. Full results with their source files: [docs/RESULTS.md](docs/RESULTS.md).

## The problem

Factories have thousands of images of good parts and very few of defects, so a normal classifier has little to learn from. Anomaly detection turns the question around: learn what good looks like and flag everything else.

That works well when every part is photographed from the same side. This project asks three harder questions:

1. What happens when parts arrive at many different angles?
2. Can a score become a decision with a controlled rate of missed defects?
3. Does a model trained on computer renders still work on real photos?

## Results

**Step 1: is the method built correctly?** My PatchCore scores 99.02 mean image AUROC on MVTec AD, the standard fixed-angle benchmark. The paper reports 99.0.

**Step 2: many angles.** On 20 toy assemblies seen from many angles, the same method drops to 77.5. I tested 4 ideas to fix that, all named before any was scored:

| Method | Image AUROC (95% interval) | Difference from PatchCore (95% interval) | Holm-adjusted p |
|---|---|---|---|
| Naive: difference from the most similar good image | 51.6 (47.0 to 56.1) | | |
| **PatchCore (kept)** | **77.5** (74.2 to 80.6) | reference | |
| DINOv2 features instead of WideResNet-50 (C1) | 76.3 (73.4 to 79.2) | -1.1 (-4.3 to +2.0) | 1.00 |
| Memory also holds rotated training views (C2) | 73.0 (69.6 to 76.2) | -4.5 (-6.5 to -2.5) | 1.00 |
| Compare only with training views from a similar angle (C3) | 78.9 (75.8 to 81.8) | +1.4 (-0.6 to +3.3) | 0.33 |
| C1 and C3 combined (C4) | 77.5 (74.7 to 80.4) | +0.1 (-3.2 to +3.4) | 1.00 |

None beat PatchCore after correcting for 4 comparisons, so PatchCore was kept. (Measured on the images set aside for choosing a method. The last column is a p-value corrected for testing several ideas: small means convincing.)

**Step 3: decisions.** Two thresholds turn the score into accept, reject or send to a person. They were fixed before the test images were opened, once:

| On unseen test images | Result | Plan |
|---|---|---|
| Defective parts accepted | 1.05% (26 of 2,481) | at most 1% |
| Good parts rejected | 81.2% | no target was set |
| Parts sent to a person | 12.7% | at most 10% |
| Cost per 1,000 parts, this rule (assumed costs) | 7,892 | |
| Cost per 1,000 parts, a person checks every part | 1,000 | |

At this detector quality, checking every part by hand is cheaper. The target for missed defects is within reach, but only by throwing away good parts.

**Step 4: real photos, opened once.** On 10 of the toys the score fell from 83.8 (80.8 to 86.7) on renders to 59.5 (50.5 to 67.8) on photos. All 50 good and all 221 defective photos were rejected. (The photos show no burrs, so burrs are left out of the render score too.) A simple drift check flagged the change, which is how a real line would know to recalibrate.

**Step 5: deployment.** The smaller INT8 model (25.3 MB instead of 99.4 MB) changed 1.53% of decisions, over the 1% limit I had set, so it was not shipped. The full-precision model runs in the browser and gave the same decision as Python on all 39 checked images.

## How it works

```mermaid
flowchart LR
    A[Image] --> B[WideResNet-50 features<br/>one vector per patch]
    B --> C[Distance to the nearest patch<br/>in a memory of good parts]
    C --> D[Heatmap and image score]
    D --> E{Two thresholds}
    E -->|low score| F[Accept]
    E -->|in between| G[Send to a person]
    E -->|high score| H[Reject]
```

1. **Features:** a pretrained network turns each small patch of the image into a list of numbers.
2. **Memory of good parts:** the patches of the good training images are stored; a new patch is scored by its distance to the closest stored one, which gives the heatmap, and the worst patch gives the image score.
3. **Decision:** a low threshold, set with conformal risk control on defective calibration images, keeps missed defects near the target; a second, higher threshold separates parts to reject from parts to send to a person.
4. **Drift check:** a Kolmogorov-Smirnov test compares the scores of new good parts with those of the good parts the thresholds were set on; on the real photos it flagged the change.
5. **Deployment:** the network and the memory search run as one ONNX file on the visitor's device, with no server and no upload.

## What makes this trustworthy

- **Rules first.** Metrics, candidate methods, thresholds and pass marks were committed to git ([prereg/](prereg)) before the data they apply to was opened.
- **Test data opened once.** The thresholds and the model were frozen before the test images and the real photos were scored.
- **Everything checked twice.** Each phase has a verification script that recomputes its numbers a different way, and CI runs the parts that need no data.
- **Honest about misses.** The review share went over its planned capacity, the INT8 model failed its own rule and the real photos broke the thresholds; all three are published as they came out.
- **No typed results.** This README is generated from the results files, and CI fails if it contains a number the results do not, a broken link or an overclaim.

## Skills demonstrated

Computer vision and anomaly detection · Model evaluation and statistics · Experiment design and pre-registration · Decision analysis under uncertainty · Quality control and inspection · Drift monitoring · Model export and on-device inference (ONNX, WebAssembly) · Reproducible research · Automated testing and CI/CD (pytest, GitHub Actions)

| Job function | What this project shows | Proof |
|---|---|---|
| Quality analytics | Turning a defect score into accept, send to a person or reject, with a controlled miss rate, a review capacity and a cost per 1,000 parts | [vdi/decide.py](vdi/decide.py) · [docs/DECISIONS.md](docs/DECISIONS.md) |
| Data science and statistics | Paired bootstrap, Holm correction, conformal risk control, Clopper-Pearson intervals, rank-based AUROC | [vdi/stats.py](vdi/stats.py) · [vdi/metrics.py](vdi/metrics.py) |
| Machine learning and computer vision | PatchCore written from the paper and reproduced within a tolerance fixed in advance; feature extractors compared | [vdi/patchcore.py](vdi/patchcore.py) · [vdi/features.py](vdi/features.py) · [docs/REPRODUCTION.md](docs/REPRODUCTION.md) |
| Experiment design | Candidates and the decision rule named before scoring; separate selection, calibration and test images; test images opened once | [prereg/](prereg) · [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md) |
| Model monitoring | A drift check on good parts that flagged the move from renders to real photos | [docs/SIM_TO_REAL.md](docs/SIM_TO_REAL.md) |
| Deployment | ONNX export, an INT8 rule set before export, and the model running in a web page checked against Python | [vdi/export.py](vdi/export.py) · [web/app.js](web/app.js) · [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |
| Operations and product thinking | Comparing the rule with a person checking every part, and what a factory would need before using it | [docs/CASE_STUDY.md](docs/CASE_STUDY.md) |
| Engineering practice | A verifier per phase, documents generated from results, planted-error tests in CI | [.github/workflows/ci.yml](.github/workflows/ci.yml) · [scripts/verify_phase9.py](scripts/verify_phase9.py) · [writeup/report_phase9.py](writeup/report_phase9.py) |

## Status

| Phase | State |
|---|---|
| Phase 0 Data | Done: three datasets downloaded and checked against committed checksums, licenses recorded; [datasets](docs/DATASETS.md) |
| Phase 1 Exploration | Done: camera angles and defect sizes explored, and the selection, calibration and test split committed before any model ran; [findings](docs/EDA_FINDINGS.md) |
| Phase 2 Reproduction | Done: my PatchCore 99.02 on MVTec AD against 99.0 in the paper; [reproduction](docs/REPRODUCTION.md) |
| Phase 3 Baselines | Done: naive baseline 51.6 and PatchCore 77.5 on 20 multi-angle toys; [baselines](docs/BASELINES.md) |
| Phase 4 Angles | Done: 4 pre-registered ideas, none adopted after Holm correction; [model selection](docs/MODEL_SELECTION.md) |
| Phase 5 Decisions | Done: test images opened once; 1.05% of defects missed for a 1% target, 81.2% of good parts rejected, 12.7% sent to a person against 10% planned; [decisions](docs/DECISIONS.md) |
| Phase 6 Real photos | Done: 59.5 on real photos against 83.8 on renders, every photo rejected, drift flagged; [sim to real](docs/SIM_TO_REAL.md) |
| Phase 7 Deployment | Done: one ONNX file; INT8 changed 1.53% of decisions against a 1% limit, so the full-precision model shipped; [deployment](docs/DEPLOYMENT.md) |
| Phase 8 Browser demo | Done: the [live demo](https://krishna6116.github.io/Visual-Defect-Inspection/) runs on the visitor's device and agrees with Python on 39 of 39 images; [demo](docs/DEMO.md) |
| Phase 9 Write-up | Done: this README, the case study, results and release notes, generated from the results files and checked by an independent verifier; [results](docs/RESULTS.md) |

## Limitations and what I would do next

- **It rejects most good parts.** Keeping missed defects near 1% with this detector means 81.2% of good parts are rejected. The ranking underneath the thresholds is not good enough yet.
- **It learned from computer renders only.** On real photos of the same toys the thresholds do not transfer. A real line would need its own good images and a fresh calibration.
- **The real-photo test set is small:** 50 good and 221 defective photos, so its interval is wide.
- **The miss-rate target is pooled over all toys,** not promised for each one: 14.5% of the defects of one toy (Pheonix) were accepted. It is an average, and it assumes new parts look like the calibration parts.
- **Human review went over capacity:** 12.7% of parts on the test images against a planned 10%. Only the miss rate has a statistical guarantee.
- **Costs and the 5% defect share are assumptions,** not factory data, and reviewers are assumed to be always right.
- **The datasets are non-commercial** (CC BY-NC-SA 4.0), so this is a study project, not a product or a certified inspection system.

**Next:** collect good images from a real line and build the memory from those, fix the camera angle where possible, calibrate on real defects, start beside the inspectors as a ranking aid instead of rejecting parts, and watch the scores of good parts from day one. Details in the [case study](docs/CASE_STUDY.md).

## Run locally

Python 3.14, CPU only. Tests and checks that need no data:

```bash
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pytest -q
python -m scripts.verify_phase8 --no-data
python -m scripts.verify_phase9
```

CI runs this block exactly as written on a fresh runner. It also runs every other check that needs no data:

```bash
python -m scripts.verify_phase0 --no-data
python -m scripts.verify_phase1 --no-data
python -m scripts.verify_phase2 --no-data
python -m scripts.verify_phase3 --no-data
python -m scripts.verify_phase4 --no-data
python -m scripts.verify_phase5 --no-data
python -m scripts.verify_phase6 --no-data
python -m scripts.report_phase6 --check
python -m scripts.verify_phase7 --no-data
python -m scripts.report_phase7 --check
python -m scripts.build_web --check
python -m scripts.report_phase8 --check
python -m writeup.report_phase9 --check
```

To rebuild from the datasets (about 8 GB; non-commercial licenses, see [docs/DATASETS.md](docs/DATASETS.md)):

```bash
python -m scripts.download_data  # checks every archive against data/checksums.sha256; if a link moves, it names the official page
python -m scripts.verify_phase0  # independent recount and re-hash
```

## Repository

| Folder | What is in it |
|---|---|
| [vdi/](vdi) | The library: features, PatchCore, metrics, decisions, export |
| [prereg/](prereg) | Rules committed before the results they govern |
| [scripts/](scripts) | Run, report and verify scripts for each phase |
| [results/](results) | Small result files every number comes from |
| [docs/](docs/README.md) | Reports, case study, learning log |
| [notebooks/](notebooks) | One notebook per phase, with what I learned |
| [web/](web) | The browser demo |
| [writeup/](writeup) | The facts and the renderer that write this README and the docs |
| [tests/](tests) | pytest suite, including a check that every document is current |
| [models/](models) | The frozen model settings; the model files are on [Hugging Face](https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo) |
| [data/](data) | Dataset checksums; the images are downloaded, not committed |
| [.github/](.github) | CI and GitHub Pages workflows |

## How this was built

Built with Claude Code as a coding assistant. I set the goals, chose between the options at each phase and reviewed every rule and published claim; the verification scripts re-check the numbers.

## Author

**Krishnakumar Balasundaram**, MS Business Analytics candidate at the Isenberg School of Management, UMass Amherst (expected May 2028). B.E. Mechanical Engineering, with industry experience in production, quality control and operations analytics in manufacturing.

[LinkedIn](https://www.linkedin.com/in/krishnakumar-balasundaram-3a92b6422) · [GitHub](https://github.com/krishna6116) · [Live demo](https://krishna6116.github.io/Visual-Defect-Inspection/) · [Case study](docs/CASE_STUDY.md)

Open to Summer 2027 internships in data analytics, operations and supply chain analytics, quality analytics, healthcare analytics and AI product roles.

## License and credits

Code: MIT, see [LICENSE](LICENSE). The sample images in `web/samples/`, the figures made from dataset images and the [model files](https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo) are derived from the datasets and stay under CC BY-NC-SA 4.0 (non-commercial). Data: MVTec AD (Bergmann et al.), MAD-Sim and MAD-Real (Zhou et al., PAD, NeurIPS 2023). Method: PatchCore (Roth et al., CVPR 2022).
