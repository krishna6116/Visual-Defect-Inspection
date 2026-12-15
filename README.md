# Visual Defect Inspection

A visual inspector that learns from images of good parts only, marks what looks wrong, and decides whether to accept, reject or ask a person.

[![CI](https://github.com/krishna6116/Visual-Defect-Inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna6116/Visual-Defect-Inspection/actions/workflows/ci.yml)

**[▶ Try the demo](https://krishna6116.github.io/Visual-Defect-Inspection/)** (runs in your browser, no upload, about 167 MB on first load) · [Case study](docs/CASE_STUDY.md) · [All results](docs/RESULTS.md) · [Docs](docs/README.md)

![The demo: choosing a toy, then a sample image, and reading the heatmap and the decision](docs/figures/phase9/demo.gif)

- **Finding defects from many angles:** 78.9 image AUROC on unseen images (76.4 to 81.4), where 100 is perfect and 50 is a coin flip.
- **Missed defects:** 1.05% on unseen images, for a target of 1%. The price: 81.2% of good parts were rejected too.
- **Real photos:** the score fell from 83.8 on renders to 59.5, and every photo was rejected.

**Tech stack:** Python · PyTorch · PatchCore · DINOv2 · scikit-learn · ONNX Runtime · onnxruntime-web (WebAssembly) · JavaScript · Playwright · pytest · GitHub Actions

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

How I kept the results honest:

- **Rules first.** Metrics, candidate methods, thresholds and pass marks were committed to git ([prereg/](prereg)) before the data they apply to was opened.
- **Test data opened once.** The thresholds and the model were frozen before the test images and the real photos were scored.
- **Everything checked twice.** Each phase has a verification script that recomputes its numbers a different way, and CI runs the parts that need no data.
- **No typed results.** This README is generated from the results files.

## Limitations

- **It rejects most good parts.** Keeping missed defects near 1% with this detector means 81.2% of good parts are rejected. The ranking underneath the thresholds is not good enough yet.
- **It learned from computer renders only.** On real photos of the same toys the thresholds do not transfer. A real line would need its own good images and a fresh calibration.
- **The real-photo test set is small:** 50 good and 221 defective photos, so its interval is wide.
- **The miss-rate target is pooled over all toys,** not promised for each one: 14.5% of the defects of one toy (Pheonix) were accepted. It is an average, and it assumes new parts look like the calibration parts.
- **Human review went over capacity:** 12.7% of parts on the test images against a planned 10%. Only the miss rate has a statistical guarantee.
- **Costs and the 5% defect share are assumptions,** not factory data, and reviewers are assumed to be always right.
- **The datasets are non-commercial** (CC BY-NC-SA 4.0), so this is a study project, not a product or a certified inspection system.

## Run locally

Python 3.14, CPU only. Tests and checks that need no data:

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pytest -q
python -m scripts.verify_phase8 --no-data
python -m scripts.verify_phase9
```

To rebuild from the datasets (about 8 GB; non-commercial licenses, see [docs/DATASETS.md](docs/DATASETS.md)):

```bash
python -m scripts.download_data      # checks every archive against data/checksums.sha256
python -m scripts.verify_phase0      # independent recount and re-hash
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

## Author

**Krishnakumar Balasundaram**, MS Business Analytics candidate at the Isenberg School of Management, UMass Amherst (expected May 2028). B.E. Mechanical Engineering, with industry experience in production, quality control and operations analytics in manufacturing.

[LinkedIn](https://www.linkedin.com/in/krishnakumar-balasundaram-3a92b6422) · [GitHub](https://github.com/krishna6116) · [Live demo](https://krishna6116.github.io/Visual-Defect-Inspection/) · [Case study](docs/CASE_STUDY.md)

Open to Summer 2027 internships in data analytics, operations and supply chain analytics, quality analytics, healthcare analytics and AI product roles.

## License and credits

Code: MIT, see [LICENSE](LICENSE). The sample images in `web/samples/`, the figures made from dataset images and the [model files](https://huggingface.co/Krishnakumar6/visual-defect-inspection-demo) are derived from the datasets and stay under CC BY-NC-SA 4.0 (non-commercial). Data: MVTec AD (Bergmann et al.), MAD-Sim and MAD-Real (Zhou et al., PAD, NeurIPS 2023). Method: PatchCore (Roth et al., CVPR 2022).
