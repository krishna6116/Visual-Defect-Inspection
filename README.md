# Visual Defect Inspection

An inspector that learns from photos of good parts only, flags defects even when parts arrive at any angle, and decides accept / reject / send to a human with a guaranteed maximum miss rate, running in the browser at $0 serving cost.

**Try it in your browser: https://krishna6116.github.io/Visual-Defect-Inspection/** (the model runs on your device; about 170 MB on first load; see [docs/DEMO.md](docs/DEMO.md)).

**Status: Phase 8 done.** Our own PatchCore reproduces the published MVTec AD score ([docs/REPRODUCTION.md](docs/REPRODUCTION.md)); on toy assemblies seen from many angles it drops to about 78% image AUROC, and none of four pre-registered angle-robustness ideas beat it ([docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md)). A conformal accept / review / reject layer held its 1% miss-rate target on the untouched test split (1.05%), but at this detector quality it would scrap most good parts, so checking every part by hand is cheaper ([docs/DECISIONS.md](docs/DECISIONS.md)). On real photos of 10 toys (opened once, rules fixed first) the render-trained model's ranking falls from 83.8 to 59.5 image AUROC and every photo lands above the reject threshold: no defect slips through, but every good part would be scrapped. A simple drift check flags the shift at once, so the thresholds must be recalibrated on the real camera ([docs/SIM_TO_REAL.md](docs/SIM_TO_REAL.md)). The model is exported as one ONNX graph that matches PyTorch to 0.0002; an INT8 version is 4 times smaller but changed 1.5% of decisions, over the pre-registered 1% limit, so the full-precision model ships ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)). A static browser demo runs that model with onnxruntime-web, checks each downloaded file's SHA-256, and matches Python to 0.000003 on five fixed images; it also tells visitors that the Phase 5 thresholds reject most good parts ([docs/DEMO.md](docs/DEMO.md)). Work in progress; results appear here as each phase is verified.

## Data

Three public datasets, all CC BY-NC-SA 4.0 (non-commercial). They are not stored in this repo; see [docs/DATASETS.md](docs/DATASETS.md) for sources, licenses and counts.

- **MVTec AD**: pipeline check (reproduce PatchCore's published score).
- **MAD-Sim** (PAD benchmark, NeurIPS 2023): rendered toy assemblies seen from many angles; development.
- **MAD-Real**: real photos of 10 of the toys; opened once, for the final test.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pytest -q
python -m scripts.download_data      # ~8 GB; checks every archive against data/checksums.sha256
python -m scripts.verify_phase0      # independent recount and re-hash
```
