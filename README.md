# Visual Defect Inspection

An inspector that learns from photos of good parts only, flags defects even when parts arrive at any angle, and decides accept / reject / send to a human with a guaranteed maximum miss rate, running in the browser at $0 serving cost.

**Status: Phase 4 done.** Our own PatchCore reproduces the published MVTec AD score ([docs/REPRODUCTION.md](docs/REPRODUCTION.md)); on toy assemblies seen from many angles it drops to 77.5% image AUROC ([docs/BASELINES.md](docs/BASELINES.md)). Four pre-registered ideas for angle robustness were tested; none beat PatchCore after correction for multiple comparisons, so PatchCore is kept ([docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md)). Work in progress; results appear here as each phase is verified.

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
