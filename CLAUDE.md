# Visual Defect Inspection

Portfolio project (the fourth, after CareOps AI, Predictive-Maintenance-OEE and Medical-Device-Quality-Copilot): anomaly detection trained on good parts only, robust to part angle (pose), accept / reject / human-review decisions with conformal risk control (guaranteed maximum miss rate, reviewer capacity), INT8 ONNX inference in the browser (onnxruntime-web, GitHub Pages). $0 API cost, laptop CPU only, PyTorch. Built phase by phase from the study guide (Claude Doc): https://claude.ai/artifact/7NDm1YjoaXxXNkgazVjBEF

## Status (2026-11-27)

- GitHub: https://github.com/krishna6116/Visual-Defect-Inspection (public, origin/main; CI green on the first commit 04a691b). Push after each phase, with the user's OK.

- Phase 0 (setup + data): done. Package `vdi/` (not `inspect/`: stdlib clash). `.venv` on Python 3.14.7: torch 2.15.0+cpu, torchvision 0.29.2, timm 1.0.31, scikit-learn 1.9.1, numpy 2.5.4, scipy 1.18.1, pillow 13.0.0, onnx 1.23.2, onnxruntime 1.32.0, pytest 9.2.0 (all install on 3.14); `requirements-lock.txt` (torch/torchvision installed first from the CPU index). Data: `python -m scripts.download_data` -> `data/raw/archives/` (MVTec AD tar.xz from mydrive.ch, MAD-Sim and MAD-Real zips from Google Drive via the PAD README), unpacked `data/raw/mvtec_ad/`, `data/raw/mad_sim/`; **MAD-Real stays packed until Phase 6** (counted from the zip listing only). Pins in `data/checksums.sha256` (archives + unpacked-folder tree hashes). Counts `results/phase0/counts.json` (from archive listings) -> `docs/DATASETS.md` (`python -m scripts.report_phase0 [--check]`). Published reference figures in `prereg/phase0_expected.json` (MVTec AD paper Table 1; PAD class names). Verifier `python -m scripts.verify_phase0 [--no-data]` (own os.walk recount, hand-parsed zip central directory for MAD-Real, hashlib.file_digest re-hash, PNG-header image sizes vs paper); CI runs pytest + `--no-data`. Result: 17/17 with data (planted count and hash errors are caught), 7/7 without; 15 tests. Counts: MVTec AD 15 classes, 3,629 train / 467 test good / 1,258 test defective, equal to the paper class by class; MAD-Sim 20 classes, 4,200 train (210 each) / 638 test good / 4,951 test defective (Burrs 1,237, Missing 2,717, Stains 997), `transforms.json` per class, no license/readme files despite the README; MAD-Real (names only) 10 toys (Bear, Bird, Elephant, Parrot, Pig, Puppy, Scorpion, Turtle, Unicorn, Whale), 490 good real training images, 50 test good (5 per toy), 221 test defective, one defect type per toy (Missing or Stains, no Burrs). Archives: MVTec 5.26 GB, MAD-Sim 1.02 GB, MAD-Real 2.35 GB; all links worked on 2026-11-27.

## Datasets (all CC BY-NC-SA 4.0)

- MVTec AD: pipeline check (Phase 2, reproduce PatchCore within a pre-fixed tolerance).
- MAD-Sim (PAD, NeurIPS 2023): 20 rendered toys, development (Phases 1, 3-5). Test split closed until its phase.
- MAD-Real: 10 toys, real photos; final sim-to-real test opened once in Phase 6. Do not open or view its images before then.
- Never use the brick-toy brand name in titles, demo or branding; say "toy assemblies". Public demo shows only MAD-Sim images, with attribution.

## Phases

0 setup/data · 1 EDA (poses from transforms.json, defect areas) · 2 reproduce PatchCore on MVTec AD · 3 baselines on MAD-Sim + pre-registration · 4 pose robustness (DINOv2, rotation augmentation, pose-matched memory) · 5 trust layer (conformal risk control, review capacity) · 6 final sim-to-real test on MAD-Real · 7 ONNX / INT8 speed and size · 8 browser demo · 9 write-up and v1.0.0.

## Conventions

- Every phase ends with an independent verification script (`scripts/verify_phaseN.py`) that recomputes key numbers a different way, and it runs in CI where possible without data.
- Rules before results: metrics, splits, pass marks and the final test go in `prereg/` and are committed first.
- Choices on validation images only; the MAD-Sim test split and all of MAD-Real stay closed until their phase.
- Compare every method with baselines on the same images, bootstrap confidence intervals, Holm correction; publish the winner even if it is the simple one.
- Metric docs are generated from results files; never hand-type a number.
- Reproducible: fixed seeds, one thread, pinned dependencies, data checksums; cache features to disk.
- Layout: `vdi/` library, `prereg/`, `scripts/` (download, run_phaseN, verify_phaseN, report_phaseN; run as `python -m scripts.x`), `results/` (small JSON/CSV, committed), `docs/`, `notebooks/`, `web/`, `tests/` (pytest, `pythonpath = .`), `data/` (git-ignored).
- Downloaded archives are untrusted: safe extraction only (tar 'data' filter, zip path checks).
- Never commit data, model weights (`*.pt`, `*.onnx`), `.env` or personal files (resumes live in `Documents\Job-Applications`).
- Keep a dated entry in `docs/LEARNING_LOG.md` per session; end each phase's notebook and summary with a "Why we did these tasks" table (task | why | what we learned | what it changes next).
- The user is learning: explain the concept and the reason for each step, then do it.
- Ask before outward-facing actions (push, releases, downloads, accepting terms). GitHub CLI: `C:\Program Files\GitHub CLI\gh.exe` (signed in as krishna6116).
