# Learning log

## 2026-11-27 - Phase 0: setup and data

**Concept: data you can trust.** Every later number depends on the exact files we start from. A SHA-256 checksum is a fingerprint of a file: change one byte and it changes completely, so a matching checksum proves the data is byte-for-byte the same as when it was pinned. File counts prove nothing is missing. Same idea as the NASA files in Predictive-Maintenance-OEE.

What we did and why:

- **New repo, package `vdi/`.** Not `inspect/`: Python already has a standard-library module called `inspect`, and a local folder with the same name would hide it and break imports (pytest and torch use it). A test checks the real `inspect` still loads.
- **`.venv` on Python 3.14** with CPU-only PyTorch, torchvision, timm (pretrained vision models), scikit-learn, NumPy, SciPy, Pillow, onnx and onnxruntime (later: model export and in-browser inference), pytest. All ten install on 3.14. `requirements-lock.txt` pins the exact versions so CI and a future rerun get the same libraries.
- **`scripts/download_data.py`.** Downloads the three archives, checks each against `data/checksums.sha256`, unpacks MVTec AD and MAD-Sim, and counts images per class / split / defect type from the archive's file list. Archives from the internet are untrusted, so extraction refuses paths that would escape `data/raw/` (a "path traversal" attack). Google Drive serves big files behind a "can't scan for viruses" page; the script handles that page instead of saving it as if it were the data.
- **MAD-Real kept packed.** It is the final exam (Phase 6). We only read its zip's table of contents to count files and hash the archive; no image was opened. Looking at test data early quietly shapes your choices, which makes the final test optimistic.
- **Two independent counts.** The download script counts from the archive listing; the verifier counts by walking the folders on disk, and for MAD-Real it parses the zip's central directory by hand. If both routes agree, a bug in one is unlikely to be hiding.
- **Published reference.** MVTec AD's paper (Table 1) gives per-class counts and image sizes; they went into `prereg/phase0_expected.json` from the paper, not from our files, and the verifier compares our recount with them.
- **CI.** The datasets are ~8 GB and non-commercial, so CI does not download them. It runs the unit tests and the verifier checks that need no data (checksum file complete, counts consistent, `docs/DATASETS.md` matches the counts, MVTec counts match the paper).

Results: see `docs/DATASETS.md` (generated) and the Phase 0 summary in `CLAUDE.md`.

What the data showed: MVTec AD matches its paper exactly (15 classes, 3,629 / 467 / 1,258). MAD-Sim has 210 good training views per toy and 4,951 defective test images. MAD-Real (file names only) has 490 good real training photos, but only 5 good test photos per toy and one defect type per toy, so the Phase 6 rules must pool toys. The verifier passed 17/17 and failed, as it should, when we planted a missing image and a wrong hash.

### Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Repo, `.gitignore`, `vdi/` package | Clean start; data and weights never enter git; avoid the stdlib `inspect` clash | A folder name can shadow a standard-library module | All code goes in `vdi/`; scripts run as `python -m scripts.x` |
| `.venv` + `requirements-lock.txt` | Same library versions on the laptop, in CI and in a rerun | All ten libraries install on Python 3.14 (torch 2.15.0 CPU) | CI installs CPU torch first, then the lock |
| pytest + GitHub Actions | Catch broken code on every push | The data is too big and licensed to put in CI, so CI checks everything that needs no data | Each phase adds tests and a no-data verifier mode |
| `download_data.py` with checksums | Every later number depends on the exact files | All three links worked; Google Drive needs its confirmation page handled | Re-downloads are checked byte for byte against `data/checksums.sha256` |
| MAD-Real kept packed | Looking at the final test early biases choices | Its file names show 490 good real training photos, 5 good test photos per toy, no Burrs | Phase 6 rules must pool toys and only cover Missing and Stains |
| `docs/DATASETS.md` (generated) + licenses | Credit the authors and state what the data allows | All three are CC BY-NC-SA 4.0; MAD-Sim ships without its own license file | Public demo uses MAD-Sim images with attribution, no brand name |
| `verify_phase0.py` | An independent second count proves the first is right | Archive listing, disk walk, hand-parsed zip index and the paper all agree | Phase 1 can trust the counts; its verifier follows the same pattern |
