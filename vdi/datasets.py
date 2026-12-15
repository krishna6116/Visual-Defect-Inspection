"""Where the three datasets come from, how they are laid out, and how to count them.

Used by scripts/download_data.py. The Phase 0 verifier (scripts/verify_phase0.py) deliberately does NOT
import this module: it recounts with its own code so a bug here cannot hide itself.

Layout on disk (all git-ignored):
    data/raw/archives/<archive>       the downloaded files, exactly as served
    data/raw/mvtec_ad/...             MVTec AD, unpacked
    data/raw/mad_sim/...              MAD-Sim, unpacked
    (MAD-Real stays packed until Phase 6: only its archive listing is read, never its images)
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import PurePosixPath

RAW = "data/raw"
ARCHIVE_DIR = "data/raw/archives"
CHECKSUMS = "data/checksums.sha256"
COUNTS = "results/phase0/counts.json"

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "test", "ground_truth")
JUNK = ("__MACOSX", ".DS_Store", "Thumbs.db")

# Sources checked on 2026-11-27 (see docs/DATASETS.md). MVTec moved its files from mydrive.ch to mvtec-datasets.com; link updated
# 2026-12-15 (same file name and size). "page" is the official page to look at if a link breaks.
DATASETS = {
    "mvtec_ad": {
        "name": "MVTec AD",
        "archive": "mvtec_anomaly_detection.tar.xz",
        "url": "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz",
        "page": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads",
        "unpack": True,
    },
    "mad_sim": {
        "name": "MAD-Sim",
        "archive": "MAD-Sim.zip",
        "gdrive_id": "1XlW5v_PCXMH49RSKICkskKjd2A5YDMQq",
        "page": "https://github.com/EricLee0224/PAD",
        "unpack": True,
    },
    "mad_real": {
        "name": "MAD-Real",
        "archive": "MAD-Real.zip",
        "gdrive_id": "146sKbkUUFW7xJTG2LGm_OgXjMX3fDNxN",
        "page": "https://github.com/EricLee0224/PAD",
        "unpack": False,  # final test set: opened once, in Phase 6
    },
}


def gdrive_url(file_id: str) -> str:
    """Direct-download URL for a public Google Drive file (skips the 'too large to scan' page)."""
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def is_junk(path: str) -> bool:
    return any(part in JUNK or part.startswith("._") for part in PurePosixPath(path).parts)


def classify(path: str) -> tuple[str, str, str] | None:
    """Map an image path to (class, split, defect_type), or None if it is not a dataset image.

    Works for both MVTec AD and MAD layouts: <...>/<class>/<split>/<defect_type>/<file>, where split is
    train, test or ground_truth. The archive's own top folder (if any) is ignored.
    """
    p = PurePosixPath(path.replace("\\", "/"))
    if p.suffix.lower() not in IMAGE_EXT or is_junk(path):
        return None
    parts = p.parts
    for i, part in enumerate(parts):
        if part in SPLITS and 1 <= i and i + 2 < len(parts):
            return parts[i - 1], part, parts[i + 1]
    return None


def count_paths(paths) -> dict:
    """Count images per class / split / defect type from a list of file paths (archive listing or disk walk).

    Returns {"classes": {cls: {split: {defect: n}}}, "unmatched_images": n, "other_files": n,
             "unmatched_examples": [...]} with keys sorted, so the JSON is stable.
    """
    tree: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    unmatched, other, examples = 0, 0, []
    for path in paths:
        if path.endswith("/") or is_junk(path):
            continue
        hit = classify(path)
        if hit:
            cls, split, defect = hit
            tree[cls][split][defect] += 1
        elif PurePosixPath(path).suffix.lower() in IMAGE_EXT:
            unmatched += 1
            if len(examples) < 5:
                examples.append(path)
        else:
            other += 1
    classes = {c: {s: dict(sorted(d.items())) for s, d in sorted(splits.items())}
               for c, splits in sorted(tree.items())}
    return {"classes": classes, "unmatched_images": unmatched, "other_files": other,
            "unmatched_examples": examples}


def totals(counts: dict) -> dict:
    """Total images per split (train / test / ground_truth) over all classes."""
    out: dict = defaultdict(int)
    for splits in counts["classes"].values():
        for split, defects in splits.items():
            out[split] += sum(defects.values())
    return dict(sorted(out.items()))
