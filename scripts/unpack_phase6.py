"""Phase 6: unpack MAD-Real ONCE (prereg/phase6_addendum.json 'before_unpack' and 'unpack').

Refuses unless: the Phase 6 addendum is committed, the frozen bank files match their checksums, the Phase 5 thresholds
are unchanged since their commit, the archive matches its pinned SHA-256, and MAD-Real has not been unpacked before.
Writes results/phase6/unpack_log.json (time, archive SHA-256, counts recounted from disk), to be committed before any
MAD-Real image is scored. No image is opened here.

Run:  python -m scripts.unpack_phase6
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.download_data import read_checksums, safe_unpack, sha256_file
from scripts.run_phase5 import check_frozen
from vdi import datasets as D

ARCHIVE = Path("data/raw/archives/MAD-Real.zip")
TARGET = Path("data/raw/mad_real")
LOG = Path("results/phase6/unpack_log.json")


def git_clean_and_tracked(path: str) -> bool:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
    return tracked and clean


def main() -> int:
    if not git_clean_and_tracked("prereg/phase6_addendum.json"):
        sys.exit("commit prereg/phase6_addendum.json before unpacking")
    if not git_clean_and_tracked("results/phase5/thresholds.json"):
        sys.exit("results/phase5/thresholds.json must be committed and unchanged")
    if TARGET.exists() or LOG.exists():
        sys.exit("MAD-Real was already unpacked; it is unpacked only once")
    for toy in sorted(json.loads(Path("prereg/split_madsim.json").read_text())["split"]):
        check_frozen(toy)
    digest = sha256_file(ARCHIVE)
    if digest != read_checksums()[ARCHIVE.name]:
        sys.exit("MAD-Real.zip does not match its pinned SHA-256")
    t0 = dt.datetime.now()
    safe_unpack(ARCHIVE, TARGET)
    files = [Path(r, f).relative_to(TARGET).as_posix() for r, _, fs in os.walk(TARGET) for f in fs]
    counts = D.count_paths(files)
    expected = json.loads(Path("results/phase0/counts.json").read_text())["mad_real"]
    log = {"unpacked_at": t0.isoformat(timespec="seconds"), "archive": ARCHIVE.name, "archive_sha256": digest,
           "target": TARGET.as_posix(), "files": len(files),
           "counts_match_phase0_listing": counts["classes"] == expected["classes"] and len(files) == expected["archive_files"],
           "classes": counts["classes"]}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(log, indent=2) + "\n", newline="\n")
    print(f"Unpacked {len(files)} files at {log['unpacked_at']}; counts match Phase 0 listing: {log['counts_match_phase0_listing']}")
    return 0 if log["counts_match_phase0_listing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
