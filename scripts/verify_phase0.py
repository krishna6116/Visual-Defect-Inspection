"""Phase 0 verification: the data on disk is exactly the data the project pins, counted a second way.

Run:  python -m scripts.verify_phase0            (all checks; needs the downloaded data)
      python -m scripts.verify_phase0 --no-data  (CI: only checks that need no data)

Independent of scripts/download_data.py and vdi/datasets.py on purpose (it imports neither):
* counts come from walking the unpacked folders with os.walk (download_data counts the archive listings);
* MAD-Real is counted by parsing the zip's central directory by hand with struct (download_data uses zipfile),
  so its images are never extracted or opened;
* hashes use hashlib.file_digest (download_data reads in 1 MB blocks);
* MVTec AD counts and image sizes are compared with the paper's Table 1 (prereg/phase0_expected.json),
  sizes read straight from each PNG header.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
ARCHIVES = os.path.join(RAW, "archives")
CHECKSUMS = os.path.join(ROOT, "data", "checksums.sha256")
COUNTS = os.path.join(ROOT, "results", "phase0", "counts.json")
EXPECTED = os.path.join(ROOT, "prereg", "phase0_expected.json")
KEYS = ("mvtec_ad", "mad_sim", "mad_real")
UNPACKED = ("mvtec_ad", "mad_sim")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SPLIT_NAMES = ("train", "test", "ground_truth")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


# ---------- independent helpers ----------

def junk(parts: list[str]) -> bool:
    return any(p in ("__MACOSX", ".DS_Store", "Thumbs.db") or p.startswith("._") for p in parts)


def tally(paths) -> dict:
    """{class: {split: {type: n}}} from '/'-separated relative paths. Scans from the file name backwards."""
    out: dict = {}
    for path in paths:
        parts = [p for p in path.split("/") if p]
        if not parts or junk(parts) or not parts[-1].lower().endswith(IMAGE_SUFFIXES):
            continue
        # layout .../<class>/<split>/<type>/<file>: the split is exactly three from the end
        if len(parts) >= 4 and parts[-3] in SPLIT_NAMES:
            cls, split, kind = parts[-4], parts[-3], parts[-2]
            out.setdefault(cls, {}).setdefault(split, {})
            out[cls][split][kind] = out[cls][split].get(kind, 0) + 1
    return out


def walk_files(top: str) -> list[str]:
    rels = []
    for dirpath, _dirs, files in os.walk(top):
        for f in files:
            rels.append(os.path.relpath(os.path.join(dirpath, f), top).replace(os.sep, "/"))
    return rels


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder_digest(top: str) -> str:
    rels = sorted(walk_files(top))
    text = "".join(f"{file_sha256(os.path.join(top, r))}  {r}\n" for r in rels)
    return hashlib.sha256(text.encode()).hexdigest()


def zip_names(path: str) -> list[str]:
    """File names from a zip's central directory, parsed by hand (handles zip64). Reads no file data."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        tail_len = min(size, 65557)
        f.seek(size - tail_len)
        tail = f.read()
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise ValueError("no end-of-central-directory record")
        (_sig, _d, _ds, _n_here, n_total, cd_size, cd_off, _cl) = struct.unpack("<IHHHHIIH", tail[eocd:eocd + 22])
        if n_total == 0xFFFF or cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            loc = tail.rfind(b"PK\x06\x07", 0, eocd)
            (_s, _disk, z64_off, _disks) = struct.unpack("<IIQI", tail[loc:loc + 20])
            f.seek(z64_off)
            rec = f.read(56)
            (_s, _sz, _v, _vn, _d, _ds, _nh, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
        f.seek(cd_off)
        cd = f.read(cd_size)
    names, pos = [], 0
    for _ in range(n_total):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise ValueError(f"bad central directory entry at {pos}")
        flags = struct.unpack("<H", cd[pos + 8:pos + 10])[0]
        n_len, x_len, c_len = struct.unpack("<HHH", cd[pos + 28:pos + 34])
        raw = cd[pos + 46:pos + 46 + n_len]
        name = raw.decode("utf-8" if flags & 0x800 else "cp437")
        if not name.endswith("/"):
            names.append(name)
        pos += 46 + n_len + x_len + c_len
    return names


def png_size(path: str) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def read_checksums() -> dict:
    pinned = {}
    with open(CHECKSUMS, encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                digest, name = line.split(None, 1)
                pinned[name.strip()] = digest
    return pinned


def summarize(classes: dict) -> dict:
    """Per class: train good, test good, test defective, masks, number of defect types."""
    out = {}
    for cls, splits in classes.items():
        test = splits.get("test", {})
        out[cls] = {"train": sum(splits.get("train", {}).values()),
                    "test_good": test.get("good", 0),
                    "test_defective": sum(n for k, n in test.items() if k != "good"),
                    "masks": sum(splits.get("ground_truth", {}).values()),
                    "defect_types": len([k for k in test if k != "good"])}
    return out


# ---------- checks ----------

def checks_without_data(pinned: dict, counts: dict, expected: dict) -> None:
    need = [counts[k]["archive"] for k in KEYS if k in counts] + [f"{k}/" for k in UNPACKED]
    hexes = all(re.fullmatch(r"[0-9a-f]{64}", d) for d in pinned.values())
    check("V1 checksums file pins all 3 archives and both unpacked folders",
          len(counts) == 3 and all(n in pinned for n in need) and hexes, f"{len(pinned)} entries")

    ok = True
    for k in KEYS:
        c = counts.get(k, {})
        n_images = sum(n for s in c.get("classes", {}).values() for d in s.values() for n in d.values())
        ok &= bool(c) and n_images + c["other_files"] + c["unmatched_images"] == c["archive_files"]
    check("V2 counts.json: every archive file is an image in the layout or listed as 'other'", ok)

    doc = subprocess.run([sys.executable, "-m", "scripts.report_phase0", "--check"], cwd=ROOT,
                         capture_output=True, text=True)
    check("V3 docs/DATASETS.md is generated from counts.json and up to date", doc.returncode == 0, doc.stdout.strip())

    got = summarize(counts["mvtec_ad"]["classes"])
    paper = expected["mvtec_ad"]["per_class"]
    diffs = [c for c in paper if c not in got or any(
        got[c][f] != paper[c][f] for f in ("train", "test_good", "test_defective"))
        or got[c]["defect_types"] != paper[c]["defect_groups"]]
    check("V4 MVTec AD per-class counts equal the paper's Table 1 (train, test good, test defective, defect types)",
          len(got) == expected["mvtec_ad"]["classes"] and not diffs, f"mismatch: {diffs}" if diffs else "15/15 classes")
    check("V5 MVTec AD: one mask per defective test image",
          all(v["masks"] == v["test_defective"] for v in got.values()))

    sim = counts["mad_sim"]["classes"]
    names = sorted(re.sub(r"^\d+", "", c) for c in sim)
    types = {k for s in sim.values() for k in s.get("test", {}) if k != "good"}
    masks_match = all(s.get("ground_truth", {}) == {k: n for k, n in s.get("test", {}).items() if k != "good"}
                      for s in sim.values())
    check("V6 MAD-Sim: 20 published class names, defect types Burrs/Missing/Stains, one mask per defective image",
          names == sorted(expected["mad_sim"]["class_names"]) and types == set(expected["mad_sim"]["defect_types"])
          and masks_match and all(set(s.get("train", {})) == {"good"} for s in sim.values()))

    real = counts["mad_real"]
    check("V7 MAD-Real: 10 classes, recorded as packed", len(real["classes"]) == expected["mad_real"]["classes"]
          and real["unpacked"] is False, f"{len(real['classes'])} classes")


def checks_with_data(pinned: dict, counts: dict, expected: dict) -> None:
    for k in KEYS:
        path = os.path.join(ARCHIVES, counts[k]["archive"])
        ok = os.path.exists(path) and file_sha256(path) == pinned[counts[k]["archive"]]
        check(f"V8 archive {counts[k]['archive']} re-hashed equals pin", ok)

    for k in UNPACKED:
        top = os.path.join(RAW, k)
        ok = os.path.isdir(top) and folder_digest(top) == pinned[f"{k}/"]
        check(f"V9 unpacked folder {k}/ re-hashed (every file) equals pin", ok)

    for k in UNPACKED:
        disk = tally(walk_files(os.path.join(RAW, k)))
        check(f"V10 {k}: recount from disk equals counts.json (class/split/type)", disk == counts[k]["classes"],
              f"{sum(n for s in disk.values() for d in s.values() for n in d.values())} images")

    names = zip_names(os.path.join(ARCHIVES, counts["mad_real"]["archive"]))
    check("V11 MAD-Real: recount from the zip central directory equals counts.json",
          tally(names) == counts["mad_real"]["classes"] and len(names) == counts["mad_real"]["archive_files"],
          f"{len(names)} files")
    unpacked = any(os.path.isdir(os.path.join(RAW, d)) and "real" in d.lower() for d in os.listdir(RAW))
    logged = os.path.exists(os.path.join(ROOT, "results", "phase6", "unpack_log.json"))
    check("V12 MAD-Real is still packed, or was unpacked once in Phase 6 with an unpack log",
          not unpacked or logged, "unpacked in Phase 6" if unpacked else "packed")

    bad = []
    top = os.path.join(RAW, "mvtec_ad")
    for rel in walk_files(top):
        parts = rel.split("/")
        if rel.lower().endswith(".png") and len(parts) >= 4 and parts[-3] in SPLIT_NAMES and not junk(parts):
            side = expected["mvtec_ad"]["per_class"][parts[-4]]["side"]
            if png_size(os.path.join(top, rel)) != (side, side):
                bad.append(rel)
    check("V13 MVTec AD: every image (and mask) has the paper's side length, read from PNG headers", not bad,
          f"{len(bad)} wrong, e.g. {bad[:3]}" if bad else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 0 verification")
    ap.add_argument("--no-data", action="store_true", help="skip checks that need the downloaded data (CI)")
    args = ap.parse_args(argv)
    with open(COUNTS, encoding="utf-8") as f:
        counts = json.load(f)
    with open(EXPECTED, encoding="utf-8") as f:
        expected = json.load(f)
    pinned = read_checksums()
    checks_without_data(pinned, counts, expected)
    if not args.no_data:
        checks_with_data(pinned, counts, expected)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + ("" if args.no_data else " (with data)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
