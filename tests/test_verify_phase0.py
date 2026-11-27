"""Tests for the Phase 0 verifier's own helpers, including planted bugs it must catch."""
import struct
import zipfile
import zlib

import pytest

from scripts import verify_phase0 as V
from vdi import datasets as D


def _png(path, w, h):
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    chunk = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk)


def test_zip_names_matches_zipfile(tmp_path):
    arc = tmp_path / "x.zip"
    names = ["R/01A/train/good/0.png", "R/01A/test/Burrs/0.png", "R/01A/ground_truth/Burrs/0_mask.png", "R/a.json"]
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("R/", "")
        for n in names:
            z.writestr(n, b"data")
    assert V.zip_names(str(arc)) == names


def test_zip_names_rejects_non_zip(tmp_path):
    p = tmp_path / "x.zip"
    p.write_bytes(b"not a zip at all")
    with pytest.raises(ValueError):
        V.zip_names(str(p))


def test_tally_agrees_with_download_counter():
    paths = ["top/c1/train/good/0.png", "top/c1/test/crack/1.PNG", "top/c1/ground_truth/crack/1_mask.png",
             "top/c2/test/good/0.jpg", "top/c2/readme.txt", "__MACOSX/top/c2/test/good/._0.jpg"]
    assert V.tally(paths) == D.count_paths(paths)["classes"]


def test_png_size_reads_header(tmp_path):
    p = tmp_path / "a.png"
    _png(p, 900, 700)
    assert V.png_size(str(p)) == (900, 700)


def test_folder_digest_matches_download_tree_digest(tmp_path):
    from scripts import download_data as dl
    (tmp_path / "a/b").mkdir(parents=True)
    (tmp_path / "a/b/1.png").write_bytes(b"one")
    (tmp_path / "a/2.png").write_bytes(b"two")
    assert V.folder_digest(str(tmp_path)) == dl.tree_digest(tmp_path)[0]


def _counts_and_expected():
    import json
    expected = json.loads(open(V.EXPECTED, encoding="utf-8").read())
    mv = {c: {"train": {"good": v["train"]},
              "test": {"good": v["test_good"], **{f"t{i}": 0 for i in range(v["defect_groups"])}},
              "ground_truth": {}} for c, v in expected["mvtec_ad"]["per_class"].items()}
    for c, v in expected["mvtec_ad"]["per_class"].items():
        mv[c]["test"]["t0"] = v["test_defective"] - (v["defect_groups"] - 1)
        for i in range(1, v["defect_groups"]):
            mv[c]["test"][f"t{i}"] = 1
        mv[c]["ground_truth"] = {k: n for k, n in mv[c]["test"].items() if k != "good"}
    return mv, expected


def test_v4_passes_on_paper_counts_and_catches_a_planted_count_error(monkeypatch):
    mv, expected = _counts_and_expected()
    got = V.summarize(mv)
    assert all(got[c]["train"] == expected["mvtec_ad"]["per_class"][c]["train"] for c in got)
    mv["screw"]["train"]["good"] -= 1  # planted bug: one training image missing
    assert V.summarize(mv)["screw"]["train"] != expected["mvtec_ad"]["per_class"]["screw"]["train"]
