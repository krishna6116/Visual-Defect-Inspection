"""Unit tests for dataset layout parsing, counting, safe unpacking and checksums (no real data needed)."""
import io
import tarfile
import zipfile

import pytest

from scripts import download_data as dl
from vdi import datasets as D


def test_classify_mvtec_and_mad_layouts():
    assert D.classify("mvtec_anomaly_detection/bottle/train/good/000.png") == ("bottle", "train", "good")
    assert D.classify("bottle/test/broken_large/001.png") == ("bottle", "test", "broken_large")
    assert D.classify("MAD-Sim/01Gorilla/ground_truth/Burrs/0_mask.png") == ("01Gorilla", "ground_truth", "Burrs")
    assert D.classify("MAD-Sim\\02Unicorn\\test\\good\\3.png") == ("02Unicorn", "test", "good")


def test_classify_rejects_non_images_and_junk():
    assert D.classify("MAD-Sim/01Gorilla/transforms.json") is None
    assert D.classify("bottle/license.txt") is None
    assert D.classify("__MACOSX/bottle/train/good/._000.png") is None
    assert D.classify("bottle/train/000.png") is None  # no defect-type folder


def test_count_paths_nested_counts_and_totals():
    paths = ["a/train/good/0.png", "a/train/good/1.png", "a/test/crack/0.png", "a/ground_truth/crack/0_mask.png",
             "b/test/good/0.jpg", "a/readme.txt", "stray.png", "dir/"]
    c = D.count_paths(paths)
    assert c["classes"] == {"a": {"ground_truth": {"crack": 1}, "test": {"crack": 1}, "train": {"good": 2}},
                            "b": {"test": {"good": 1}}}
    assert c["unmatched_images"] == 1 and c["other_files"] == 1
    assert D.totals(c) == {"ground_truth": 1, "test": 2, "train": 2}


def test_gdrive_url_contains_id():
    assert "id=XYZ" in D.gdrive_url("XYZ") and "confirm=t" in D.gdrive_url("XYZ")


def test_package_is_not_named_inspect():
    import inspect  # the standard library module must still be the real one
    assert hasattr(inspect, "signature")


def test_safe_unpack_rejects_path_traversal_zip(tmp_path):
    arc = tmp_path / "evil.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(RuntimeError, match="unsafe path"):
        dl.safe_unpack(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_unpack_rejects_path_traversal_tar(tmp_path):
    arc = tmp_path / "evil.tar.xz"
    with tarfile.open(arc, "w:xz") as t:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        t.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(tarfile.TarError):
        dl.safe_unpack(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_unpack_listing_and_tree_digest_roundtrip(tmp_path):
    arc = tmp_path / "ok.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("set/a/train/good/0.png", b"img0")
        z.writestr("set/a/test/hole/0.png", b"img1")
    assert sorted(dl.listing(arc)) == ["set/a/test/hole/0.png", "set/a/train/good/0.png"]
    dl.safe_unpack(arc, tmp_path / "out")
    d1, n = dl.tree_digest(tmp_path / "out")
    assert n == 2
    (tmp_path / "out/set/a/test/hole/0.png").write_bytes(b"changed")
    assert dl.tree_digest(tmp_path / "out")[0] != d1  # any changed byte changes the tree hash


def test_checksums_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CHECKSUMS", str(tmp_path / "checksums.sha256"))
    entries = {"b.zip": "1" * 64, "a/": "2" * 64}
    dl.write_checksums(entries)
    assert dl.read_checksums() == entries


def test_dead_link_names_the_official_page_and_keeps_counts(tmp_path, monkeypatch, capsys):
    counts = tmp_path / "counts.json"
    counts.write_text('{"mvtec_ad": {"kept": 1}}')
    monkeypatch.setattr(D, "ARCHIVE_DIR", str(tmp_path / "archives"))
    monkeypatch.setattr(D, "COUNTS", str(counts))

    def dead(url):
        raise OSError("HTTP Error 404: Not Found")
    monkeypatch.setattr(dl, "_open", dead)
    assert dl.main(["--only", "mvtec_ad"]) == 1
    out = capsys.readouterr().out
    assert D.DATASETS["mvtec_ad"]["page"] in out and "mvtec_anomaly_detection.tar.xz" in out
    assert '"kept": 1' in counts.read_text()


def test_every_dataset_names_an_official_page():
    assert all(s["page"].startswith("https://") for s in D.DATASETS.values())
