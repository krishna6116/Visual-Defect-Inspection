"""Unit tests for the split guard and the Phase 1 measurement helpers (synthetic data only)."""
import numpy as np
import pytest
from PIL import Image

from vdi import data as Dd
from vdi import eda as E

SPLIT = {"01A": {"good": {"selection": [0], "calibration": [1], "test": [2]},
                 "Burrs": {"selection": [1], "calibration": [0], "test": [2]}}}


def test_role_of_paths():
    assert Dd.mad_sim_role("01A/train/good/5.png", SPLIT) == "train"
    assert Dd.mad_sim_role("01A/transforms.json", SPLIT) == "meta"
    assert Dd.mad_sim_role("01A/test/good/0.png", SPLIT) == "selection"
    assert Dd.mad_sim_role("01A/ground_truth/Burrs/0_mask.png", SPLIT) == "calibration"
    assert Dd.mad_sim_role("01A/test/Burrs/2.png", SPLIT) == "test"


def test_guard_blocks_closed_splits_and_mad_real(tmp_path, monkeypatch):
    root = tmp_path / "MAD-Sim"
    for rel in ("01A/test/good/0.png", "01A/test/good/1.png", "01A/test/Burrs/2.png"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(p)
    monkeypatch.setattr(Dd, "MAD_SIM", root)
    monkeypatch.chdir(tmp_path)
    r = Dd.GuardedReader("phase1", {"selection"}, SPLIT)
    r.image(root / "01A/test/good/0.png")
    with pytest.raises(PermissionError):
        r.image(root / "01A/test/good/1.png")
    with pytest.raises(PermissionError):
        r.image(root / "01A/test/Burrs/2.png")
    with pytest.raises(PermissionError):
        r.raw_bytes(tmp_path / "mad_real" / "x.png")
    assert r.log == [("mad_sim", "01A/test/good/0.png")]
    r.save_log(tmp_path / "log.csv.gz")
    first = (tmp_path / "log.csv.gz").read_bytes()
    r.save_log(tmp_path / "log.csv.gz")
    assert (tmp_path / "log.csv.gz").read_bytes() == first  # deterministic gzip


def test_coverage_of_octahedron():
    cams = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    cov = E.coverage(cams, n=20000)
    # farthest point from all six axes is a cube corner: arccos(1/sqrt(3)) = 54.74 degrees
    assert abs(cov["max_deg"] - 54.7356) < 0.5 and abs(cov["camera_spacing_median_deg"] - 90) < 1e-6


def test_render_stats_background_and_object_share():
    a = np.full((10, 10, 3), 255, np.uint8)
    a[4:6, 4:6] = 0  # 4 of 100 pixels are object
    s = E.render_stats(a)
    assert s["background"] == "#ffffff" and s["object_share"] == 0.04 and (s["width"], s["height"]) == (10, 10)


def test_mask_area_and_summary(tmp_path, monkeypatch):
    m = np.zeros((20, 10), np.uint8)
    m[:2, :5] = 255  # 10 of 200 pixels
    Image.fromarray(m).save(tmp_path / "0_mask.png")
    monkeypatch.chdir(tmp_path)
    r = Dd.GuardedReader("t", set(), SPLIT)
    assert E.mask_area(r, tmp_path / "0_mask.png") == (0.05, 10, 20)
    assert E.summarize_areas([0.0, 0.1])["n_empty"] == 1
    s = E.summarize_areas([0.0005, 0.005, 0.05])
    assert s["median"] == 0.005 and s["share_below_0p1pct"] == 1 / 3 and s["share_below_1pct"] == 2 / 3


def test_nearest_excludes_self():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]], np.float32)
    d, i = E.nearest(x, x, exclude_self=True)
    assert list(i) == [1, 0, 1] and np.allclose(d, [1, 1, 4])


def test_mad_real_needs_explicit_permission(tmp_path, monkeypatch):
    root = tmp_path / "mad_real" / "MAD-Real"
    (root / "Bear" / "test" / "good").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(root / "Bear" / "test" / "good" / "0.jpg")
    monkeypatch.setattr(Dd, "MAD_REAL", root)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError):
        Dd.GuardedReader("phase5", {"selection"}, SPLIT).image(root / "Bear" / "test" / "good" / "0.jpg")
    r = Dd.GuardedReader("phase6", {"mad_real"}, SPLIT)
    r.image(root / "Bear" / "test" / "good" / "0.jpg")
    assert r.log == [("mad_real", "Bear/test/good/0.jpg")]
