"""The MAD-Sim split is deterministic, disjoint, complete and close to 30/20/50 in every folder."""
import json
from pathlib import Path

from vdi import splits as S


def test_split_folder_disjoint_complete_and_sized():
    for n in (5, 20, 36, 67, 157):
        parts = S.split_folder(n, 3, 1)
        allx = parts["selection"] + parts["calibration"] + parts["test"]
        assert sorted(allx) == list(range(n))
        assert len(parts["selection"]) == round(0.3 * n) and len(parts["calibration"]) == round(0.2 * n)


def test_split_is_deterministic_and_differs_by_folder():
    assert S.split_folder(40, 0, 0) == S.split_folder(40, 0, 0)
    assert S.split_folder(40, 0, 0) != S.split_folder(40, 0, 1)


def test_committed_split_matches_rule():
    doc = json.loads(Path("prereg/split_madsim.json").read_text())
    counts = json.loads(Path("results/phase0/counts.json").read_text())
    assert doc["seed"] == S.SEED
    assert doc["split"] == S.build_split(S.test_counts_from_phase0(counts))


def test_which_split():
    split = {"A": {"good": {"selection": [1], "calibration": [0], "test": [2]}}}
    assert S.which_split(split, "A", "good", 0) == "calibration"
