"""MAD-Sim test split: selection / calibration / test, per toy and stratified by folder (Burrs, Missing, Stains, good).

The rule (fixed before any MAD-Sim test pixel was read; see prereg/split_madsim.json):
for each toy (sorted folder name, index t) and each test folder (sorted name, index k), the image numbers
0..n-1 are permuted with numpy.random.default_rng([SEED, t, k]); the first round(0.3 n) go to selection,
the next round(0.2 n) to calibration, the rest to test.

* selection   (~30%): EDA in Phase 1, choosing methods in Phase 4
* calibration (~20%): thresholds in Phase 5
* test        (~50%): opened once, at the end of Phase 5
Training images (train/good) are not split: they are all good and all used for training.
"""
from __future__ import annotations

import numpy as np

SEED = 20261130
FRACTIONS = {"selection": 0.3, "calibration": 0.2, "test": 0.5}
SPLITS = tuple(FRACTIONS)


def split_folder(n: int, toy_index: int, folder_index: int) -> dict[str, list[int]]:
    perm = np.random.default_rng([SEED, toy_index, folder_index]).permutation(n).tolist()
    n_sel = round(FRACTIONS["selection"] * n)
    n_cal = round(FRACTIONS["calibration"] * n)
    return {"selection": sorted(perm[:n_sel]),
            "calibration": sorted(perm[n_sel:n_sel + n_cal]),
            "test": sorted(perm[n_sel + n_cal:])}


def build_split(test_counts: dict[str, dict[str, int]]) -> dict:
    """test_counts: {toy: {folder: n_images}} (from results/phase0/counts.json)."""
    out = {}
    for t, toy in enumerate(sorted(test_counts)):
        out[toy] = {f: split_folder(n, t, k) for k, (f, n) in enumerate(sorted(test_counts[toy].items()))}
    return out


def test_counts_from_phase0(counts: dict) -> dict[str, dict[str, int]]:
    return {toy: dict(s["test"]) for toy, s in counts["mad_sim"]["classes"].items()}


def which_split(split: dict, toy: str, folder: str, number: int) -> str:
    for name in SPLITS:
        if number in split[toy][folder][name]:
            return name
    raise KeyError(f"{toy}/{folder}/{number} is not in the split")
