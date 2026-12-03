"""Phase 3 unit tests: bootstrap and Holm on hand-worked cases, and the naive baseline on synthetic images."""
import numpy as np
import pytest

from vdi import baselines as B
from vdi import stats as S


def test_win_matrix_and_auroc_hand_case():
    w = S.win_matrix([0.1, 0.5], [0.3, 0.5])
    assert w.tolist() == [[1, 1], [0, 0.5]]
    assert S.auroc([0, 0, 1, 1], [0.1, 0.5, 0.3, 0.5]) == pytest.approx(2.5 / 4)


def test_bootstrap_point_estimates_and_identical_methods():
    per_toy = {"A": ([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]),
               "B": ([0, 1, 1], [0.5, 0.4, 0.6], [0.5, 0.4, 0.6])}
    r = S.bootstrap_primary(per_toy, n_boot=500, seed=1)
    assert r["a"] == pytest.approx((1.0 + 0.5) / 2) and r["diff"] == 0
    assert r["diff_ci95"] == [0.0, 0.0] and r["p_one_sided_b_not_better"] == 1.0


def test_bootstrap_detects_a_clearly_better_method():
    rng = np.random.default_rng(0)
    per_toy = {}
    for t in range(5):
        labels = np.r_[np.zeros(20), np.ones(40)]
        a = rng.normal(0, 1, 60) + labels * 0.3        # weak detector
        b = rng.normal(0, 1, 60) + labels * 3.0        # strong detector
        per_toy[t] = (labels, a, b)
    r = S.bootstrap_primary(per_toy, n_boot=2000, seed=0)
    assert r["diff"] > 0.2 and r["diff_ci95"][0] > 0 and r["p_one_sided_b_not_better"] < 0.01


def test_bootstrap_resample_matches_direct_auroc():
    """The fast count form equals AUROC computed on an explicitly resampled set."""
    rng = np.random.default_rng(3)
    good, bad = rng.normal(0, 1, 7), rng.normal(1, 1, 9)
    w = S.win_matrix(good, bad)
    cg = np.bincount([0, 0, 3, 6, 2, 2, 5], minlength=7).astype(float)
    cd = np.bincount([1, 1, 1, 4, 8, 0, 2, 2, 7], minlength=9).astype(float)
    direct = S.auroc(np.r_[np.zeros(7), np.ones(9)],
                     np.r_[np.repeat(good, cg.astype(int)), np.repeat(bad, cd.astype(int))])
    assert cg @ w @ cd / (7 * 9) == pytest.approx(direct)


def test_holm_hand_case():
    out = S.holm({"C1": 0.01, "C2": 0.04, "C3": 0.03, "C4": 0.5})
    # sorted: C1 0.01*4=0.04, C3 0.03*3=0.09, C2 0.04*2=0.08 -> max(0.09, 0.08)=0.09, C4 0.5*1=0.5
    assert out["C1"]["p_holm"] == pytest.approx(0.04) and out["C1"]["reject"]
    assert out["C3"]["p_holm"] == pytest.approx(0.09) and not out["C3"]["reject"]
    assert out["C2"]["p_holm"] == pytest.approx(0.09) and not out["C2"]["reject"]
    assert out["C4"]["p_holm"] == pytest.approx(0.5) and not out["C4"]["reject"]


def test_naive_diff_finds_the_matching_view_and_the_spot():
    rng = np.random.default_rng(0)
    train = np.stack([np.clip(rng.normal(0.5, 0.2, (224, 224)), 0, 1).astype(np.float32) for _ in range(5)])
    test = train[3].copy()
    test[100:110, 150:160] = 1.0 - test[100:110, 150:160]  # a planted defect
    scores, maps, nn = B.NaiveDiff().fit(train).score(test[None])
    r, c = np.unravel_index(maps[0].argmax(), maps[0].shape)
    assert nn[0] == 3 and 95 <= r <= 115 and 145 <= c <= 165
    clean, _, _ = B.NaiveDiff().fit(train).score(train[3][None])
    assert scores[0] > clean[0] and clean[0] < 1e-6
