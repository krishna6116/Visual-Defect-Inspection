"""Phase 5 unit tests: conformal threshold, review band, decisions and costs on hand-worked cases."""
import numpy as np
import pytest

from vdi import decide as D


def test_crc_low_threshold_hand_case():
    # 9 defective scores; alpha = 0.2: need (9 * k/9 + 1) / 10 <= 0.2, i.e. at most k = 1 score below t
    d = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert D.crc_low_threshold(d, alpha=0.2) == 2  # t = 2: one score (1) below -> (1 + 1)/10 = 0.2
    # alpha = 0.1: (k + 1)/10 <= 0.1 -> k = 0 -> t = 1 (nothing accepted below the lowest defect)
    assert D.crc_low_threshold(d, alpha=0.1) == 1


def test_crc_needs_enough_defects():
    # with n = 50 and alpha = 0.01, (0 + 1)/51 > 0.01: no candidate qualifies -> the smallest score
    d = np.arange(50.0)
    assert D.crc_low_threshold(d, alpha=0.01) == 0.0
    # with n = 300: (k + 1)/301 <= 0.01 -> k <= 2.01 -> k = 2 scores below t -> t = third smallest
    d = np.arange(300.0)
    assert D.crc_low_threshold(d, alpha=0.01) == 2.0


def test_crc_controls_miss_rate_on_average():
    rng = np.random.default_rng(1)
    sim = D.coverage_simulation(rng.normal(3, 1, 2000), n_cal=800, alpha=0.05, runs=300, seed=2)
    assert sim["mean_miss_rate"] <= 0.05 + 0.01


def test_band_shares_and_decisions():
    good, defect = [0, 1, 2, 3], [2, 4, 5, 6]
    sh = D.band_shares(good, defect, t_low=2, h=5)
    assert sh == {"good_accept": 0.5, "good_review": 0.5, "good_reject": 0.0,
                  "defect_accept": 0.0, "defect_review": 0.5, "defect_reject": 0.5}
    assert list(D.decide([1.9, 2, 4.9, 5], 2, 5)) == ["accept", "review", "review", "reject"]


def test_high_threshold_respects_capacity():
    good = np.linspace(0, 10, 101)  # uniform good scores
    defect = np.full(20, 20.0)
    t = 5.0
    h = D.high_threshold(good, defect, t, capacity=0.10, mix=0.0)
    sh = D.band_shares(good, defect, t, h)
    assert h > t and sh["good_review"] <= 0.10 + 1e-12  # a real review band, within capacity (erratum: largest h)
    # the next larger candidate would exceed capacity
    nxt = min(x for x in good if x > h)
    assert D.band_shares(good, defect, t, nxt)["good_review"] > 0.10
    # 10 of 101 goods in [5, 6): review share 0.099; h = 6.0
    assert h == pytest.approx(6.0)


def test_high_threshold_can_review_everything_when_capacity_allows():
    assert D.high_threshold([1, 2, 3], [9], t_low=0.5, capacity=1.0, mix=0.0) == np.inf


def test_costs_hand_case():
    sh = {"good_accept": 0.8, "good_review": 0.1, "good_reject": 0.1,
          "defect_accept": 0.01, "defect_review": 0.29, "defect_reject": 0.7}
    c = {"miss": 100, "scrap_good": 10, "review": 1}
    # three-way: good 0.1*1 + 0.1*10 = 1.1; defect 0.01*100 + 0.29*1 = 1.29; 1000*(0.95*1.1 + 0.05*1.29) = 1109.5
    assert D.cost_per_1000(sh, "three_way", c, mix=0.05) == pytest.approx(1109.5)
    # single threshold: good (0.1 + 0.1)*10 = 2; defect 0.01*100 = 1; 1000*(0.95*2 + 0.05*1) = 1950
    assert D.cost_per_1000(sh, "single_threshold", c, mix=0.05) == pytest.approx(1950)
    assert D.cost_per_1000(sh, "human_all", c) == 1000
