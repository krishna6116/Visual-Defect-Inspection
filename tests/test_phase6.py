import math

from scripts import verify_phase6 as V6


def test_binom_sf_matches_closed_form():
    # P(X >= 1) for n=221, p=0.01 is 1 - 0.99^221
    assert abs(V6.binom_sf(1, 221, 0.01) - (1 - 0.99 ** 221)) < 1e-12
    assert V6.binom_sf(0, 10, 0.3) == 1.0 or math.isclose(V6.binom_sf(0, 10, 0.3), 1.0)


def test_ks_stat_extremes():
    assert V6.ks_stat([1, 2, 3], [4, 5, 6]) == 1.0
    assert V6.ks_stat([1, 2, 3], [1, 2, 3]) == 0.0
    assert abs(V6.ks_stat([1, 2, 3, 4], [3, 4, 5, 6]) - 0.5) < 1e-12
