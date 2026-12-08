"""Phase 5 trust layer: accept / review / reject with a conformal miss-rate guarantee (prereg/phase5_addendum.json).

* Low threshold t (conformal risk control for the false-negative rate, Angelopoulos et al. 2022): the largest t among
  the defective calibration scores with (n * FNR_hat(t) + 1) / (n + 1) <= alpha, FNR_hat(t) = share of defective
  calibration scores strictly below t. Accept z < t. Guarantee: the expected miss rate on new parts like the
  calibration parts is at most alpha.
* High threshold h: the LARGEST candidate >= t whose expected review share at the assumed defect mix is at most the
  reviewer capacity (prereg/phase5_erratum.json: the original "smallest" wording always gives h = t, i.e. no review).
  Review t <= z < h, reject z >= h.
* Cost model: every number is an ASSUMPTION (see COSTS) and is reported with a sensitivity table.
"""
from __future__ import annotations

import numpy as np

ALPHA = 0.01
CAPACITY = 0.10
DEFECT_MIX = 0.05  # ASSUMPTION: share of defective parts on the production line
COSTS = {"miss": 100.0, "scrap_good": 10.0, "review": 1.0}  # ASSUMPTIONS, relative units per part
MISS_COSTS = (20.0, 100.0, 500.0)  # sensitivity


def crc_low_threshold(defect_scores, alpha: float = ALPHA) -> float:
    d = np.sort(np.asarray(defect_scores, dtype=np.float64))
    n = len(d)
    best = None
    for t in d:  # candidates: each defective calibration score
        fnr = np.searchsorted(d, t, side="left") / n  # share strictly below t
        if (n * fnr + 1) / (n + 1) <= alpha:
            best = t if best is None or t > best else best
    return float(d[0] if best is None else best)


def band_shares(good, defect, t_low: float, h: float) -> dict:
    g, d = np.asarray(good, float), np.asarray(defect, float)
    return {"good_accept": float((g < t_low).mean()), "good_review": float(((g >= t_low) & (g < h)).mean()),
            "good_reject": float((g >= h).mean()), "defect_accept": float((d < t_low).mean()),
            "defect_review": float(((d >= t_low) & (d < h)).mean()), "defect_reject": float((d >= h).mean())}


def review_share(sh: dict, mix: float = DEFECT_MIX) -> float:
    return (1 - mix) * sh["good_review"] + mix * sh["defect_review"]


def high_threshold(good, defect, t_low: float, capacity: float = CAPACITY, mix: float = DEFECT_MIX) -> float:
    """Largest candidate h >= t_low whose review share is within capacity (the share never falls as h grows)."""
    cands = np.unique(np.r_[t_low, [x for x in np.r_[good, defect] if x > t_low], np.inf])
    best = float(t_low)
    for h in cands:  # ascending
        if review_share(band_shares(good, defect, t_low, h), mix) <= capacity:
            best = float(h)
        else:
            break
    return best


def decide(z, t_low: float, h: float) -> np.ndarray:
    z = np.asarray(z, float)
    return np.where(z < t_low, "accept", np.where(z < h, "review", "reject"))


def cost_per_1000(sh: dict, policy: str, costs: dict = COSTS, mix: float = DEFECT_MIX) -> float:
    """Expected cost per 1,000 parts. Humans are assumed to decide every reviewed part correctly (ASSUMPTION)."""
    if policy == "human_all":
        return 1000 * costs["review"]
    if policy == "single_threshold":  # no human: everything not accepted is rejected
        good = (sh["good_review"] + sh["good_reject"]) * costs["scrap_good"]
        defect = sh["defect_accept"] * costs["miss"]
    elif policy == "three_way":
        good = sh["good_review"] * costs["review"] + sh["good_reject"] * costs["scrap_good"]
        defect = sh["defect_accept"] * costs["miss"] + sh["defect_review"] * costs["review"]
    else:
        raise ValueError(policy)
    return 1000 * ((1 - mix) * good + mix * defect)


def coverage_simulation(defect_scores, n_cal: int, alpha: float = ALPHA, runs: int = 1000, seed: int = 0) -> dict:
    """Re-split defective scores into calibration (n_cal) and evaluation parts; miss rate on the evaluation part."""
    d = np.asarray(defect_scores, float)
    rng = np.random.default_rng(seed)
    misses = np.empty(runs)
    for i in range(runs):
        perm = rng.permutation(len(d))
        t = crc_low_threshold(d[perm[:n_cal]], alpha)
        misses[i] = (d[perm[n_cal:]] < t).mean()
    return {"runs": runs, "n_cal": n_cal, "n_eval": len(d) - n_cal, "mean_miss_rate": float(misses.mean()),
            "share_runs_at_or_below_alpha": float((misses <= alpha).mean()),
            "miss_rate_p95": float(np.percentile(misses, 95)), "misses": misses.tolist()}
