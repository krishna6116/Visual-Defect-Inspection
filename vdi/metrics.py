"""Anomaly-detection metrics: image AUROC, pixel AUROC and PRO.

* Image AUROC: chance a random defective image scores higher than a random good one (ties count half).
* Pixel AUROC: the same over every pixel of every test image of a category (defect pixel vs normal pixel).
* PRO (per-region overlap, Bergmann et al. 2020/2021): each connected defect region counts equally, so many
  small defects are not hidden by one large stain. For a threshold t: PRO(t) = mean over regions of the share
  of the region's pixels scoring >= t; FPR(t) = share of normal pixels (in all test images) scoring >= t.
  The PRO curve is integrated from FPR 0 to 0.3 and divided by 0.3 (so 1.0 is perfect), as in the MVTec AD
  evaluation code.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

PRO_FPR_LIMIT = 0.3


def image_auroc(labels, scores) -> float:
    return float(roc_auc_score(np.asarray(labels, dtype=int), np.asarray(scores, dtype=np.float64)))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    return float(roc_auc_score(masks.reshape(-1).astype(np.uint8), maps.reshape(-1).astype(np.float64)))


def pro_curve(masks: np.ndarray, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FPR and PRO at every distinct score, from the highest threshold down."""
    masks = masks.astype(bool)
    weights = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    labelled = []
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=int))  # 8-connected regions
        labelled.append((i, lab, n))
        n_regions += n
    if n_regions == 0:
        raise ValueError("no defect regions")
    for i, lab, n in labelled:
        for r in range(1, n + 1):
            region = lab == r
            weights[i][region] = 1.0 / (region.sum() * n_regions)
    normal = ~masks
    n_normal = normal.sum()
    s = maps.reshape(-1).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    fpr = np.cumsum(normal.reshape(-1)[order]) / n_normal
    pro = np.cumsum(weights.reshape(-1)[order])
    last_of_tie = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]  # thresholds at distinct scores
    return np.r_[0.0, fpr[last_of_tie]], np.r_[0.0, pro[last_of_tie]]


def pro_score(masks: np.ndarray, maps: np.ndarray, limit: float = PRO_FPR_LIMIT) -> float:
    fpr, pro = pro_curve(masks, maps)
    keep = fpr <= limit
    x, y = fpr[keep], pro[keep]
    if x[-1] < limit:  # interpolate the curve at exactly the limit
        j = np.searchsorted(fpr, limit)
        y_lim = pro[j - 1] + (pro[j] - pro[j - 1]) * (limit - fpr[j - 1]) / (fpr[j] - fpr[j - 1])
        x, y = np.r_[x, limit], np.r_[y, y_lim]
    return float(np.trapezoid(y, x) / limit)
