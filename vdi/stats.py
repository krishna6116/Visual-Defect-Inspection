"""Statistics for comparing detectors: per-toy AUROC, the paired bootstrap of the primary metric, and Holm.

Primary metric (prereg/phase3_criteria.json): mean over toys of per-toy image AUROC.
Paired bootstrap: in every resample, each toy's good images and defective images are resampled separately with
replacement, and both methods are scored on the same resampled images, so the difference keeps their pairing.

Fast form: for one toy, W[i, j] = 1 if defective image j outscores good image i, 0.5 for a tie, else 0. AUROC is the
mean of W. A bootstrap resample draws counts c_good and c_def (multinomial), and its AUROC is
c_good @ W @ c_def / (G * D), so thousands of resamples cost one matrix product each.
"""
from __future__ import annotations

import numpy as np


def win_matrix(good: np.ndarray, bad: np.ndarray) -> np.ndarray:
    g, b = np.asarray(good, float)[:, None], np.asarray(bad, float)[None, :]
    return (b > g) + 0.5 * (b == g)


def auroc(labels, scores) -> float:
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    return float(win_matrix(scores[~labels], scores[labels]).mean())


def boot_counts(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(float)


def bootstrap_primary(per_toy: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    """per_toy: {toy: (labels, scores_a, scores_b)}. Returns point estimates and resampled values of
    mean-over-toys AUROC for a, b and b - a."""
    rng = np.random.default_rng(seed)
    toys = sorted(per_toy)
    sum_a, sum_b = np.zeros(n_boot), np.zeros(n_boot)
    point_a, point_b = [], []
    for toy in toys:
        labels, sa, sb = (np.asarray(x) for x in per_toy[toy])
        labels = labels.astype(bool)
        wa = win_matrix(sa[~labels], sa[labels])
        wb = win_matrix(sb[~labels], sb[labels])
        point_a.append(wa.mean())
        point_b.append(wb.mean())
        G, D = wa.shape
        cg, cd = boot_counts(G, n_boot, rng), boot_counts(D, n_boot, rng)
        sum_a += np.einsum("ng,gd,nd->n", cg, wa, cd) / (G * D)
        sum_b += np.einsum("ng,gd,nd->n", cg, wb, cd) / (G * D)
    k = len(toys)
    a, b = sum_a / k, sum_b / k
    diff = b - a
    return {"a": float(np.mean(point_a)), "b": float(np.mean(point_b)), "diff": float(np.mean(point_b) - np.mean(point_a)),
            "a_ci95": np.percentile(a, [2.5, 97.5]).tolist(), "b_ci95": np.percentile(b, [2.5, 97.5]).tolist(),
            "diff_ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
            "p_one_sided_b_not_better": float((diff <= 0).mean()), "n_boot": n_boot, "seed": seed}


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    """Holm step-down: returns adjusted p-values and which hypotheses are rejected."""
    names = sorted(pvalues, key=pvalues.get)
    m, running = len(names), 0.0
    out = {}
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = {"p": pvalues[name], "p_holm": running, "reject": running < alpha}
    return out
