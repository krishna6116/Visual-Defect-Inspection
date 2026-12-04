"""PatchCore memory bank, approximate greedy coreset and nearest-neighbour scoring (authors' released method).

* Memory bank: all patch features of the good training images of one category.
* Coreset: keep 10% of them, chosen greedily so every bank vector is close to a kept one
  ("minimax facility location"). To make this cheap, distances during selection use a random
  projection to 128 dimensions; selection starts from the mean distance to 10 random points.
* Score: each test patch's Euclidean distance to its nearest coreset vector (1 neighbour).
  Image score = the largest patch score. Heatmap = 28 x 28 patch scores, bilinear to 224 x 224,
  Gaussian smoothing with sigma 4.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

CORESET_RATIO = 0.10
PROJECTION_DIM = 128
START_POINTS = 10
SIGMA = 4
SEED = 0


def pairwise_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distances (len(a), len(b)) via |a|^2 + |b|^2 - 2ab, as in the authors' code."""
    aa = (a * a).sum(1, keepdim=True)
    bb = (b * b).sum(1, keepdim=True).T
    return (aa + bb - 2 * a @ b.T).clamp_(min=0).sqrt_()


def random_projection(dim_in: int, dim_out: int, seed: int) -> torch.Tensor:
    """Weights of torch.nn.Linear(dim_in, dim_out, bias=False) with its default init, from a fixed seed."""
    g = torch.Generator().manual_seed(seed)
    bound = 1.0 / dim_in ** 0.5
    return (torch.rand(dim_out, dim_in, generator=g) * 2 - 1) * bound


def greedy_on_projection(z: torch.Tensor, k: int, seed: int = SEED, n_start: int = START_POINTS) -> np.ndarray:
    """Greedy minimax selection of k rows of an already projected matrix z (N, d). Indices in selection order."""
    n = len(z)
    with torch.no_grad():
        rng = np.random.default_rng(seed)
        start = rng.choice(n, min(n_start, n), replace=False)
        min_d = pairwise_dist(z, z[start]).mean(1)
        zz = (z * z).sum(1)
        chosen = np.empty(k, dtype=np.int64)
        for i in range(k):
            j = int(torch.argmax(min_d))
            chosen[i] = j
            d = (zz + zz[j] - 2 * (z @ z[j])).clamp_(min=0).sqrt_()
            torch.minimum(min_d, d, out=min_d)
    return chosen


def project(features, dim_in: int, proj_dim: int = PROJECTION_DIM, seed: int = SEED, chunk: int = 65536) -> torch.Tensor:
    """Random projection of (N, dim_in) rows, in chunks so a memory-mapped array never loads whole."""
    if dim_in == proj_dim:
        return torch.as_tensor(np.asarray(features))
    w = random_projection(dim_in, proj_dim, seed).T
    out = torch.empty(len(features), proj_dim)
    with torch.no_grad():
        for s in range(0, len(features), chunk):
            out[s:s + chunk] = torch.as_tensor(np.asarray(features[s:s + chunk])) @ w
    return out


def approx_greedy_coreset(features: torch.Tensor, ratio: float = CORESET_RATIO, seed: int = SEED,
                          proj_dim: int = PROJECTION_DIM, n_start: int = START_POINTS, k: int | None = None) -> np.ndarray:
    """Indices of the coreset, in selection order (k rows, or int(N * ratio) when k is not given)."""
    with torch.no_grad():
        z = features @ random_projection(features.shape[1], proj_dim, seed).T if features.shape[1] != proj_dim else features
    return greedy_on_projection(z, int(len(features) * ratio) if k is None else k, seed, n_start)


def nearest_distance(queries: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Distance from each query to its nearest bank vector (exact, chunked to bound memory)."""
    out = torch.empty(len(queries))
    bb = (bank * bank).sum(1)
    with torch.no_grad():
        for s in range(0, len(queries), chunk):
            q = queries[s:s + chunk]
            d2 = (q * q).sum(1, keepdim=True) + bb[None, :] - 2 * q @ bank.T
            out[s:s + chunk] = d2.min(1).values.clamp_(min=0).sqrt_()
    return out


def heatmap(patch_scores: torch.Tensor, grid: int = 28, size: int = 224, sigma: float = SIGMA) -> np.ndarray:
    """(B, grid*grid) patch scores -> (B, size, size) smoothed anomaly maps."""
    s = patch_scores.reshape(-1, 1, grid, grid)
    up = F.interpolate(s, size=size, mode="bilinear", align_corners=False)[:, 0].numpy()
    return np.stack([ndimage.gaussian_filter(m, sigma=sigma) for m in up])


class PatchCore:
    def __init__(self, ratio: float = CORESET_RATIO, seed: int = SEED):
        self.ratio, self.seed = ratio, seed
        self.bank: torch.Tensor | None = None

    def fit(self, train_feats: torch.Tensor) -> "PatchCore":
        """train_feats: (N_images, 784, D) or (N_patches, D)."""
        flat = train_feats.reshape(-1, train_feats.shape[-1])
        idx = approx_greedy_coreset(flat, self.ratio, self.seed)
        self.coreset_index = idx
        self.bank = flat[torch.from_numpy(idx)].clone()
        return self

    def score(self, test_feats: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """test_feats (B, 784, D) -> image scores (B,), patch scores (B, 784)."""
        b, p, d = test_feats.shape
        patch = nearest_distance(test_feats.reshape(-1, d), self.bank).reshape(b, p)
        return patch.max(1).values.numpy(), patch
