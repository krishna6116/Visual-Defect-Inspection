"""Phase 2 unit tests: metrics on hand-worked cases, coreset, nearest neighbour, feature shapes, planted defect."""
from pathlib import Path

import numpy as np
import pytest
import torch

from vdi import metrics as M
from vdi import patchcore as P

WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth"
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="WideResNet-50 weights not downloaded")


# ---------- metrics, worked by hand ----------

def test_image_auroc_hand_cases():
    assert M.image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert M.image_auroc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]) == 0.0
    # pairs (good, bad): (0.1,0.3)>, (0.1,0.2)>, (0.5,0.3)<, (0.5,0.2)< -> 2 of 4
    assert M.image_auroc([0, 0, 1, 1], [0.1, 0.5, 0.3, 0.2]) == 0.5
    assert M.image_auroc([0, 1], [0.7, 0.7]) == 0.5  # a tie counts half


def test_pixel_auroc_hand_case():
    masks = np.array([[[0, 1], [0, 0]]])
    maps = np.array([[[0.1, 0.9], [0.5, 0.95]]])
    # defect pixel 0.9 beats 0.1 and 0.5, loses to 0.95 -> 2/3
    assert abs(M.pixel_auroc(masks, maps) - 2 / 3) < 1e-12


def test_pro_perfect_and_hand_case():
    masks = np.zeros((1, 4, 4), int)
    masks[0, 0, 0] = 1           # region A: 1 pixel
    masks[0, 2:4, 2:4] = 1       # region B: 4 pixels
    perfect = masks * 1.0 + 0.0
    assert M.pro_score(masks, perfect) == pytest.approx(1.0)
    # A scored above every normal pixel; B scored below every normal pixel
    maps = np.full((1, 4, 4), 0.5)
    maps[0, 0, 0] = 1.0
    maps[0, 2:4, 2:4] = 0.0
    # until FPR reaches 1 (all normals at 0.5), PRO = 0.5 (only A found) -> mean over [0, 0.3] is 0.5
    assert M.pro_score(masks, maps) == pytest.approx(0.5)


def test_pro_regions_weigh_equally():
    masks = np.zeros((1, 1, 30), int)
    masks[0, 0, :10] = 1         # big region, 10 pixels (score 0: missed)
    masks[0, 0, 29] = 1          # small region, 1 pixel (score 1: found)
    maps = np.full((1, 1, 30), 0.5)  # normal pixels 10..28 sit in between
    maps[0, 0, :10] = 0.0
    maps[0, 0, 29] = 1.0
    # PRO is 0.5 at every FPR up to 1: half the regions found. Pixel-weighted overlap would be 1/11.
    assert M.pro_score(masks, maps) == pytest.approx(0.5)
    # one normal pixel tied with the missed region: the curve rises linearly from (0, 0.5) to (1, 1)
    # and is interpolated at FPR 0.3: mean of 0.5 and 0.65 = 0.575
    m2 = np.zeros((1, 1, 12), int)
    m2[0, 0, :10] = 1
    m2[0, 0, 11] = 1
    s2 = np.zeros((1, 1, 12))
    s2[0, 0, 11] = 1.0
    assert M.pro_score(m2, s2) == pytest.approx(0.575)


# ---------- coreset and nearest neighbour ----------

def test_pairwise_and_nearest_match_cdist():
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(50, 7, generator=g), torch.randn(30, 7, generator=g)
    assert torch.allclose(P.pairwise_dist(a, b), torch.cdist(a, b), atol=1e-4)
    assert torch.allclose(P.nearest_distance(a, b, chunk=8), torch.cdist(a, b).min(1).values, atol=1e-4)


def test_greedy_coreset_spreads_out():
    # two tight clusters far apart: a 2-point coreset must take one point from each
    g = torch.Generator().manual_seed(0)
    pts = torch.cat([torch.randn(50, 2, generator=g) * 0.01, torch.randn(50, 2, generator=g) * 0.01 + 10])
    idx = P.approx_greedy_coreset(pts, ratio=0.02, proj_dim=2)
    assert len(idx) == 2 and {int(i >= 50) for i in idx} == {0, 1}


def test_coreset_is_deterministic_and_unique():
    x = torch.randn(400, 16, generator=torch.Generator().manual_seed(3))
    a, b = P.approx_greedy_coreset(x, 0.1), P.approx_greedy_coreset(x, 0.1)
    assert (a == b).all() and len(set(a.tolist())) == len(a) == 40


def test_heatmap_shape_and_peak():
    s = torch.zeros(1, 784)
    s[0, 14 * 28 + 7] = 5.0  # row 14, column 7
    m = P.heatmap(s)
    assert m.shape == (1, 224, 224)
    r, c = np.unravel_index(m[0].argmax(), m[0].shape)
    assert abs(r - (14 * 8 + 4)) <= 4 and abs(c - (7 * 8 + 4)) <= 4


# ---------- features and a planted defect (need the pretrained weights) ----------

@needs_weights
def test_embed_shape():
    from vdi import features as Fe
    torch.set_num_threads(1)
    f = Fe.embed(Fe.Backbone(), torch.zeros(1, 3, 224, 224))
    assert f.shape == (1, 784, 1024) and f.dtype == torch.float32


@needs_weights
def test_planted_defect_is_the_heatmap_peak():
    """Train on a plain textured image; the same image with one bright blob must peak on the blob."""
    from PIL import Image, ImageDraw
    from vdi import features as Fe
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    base = (rng.normal(120, 6, (256, 256, 3))).clip(0, 255).astype(np.uint8)
    train = [Image.fromarray(np.roll(base, k, axis=1)) for k in range(0, 40, 5)]
    bb = Fe.Backbone()
    model = P.PatchCore(ratio=0.25).fit(Fe.embed(bb, torch.stack([Fe.to_input(im) for im in train])))
    test = Image.fromarray(base.copy())
    ImageDraw.Draw(test).ellipse((150, 60, 175, 85), fill=(255, 255, 255))  # blob centre (162, 72) in 256 frame
    scores, patch = model.score(Fe.embed(bb, Fe.to_input(test)[None]))
    m = P.heatmap(patch)[0]
    r, c = np.unravel_index(m.argmax(), m.shape)
    # centre crop removes 16 pixels per side: blob centre is (x=146, y=56) in the 224 frame
    assert abs(c - 146) <= 16 and abs(r - 56) <= 16
    clean, _ = model.score(Fe.embed(bb, Fe.to_input(Image.fromarray(base))[None]))
    assert scores[0] > clean[0]
