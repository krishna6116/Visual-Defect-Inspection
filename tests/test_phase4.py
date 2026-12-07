"""Phase 4 unit tests: dihedral variants, retrieval, matched scoring, chunked projection, coreset by fixed k."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from vdi import patchcore as P
from vdi import pose as Q

DINO = Path.home() / ".cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m"
needs_dino = pytest.mark.skipif(not DINO.exists(), reason="DINOv2 weights not downloaded")


def test_dihedral_variants_are_the_eight_distinct_symmetries():
    a = np.arange(12, dtype=np.uint8).reshape(3, 4)
    im = Image.fromarray(a)
    outs = [np.asarray(Q.dihedral_variant(im, v)) for v in range(8)]
    assert np.array_equal(outs[0], a)
    assert np.array_equal(outs[2], a[::-1, ::-1])                      # 180 degrees
    assert np.array_equal(outs[4], a[:, ::-1])                         # mirror
    assert np.array_equal(outs[1], np.rot90(a, 1))                     # PIL ROTATE_90 is counter-clockwise
    assert len({o.tobytes() + bytes(o.shape) for o in outs}) == 8      # all eight differ


def test_retrieval_picks_most_similar_and_breaks_ties_low():
    train = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0], [0.7, 0.7]])
    test = torch.tensor([[1.0, 0.1]])
    idx = Q.retrieve(test / test.norm(), train / train.norm(dim=1, keepdim=True), 3)
    assert idx[0].tolist() == [0, 2, 3]


def test_score_matched_uses_only_the_retrieved_views():
    g = torch.Generator().manual_seed(0)
    train = torch.randn(6, 5, 4, generator=g)
    test = train[[2]] + 0.1 * torch.randn(1, 5, 4, generator=g)
    scores, patch, idx = Q.score_matched(train, test, k=1)
    assert idx[0, 0] == 2
    # the |a|^2 + |b|^2 - 2ab form (as in PatchCore) loses precision for tiny distances; real patch distances are ~1
    assert torch.allclose(patch[0], torch.cdist(test[0], train[2]).min(1).values, atol=1e-3)


def test_chunked_projection_equals_full_and_fixed_k_coreset():
    x = torch.randn(1000, 64, generator=torch.Generator().manual_seed(1))
    z_full = x @ P.random_projection(64, 16, 0).T
    z_chunk = P.project(x.numpy(), 64, proj_dim=16, chunk=97)
    assert torch.allclose(z_full, z_chunk, atol=1e-5)
    a = P.approx_greedy_coreset(x, proj_dim=16, k=37)
    b = P.greedy_on_projection(z_full, 37)
    assert len(a) == 37 and (a == b).all()
    assert (P.approx_greedy_coreset(x, ratio=0.05, proj_dim=16) == P.approx_greedy_coreset(x, proj_dim=16, k=50)).all()


@needs_dino
def test_dino_feature_shapes():
    torch.set_num_threads(1)
    d = Q.Dino()
    for size, grid in ((224, 16), (448, 32)):
        f = d(torch.zeros(1, 3, size, size))
        assert f.shape == (1, grid * grid, Q.DINO_DIM)
