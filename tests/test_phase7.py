import numpy as np
import torch

from vdi import export as X
from vdi import features as Fe
from vdi import patchcore as P


class _Fake(torch.nn.Module):
    """Stands in for WideResNet: fixed random layer2 / layer3 maps (no weights download)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.f2 = torch.randn(1, 512, 28, 28, generator=g)
        self.f3 = torch.randn(1, 1024, 14, 14, generator=g)
        self.stem = torch.nn.Identity()
        self.layer2 = lambda x: self.f2
        self.layer3 = lambda x: self.f3

    def forward(self, x):
        return self.f2, self.f3


def test_export_embedding_equals_patchcore_embedding():
    fake = _Fake()
    ins = X.Inspector(fake)
    x = torch.rand(1, 3, 224, 224)
    mine = ins.features(x)
    ref = Fe.embed(fake, x)[0]
    assert torch.allclose(mine, ref, atol=1e-5)


def test_in_graph_scoring_equals_nearest_distance():
    fake = _Fake()
    ins = X.Inspector(fake)
    x = torch.rand(1, 3, 224, 224)
    bank = torch.randn(300, 1024)
    patch, score = ins(x, bank)
    ref = P.nearest_distance(ins.features(x), bank)
    assert torch.allclose(patch, ref, atol=1e-3)
    assert float(score) == float(patch.max())


def test_bank_file_roundtrip(tmp_path):
    b = np.random.default_rng(0).standard_normal((7, 1024)).astype(np.float32)
    got = X.load_bank(X.save_bank(b, tmp_path / "b.f16"))
    assert got.dtype == np.float16 and got.shape == (7, 1024)
    assert np.array_equal(got, b.astype(np.float16))
