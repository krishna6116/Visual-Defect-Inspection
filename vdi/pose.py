"""Phase 4 candidates for angle robustness (prereg/phase3_criteria.json, details in prereg/phase4_addendum.json).

C1  DINOv2 ViT-S/14 patch features (input 224 or 448), 3 x 3 average pooling, PatchCore-10% bank.
C2  PatchCore bank built from rotated (and mirrored) training views; same bank size as B1.
C3  Angle-matched memory: score each test image only against the k most similar training views.
C4  C1 combined with the better of C2 and C3.

All scoring is 1-nearest-neighbour Euclidean distance; image score = maximum patch score.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from vdi import patchcore as P

DINO_NAME = "vit_small_patch14_dinov2.lvd142m"
DINO_DIM = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------- C1: DINOv2 features ----------

def dino_transform(size: int):
    return transforms.Compose([transforms.Resize(size * 256 // 224), transforms.CenterCrop(size), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class Dino(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.net = timm.create_model(DINO_NAME, pretrained=True, dynamic_img_size=True).eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Images (B, 3, S, S) -> patch features (B, (S/14)^2, 384) after 3 x 3 average pooling."""
        tokens = self.net.forward_features(x)[:, self.net.num_prefix_tokens:]  # drop the class token
        b, n, d = tokens.shape
        g = int(round(n ** 0.5))
        fmap = tokens.transpose(1, 2).reshape(b, d, g, g)
        fmap = F.avg_pool2d(fmap, kernel_size=3, stride=1, padding=1, count_include_pad=True)
        return fmap.reshape(b, d, g * g).transpose(1, 2).contiguous()


# ---------- C2: rotated and mirrored views ----------

ROT = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)


def dihedral_variant(im: Image.Image, v: int) -> Image.Image:
    """v = 0..3: rotate the view by 0/90/180/270 degrees; v = 4..7: the same rotations of its mirror image."""
    base = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if v >= 4 else im
    t = ROT[v % 4]
    return base if t is None else base.transpose(t)


C2_SETTINGS = {"rot4": 4, "rot8": 8}


# ---------- C3: angle-matched memory ----------

def descriptors(patch_feats: torch.Tensor) -> torch.Tensor:
    """(N, P, D) patch features -> (N, D) mean over patches, L2-normalised."""
    g = patch_feats.mean(1)
    return g / g.norm(dim=1, keepdim=True)


def retrieve(test_desc: torch.Tensor, train_desc: torch.Tensor, k: int) -> np.ndarray:
    """Indices (B, k) of the k most similar training views by cosine similarity; ties to the lower index."""
    sim = (test_desc @ train_desc.T).numpy()
    order = np.lexsort((np.broadcast_to(np.arange(sim.shape[1]), sim.shape), -sim), axis=1)
    return order[:, :k]


def score_matched(train_feats: torch.Tensor, test_feats: torch.Tensor, k: int) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """C3 scoring: each test image against the full patch features of its k retrieved training views."""
    idx = retrieve(descriptors(test_feats), descriptors(train_feats), k)
    patch = torch.empty(test_feats.shape[:2])
    for i in range(len(test_feats)):
        bank = train_feats[torch.from_numpy(idx[i])].reshape(-1, train_feats.shape[-1])
        patch[i] = P.nearest_distance(test_feats[i], bank)
    return patch.max(1).values.numpy(), patch, idx


# ---------- shared ----------

def score_with_bank(bank: torch.Tensor, test_feats: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    b, p, d = test_feats.shape
    patch = P.nearest_distance(test_feats.reshape(-1, d), bank).reshape(b, p)
    return patch.max(1).values.numpy(), patch
