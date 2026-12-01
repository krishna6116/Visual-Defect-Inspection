"""PatchCore patch features (Roth et al., CVPR 2022), following the authors' released code.

Steps for one image (224 x 224 after resize 256 + centre crop):
1. WideResNet-50 (ImageNet weights) -> layer2 (512 x 28 x 28) and layer3 (1024 x 14 x 14) feature maps.
2. Local neighbourhood: every position is unfolded with its 3 x 3 neighbours (zero padding 1).
3. Layer3 patches are bilinearly upsampled to the 28 x 28 layer2 grid.
4. Each layer's (channels x 3 x 3) vector is average-pooled to 1024 numbers (adaptive_avg_pool1d),
   the two layers are stacked and pooled again to 1024.
Result: 784 patch vectors of 1024 numbers per image.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

RESIZE, CROP = 256, 224
PATCHSIZE = 3
EMBED_DIM = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

image_transform = transforms.Compose([
    transforms.Resize(RESIZE), transforms.CenterCrop(CROP), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
mask_transform = transforms.Compose([
    transforms.Resize(RESIZE, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(CROP), transforms.PILToTensor()])


def to_input(im: Image.Image) -> torch.Tensor:
    return image_transform(im.convert("RGB"))


def to_mask(im: Image.Image) -> torch.Tensor:
    """Binary 224 x 224 mask in the same frame as the cropped image (defect = value > 0)."""
    return (mask_transform(im.convert("L"))[0] > 0)


class Backbone(torch.nn.Module):
    """WideResNet-50 truncated after layer3 (layer4 and the classifier are never computed)."""

    def __init__(self):
        super().__init__()
        net = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        return f2, self.layer3(f2)


def patchify(f: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """(B, C, H, W) -> (B, H*W, C, 3, 3): each position with its 3 x 3 neighbourhood."""
    pad = (PATCHSIZE - 1) // 2
    u = F.unfold(f, kernel_size=PATCHSIZE, stride=1, padding=pad)  # (B, C*9, H*W)
    b, c = f.shape[:2]
    h, w = f.shape[2:]
    u = u.reshape(b, c, PATCHSIZE, PATCHSIZE, h * w).permute(0, 4, 1, 2, 3)
    return u, (h, w)


def mean_map(x: torch.Tensor, dim: int) -> torch.Tensor:
    """(N, ...) -> (N, dim) by adaptive average pooling over the flattened vector."""
    return F.adaptive_avg_pool1d(x.reshape(len(x), 1, -1), dim).squeeze(1)


@torch.no_grad()
def embed(backbone: Backbone, x: torch.Tensor) -> torch.Tensor:
    """Images (B, 3, 224, 224) -> patch features (B, 784, 1024), float32."""
    f2, f3 = backbone(x)
    p2, (h, w) = patchify(f2)
    p3, (h3, w3) = patchify(f3)
    b = x.shape[0]
    # upsample layer3 patches to the layer2 grid, as in the authors' code
    p3 = p3.reshape(b, h3, w3, *p3.shape[2:]).permute(0, 3, 4, 5, 1, 2)  # (B, C, 3, 3, h3, w3)
    base = p3.shape
    p3 = F.interpolate(p3.reshape(-1, 1, h3, w3), size=(h, w), mode="bilinear", align_corners=False)
    p3 = p3.reshape(*base[:-2], h, w).permute(0, 4, 5, 1, 2, 3).reshape(b, h * w, *base[1:4])
    l2 = mean_map(p2.reshape(-1, *p2.shape[2:]), EMBED_DIM)
    l3 = mean_map(p3.reshape(-1, *p3.shape[2:]), EMBED_DIM)
    feats = mean_map(torch.stack([l2, l3], dim=1), EMBED_DIM)
    return feats.reshape(b, h * w, EMBED_DIM)
