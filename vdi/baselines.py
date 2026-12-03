"""B0, the naive baseline (prereg/phase3_criteria.json): compare a test image with its most similar training view.

Both images in the 224 x 224 frame (resize 256, centre crop 224), grayscale in [0, 1]. The most similar view is the
nearest by Euclidean distance after shrinking both to 64 x 64. Anomaly map = absolute grayscale difference,
Gaussian smoothing sigma 4. Image score = the largest value of the map.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torchvision import transforms

FRAME = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
SMALL = 64
SIGMA = 4


def gray224(im: Image.Image) -> np.ndarray:
    return np.asarray(FRAME(im.convert("L")), dtype=np.float32) / 255.0


def small(g: np.ndarray) -> np.ndarray:
    im = Image.fromarray((g * 255).round().astype(np.uint8)).resize((SMALL, SMALL), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32).reshape(-1) / 255.0


class NaiveDiff:
    def fit(self, train_gray: np.ndarray) -> "NaiveDiff":
        self.train = train_gray.astype(np.float32)                       # (N, 224, 224)
        self.train_small = np.stack([small(g) for g in self.train])     # (N, 4096)
        return self

    def score(self, test_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.stack([small(g) for g in test_gray])
        d = torch.cdist(torch.from_numpy(q).double(), torch.from_numpy(self.train_small).double())
        nn = d.argmin(1).numpy()
        maps = np.stack([ndimage.gaussian_filter(np.abs(t - self.train[j]), sigma=SIGMA)
                         for t, j in zip(test_gray, nn)]).astype(np.float32)
        return maps.reshape(len(maps), -1).max(1), maps, nn
