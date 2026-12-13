"""Phase 7: the frozen PatchCore inspector as one ONNX graph (prereg/phase7_addendum.json).

Graph inputs:  image (1, 3, 224, 224) RGB in [0, 1] after Resize(256) + CenterCrop(224); bank (M, 1024).
Graph outputs: patch_scores (784,) and image_score (scalar).

The PatchCore embedding is written in an export-friendly form that is mathematically identical to vdi/features.py:
* adaptive pooling of a layer2 patch (512 channels x 3 x 3 = 4,608 numbers) to 1,024 uses windows of 4.5, so the
  windows are 5 long and overlap by one; averaging them in pairs (the final 2,048 -> 1,024 pooling) gives
  (sum of channel j's 3 x 3 neighbourhood + its centre) / 10 = 0.9 * avgpool3x3 + 0.1 * centre;
* a layer3 patch (1,024 x 9) pools to 1,024 with windows of exactly 9 = each channel's own 3 x 3 average; the final
  pooling averages channels in pairs. Resizing and averaging are both linear, so their order does not matter.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from vdi import features as Fe

EXPORT = Path("data/export")
OPSET = 17
unit_transform = transforms.Compose([transforms.Resize(Fe.RESIZE), transforms.CenterCrop(Fe.CROP), transforms.ToTensor()])


def to_unit(im: Image.Image) -> torch.Tensor:
    """(3, 224, 224) RGB in [0, 1]: the graph's input (normalisation happens inside the graph)."""
    return unit_transform(im.convert("RGB"))


class Inspector(torch.nn.Module):
    def __init__(self, backbone: Fe.Backbone, bank_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.stem, self.layer2, self.layer3 = backbone.stem, backbone.layer2, backbone.layer3
        self.register_buffer("mean", torch.tensor(Fe.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(Fe.IMAGENET_STD).view(1, 3, 1, 1))
        self.bank_dtype = bank_dtype
        self.eval()

    def features(self, image: torch.Tensor) -> torch.Tensor:
        """(1, 3, 224, 224) in [0, 1] -> (784, 1024)."""
        x = (image - self.mean) / self.std
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        l2 = 0.9 * F.avg_pool2d(f2, 3, 1, 1, count_include_pad=True) + 0.1 * f2
        a3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1, count_include_pad=True), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        l3 = a3.reshape(1, 512, 2, f2.shape[-2], f2.shape[-1]).mean(2)
        return torch.cat([l2, l3], 1).flatten(2)[0].T

    def forward(self, image: torch.Tensor, bank: torch.Tensor):
        q = self.features(image)
        b = bank.float() if self.bank_dtype != torch.float32 else bank
        d2 = (q * q).sum(1, keepdim=True) + (b * b).sum(1)[None, :] - 2 * q @ b.T
        patch = d2.min(1).values.clamp(min=0).sqrt()
        return patch, patch.max()


@torch.no_grad()
def export(backbone: Fe.Backbone, path: Path, bank_dtype=torch.float32) -> Path:
    model = Inspector(backbone, bank_dtype)
    x = torch.rand(1, 3, Fe.CROP, Fe.CROP)
    bank = torch.rand(16, Fe.EMBED_DIM).to(bank_dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (x, bank), str(path), input_names=["image", "bank"], output_names=["patch_scores", "image_score"],
                      dynamic_axes={"bank": {0: "M"}}, opset_version=OPSET, dynamo=False, do_constant_folding=True)
    return path


class CalibrationImages:
    """onnxruntime CalibrationDataReader over good training images (a one-row bank: only Conv nodes are quantised)."""

    def __init__(self, images: list[torch.Tensor], bank_dtype=np.float16):
        self.items = iter([{"image": x[None].numpy(), "bank": np.zeros((1, Fe.EMBED_DIM), dtype=bank_dtype)} for x in images])

    def get_next(self):
        return next(self.items, None)


def quantize(src: Path, dst: Path, images: list[torch.Tensor], bank_dtype=np.float16) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(str(pre), str(dst), CalibrationImages(images, bank_dtype), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv"], per_channel=True, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax)
    pre.unlink()
    return dst


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run(sess: ort.InferenceSession, image: torch.Tensor, bank: np.ndarray) -> tuple[np.ndarray, float]:
    patch, score = sess.run(None, {"image": image[None].numpy(), "bank": bank})
    return patch, float(score)


def save_bank(bank: np.ndarray, path: Path) -> Path:
    """Raw little-endian float16 rows (M x 1024), readable from JavaScript as a Uint16Array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bank.astype("<f2").tofile(path)
    return path


def load_bank(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f2").reshape(-1, Fe.EMBED_DIM)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
