"""Phase 1 measurements (definitions in prereg/phase1_plan.json).

All image reads go through vdi.data.GuardedReader. Masks are decoded with torchvision's PNG decoder;
the verifier decodes them again with Pillow.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.io import decode_png

from vdi.data import MAD_SIM, MVTEC, GuardedReader

LOWRES = 64
BG_TOL = 10
N_SPHERE = 20_000
DEFECTS = ("Burrs", "Missing", "Stains")


def natural(names):
    return sorted(names, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])


def toys() -> list[str]:
    return natural(p.name for p in MAD_SIM.iterdir() if p.is_dir())


# ---------- Q1 poses ----------

def poses(reader: GuardedReader, toy: str) -> list[dict]:
    t = reader.json(MAD_SIM / toy / "transforms.json")
    rows = []
    for fr in t["frames"]:
        m = np.asarray(fr["transform_matrix"], dtype=np.float64)
        x, y, z = m[:3, 3]
        r = float(np.linalg.norm([x, y, z]))
        rows.append({"toy": toy, "file": Path(fr["file_path"]).name, "x": x, "y": y, "z": z, "radius": r,
                     "elevation_deg": math.degrees(math.asin(z / r)), "azimuth_deg": math.degrees(math.atan2(y, x))})
    return rows


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def coverage(cams: np.ndarray, n: int = N_SPHERE) -> dict:
    """Angle (degrees) from each sphere direction to the nearest camera direction."""
    u = cams / np.linalg.norm(cams, axis=1, keepdims=True)
    d = fibonacci_sphere(n)
    ang = np.degrees(np.arccos(np.clip((d @ u.T).max(axis=1), -1, 1)))
    cam_nn = np.degrees(np.arccos(np.clip(np.sort(u @ u.T, axis=1)[:, -2], -1, 1)))
    w = d[int(ang.argmax())]
    return {"worst_elevation_deg": math.degrees(math.asin(w[2])), "worst_azimuth_deg": math.degrees(math.atan2(w[1], w[0])),
            "median_deg": float(np.median(ang)), "p95_deg": float(np.percentile(ang, 95)),
            "max_deg": float(ang.max()), "camera_spacing_median_deg": float(np.median(cam_nn)),
            "angles": ang}


# ---------- Q5 training renders ----------

def render_stats(a: np.ndarray) -> dict:
    h, w = a.shape[:2]
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).reshape(-1, a.shape[2] if a.ndim == 3 else 1)
    bg = Counter(map(tuple, border.tolist())).most_common(1)[0][0]
    diff = np.abs(a.reshape(h * w, -1).astype(np.int16) - np.asarray(bg, dtype=np.int16)).max(axis=1)
    return {"width": w, "height": h, "channels": 1 if a.ndim == 2 else a.shape[2],
            "background": "#" + "".join(f"{v:02x}" for v in bg[:3]),
            "object_share": float((diff > BG_TOL).mean())}


# ---------- Q3 mask areas ----------

def mask_area(reader: GuardedReader, path: Path) -> tuple[float, int, int]:
    t = decode_png(torch.frombuffer(bytearray(reader.raw_bytes(path)), dtype=torch.uint8))
    m = t[0] if t.shape[0] in (1, 2) else t[:3].max(dim=0).values
    return float((m > 127).sum().item() / m.numel()), int(m.shape[1]), int(m.shape[0])


def summarize_areas(areas) -> dict:
    a = np.asarray(areas, dtype=np.float64)
    return {"n": int(a.size), "n_empty": int((a == 0).sum()), "median": float(np.median(a)), "q1": float(np.percentile(a, 25)),
            "q3": float(np.percentile(a, 75)), "share_below_0p1pct": float((a < 0.001).mean()),
            "share_below_1pct": float((a < 0.01).mean()), "max": float(a.max()), "min": float(a.min())}


# ---------- Q2 nearest training view ----------

def lowres(im: Image.Image) -> np.ndarray:
    small = im.convert("L").resize((LOWRES, LOWRES), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32).reshape(-1) / 255.0


def nearest(train: np.ndarray, query: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    d = torch.cdist(torch.from_numpy(query).double(), torch.from_numpy(train).double())
    if exclude_self:
        d.fill_diagonal_(float("inf"))
    dist, idx = d.min(dim=1)
    return dist.numpy(), idx.numpy()


def mvtec_classes() -> list[str]:
    return sorted(p.name for p in MVTEC.iterdir() if p.is_dir())
