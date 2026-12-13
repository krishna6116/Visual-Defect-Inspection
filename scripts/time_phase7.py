"""Phase 7 separate timing script (used by verify_phase7): re-times the exported graphs on its own loop.

Run:  python -m scripts.time_phase7   (prints JSON; needs data/ and data/export/)
Same protocol as the addendum (one fixed image, 5 warm-up + 100 timed runs, one thread), written independently of
scripts/run_phase7.timings(): its own image loading (Pillow + numpy) and its own timing loop.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

EXPORT = Path("data/export")


def unit_image(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.Resampling.BILINEAR)
    left, top = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
    a = np.asarray(im.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None].copy()


def main() -> int:
    speed = json.loads(Path("results/phase7_speed.json").read_text())
    toy, folder, n = speed["timing"]["image"].split("/")
    x = unit_image(Path("data/raw/mad_sim/MAD-Sim") / toy / "test" / folder / f"{n}.png")
    b16 = np.fromfile(EXPORT / f"bank_{toy}.f16", dtype="<f2").reshape(-1, 1024)
    b32 = np.fromfile(EXPORT / f"bank_{toy}.f32", dtype="<f4").reshape(-1, 1024)
    banks = {"float": b32, "int8_bank32": b32, "deployed": b16}
    files = {"float": "inspector_fp32.onnx", "int8_bank32": "inspector_int8_bank32.onnx", "deployed": "inspector_int8.onnx"}
    out = {}
    for v, f in files.items():
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
        sess = ort.InferenceSession(str(EXPORT / f), so, providers=["CPUExecutionProvider"])
        feed = {"image": x, "bank": banks[v]}
        for _ in range(5):
            sess.run(None, feed)
        wall = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess.run(None, feed)
            wall.append(time.perf_counter() - t0)
        out[v] = {"median_ms": 1000 * statistics.median(wall)}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
