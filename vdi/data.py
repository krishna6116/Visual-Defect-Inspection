"""Read dataset images only through a guard that enforces the split and logs every read.

MAD-Sim test images and masks are split into selection / calibration / test (prereg/split_madsim.json).
A GuardedReader is created for one phase with the splits that phase may read; reading anything else
raises PermissionError. Every read is logged, and the log is saved so the verifier can prove
which images a phase saw. MAD-Real cannot be read at all before Phase 6.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

MAD_SIM = Path("data/raw/mad_sim/MAD-Sim")
MAD_REAL = Path("data/raw/mad_real/MAD-Real")  # unpacked once, in Phase 6
MVTEC = Path("data/raw/mvtec_ad")
SPLIT_FILE = Path("prereg/split_madsim.json")

_MASK = re.compile(r"^(\d+)_mask$")


def load_split() -> dict:
    return json.loads(SPLIT_FILE.read_text())["split"]


def mad_sim_role(rel: str, split: dict) -> str:
    """Role of a path relative to MAD-Sim/: 'train', 'meta', or the split name of a test image / mask."""
    parts = PurePosixPath(rel).parts
    toy, area = parts[0], parts[1] if len(parts) > 1 else ""
    if area == "train":
        return "train"
    if area in ("test", "ground_truth") and len(parts) == 4:
        folder, stem = parts[2], PurePosixPath(parts[3]).stem
        m = _MASK.match(stem)
        number = int(m.group(1) if m else stem)
        for name, members in split[toy][folder].items():
            if number in members:
                return name
        raise KeyError(rel)
    return "meta"


class GuardedReader:
    def __init__(self, phase: str, allowed: set[str], split: dict | None = None):
        self.phase, self.allowed = phase, set(allowed) | {"train", "meta"}
        self.split = split if split is not None else load_split()
        self.log: list[tuple[str, str]] = []

    def _check(self, path: Path) -> None:
        p = Path(path).resolve()
        if "mad_real" in p.as_posix().lower() or "mad-real" in p.as_posix().lower():
            if "mad_real" not in self.allowed:  # only Phase 6 passes 'mad_real' explicitly
                raise PermissionError("MAD-Real is closed until Phase 6")
            self.log.append(("mad_real", p.relative_to(MAD_REAL.resolve()).as_posix()))
            return
        root = MAD_SIM.resolve()
        if p.is_relative_to(root):
            rel = p.relative_to(root).as_posix()
            role = mad_sim_role(rel, self.split)
            if role not in self.allowed:
                raise PermissionError(f"{self.phase} may not read {rel} ({role} split)")
            self.log.append(("mad_sim", rel))
        else:
            self.log.append(("other", p.relative_to(Path.cwd().resolve()).as_posix()))

    def image(self, path: Path, mode: str | None = None) -> Image.Image:
        self._check(path)
        im = Image.open(path)
        im.load()
        return im.convert(mode) if mode else im

    def array(self, path: Path, mode: str | None = None) -> np.ndarray:
        return np.asarray(self.image(path, mode))

    def raw_bytes(self, path: Path) -> bytes:
        self._check(path)
        return Path(path).read_bytes()

    def json(self, path: Path):
        self._check(path)
        return json.loads(Path(path).read_text())

    def save_log(self, out: Path, merge: bool = False) -> None:
        """Write the sorted, de-duplicated read log; merge=True keeps reads already in the file."""
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = set(self.log)
        if merge and out.exists():
            with gzip.open(out, "rt", encoding="utf-8") as f:
                rows |= {tuple(line.rstrip("\n").split(",", 1)) for line in list(f)[1:]}
        rows = sorted(rows)
        text = "dataset,path\n" + "".join(f"{d},{p}\n" for d, p in rows)
        with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
            f.write(text.encode("utf-8"))  # mtime=0: the same reads give byte-identical files
