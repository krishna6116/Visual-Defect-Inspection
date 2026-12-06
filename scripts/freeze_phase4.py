"""Freeze the Phase 4 choice (prereg/phase3_criteria.json, phase4 'freeze') before Phase 5 opens the calibration split.

Writes models/frozen_phase4.json: the winner (or B1), its settings and seed, the code commit, and the SHA-256 of every
file its memory banks are built from, per toy. No weights or features are committed; the checksums let Phases 5-7
prove they use exactly these banks.

Run:  python -m scripts.freeze_phase4
"""
import hashlib
import json
import subprocess
from pathlib import Path

CACHE = Path("data/features/madsim")
OUT = Path("models/frozen_phase4.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bank_files(setting: str, cfg: dict) -> list[str]:
    if setting == "B1":
        return ["train.npy", "b1_coreset_index.npy"]
    if setting.startswith("c1"):
        return [f"{setting}_train.npy", f"coreset_{setting}.npy"]
    if setting.startswith("c2"):
        return [f"bank_{setting}.npy", f"coreset_{setting}.npy"]
    if setting.startswith("c3"):
        return ["train.npy"]
    if cfg["partner"] == "C3":
        return [f"c1_{cfg['c1_size']}_train.npy"]
    return [f"c1_{cfg['c1_size']}_train.npy", "coreset_c4.npy"]


def main():
    sel = json.loads(Path("results/phase4/selection.json").read_text())
    cfg = json.loads(Path("results/phase4/c4_config.json").read_text())
    setting = sel["winner_setting"]
    toys = sorted(p.name for p in CACHE.iterdir() if p.is_dir())
    files = {t: {f: sha256(CACHE / t / f) for f in bank_files(setting, cfg)} for t in toys}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"frozen": "2026-12 (Phase 4, before Phase 5 opens the calibration split)",
           "winner": sel["winner"], "setting": setting, "c4_config": cfg if setting == "c4" else None,
           "rule": sel["rule"], "selection_split_primary": sel["summary"].get(sel["winner"], sel["b1"])["image_auroc"],
           "code_commit": commit, "seed": 0, "threads": 1,
           "backbone": "WideResNet-50 (torchvision IMAGENET1K_V1)" if setting in ("B1",) or setting.startswith(("c2", "c3"))
           else "DINOv2 ViT-S/14 (timm vit_small_patch14_dinov2.lvd142m)",
           "bank_file_sha256": files}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(f"Frozen {sel['winner']} ({setting}); {sum(len(v) for v in files.values())} files hashed -> {OUT}")


if __name__ == "__main__":
    main()
