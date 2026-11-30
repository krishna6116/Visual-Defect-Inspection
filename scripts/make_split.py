"""Write prereg/split_madsim.json from results/phase0/counts.json (file names only; no image is read).

Run:  python -m scripts.make_split
"""
import json
from pathlib import Path

from vdi import splits as S

OUT = Path("prereg/split_madsim.json")


def main() -> None:
    counts = json.loads(Path("results/phase0/counts.json").read_text())
    split = S.build_split(S.test_counts_from_phase0(counts))
    sizes = {name: sum(len(f[name]) for toy in split.values() for f in toy.values()) for name in S.SPLITS}
    doc = {
        "purpose": "MAD-Sim test images split into selection / calibration / test. Committed before any MAD-Sim "
                   "test image or mask was read (moved here from Phase 3 so that Phase 1 EDA can look at "
                   "selection images only).",
        "rule": S.__doc__.strip().split("\n\n")[1],
        "seed": S.SEED,
        "fractions": S.FRACTIONS,
        "access": {
            "phase1": ["train", "selection"],
            "phase3_phase4": ["train", "selection"],
            "phase5": ["train", "selection", "calibration", "test (once, at the end)"],
        },
        "sizes": sizes,
        "split": split,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n", newline="\n")
    print(f"Wrote {OUT}: {sizes}")


if __name__ == "__main__":
    main()
