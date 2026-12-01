"""Phase 2 timing pass. The first run's timings were inflated where the laptop entered standby, so time again
from the cached features (scores must come out identical, which also proves the run is repeatable).
Times are CPU seconds of this process (time.process_time): with one thread they equal wall time while the
laptop is awake, and standby does not count.

Per category: feature extraction on 16 training images, the full coreset selection, and scoring of all test images.
Run:  python -m scripts.retime_phase2   -> results/phase2/timing.json
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase2 import CATS, CACHE, listing
from vdi import features as Fe
from vdi import patchcore as P
from vdi.data import GuardedReader, load_split

OUT = Path("results/phase2/timing.json")
N_EXTRACT = 16


def main():
    torch.set_num_threads(1)
    reader = GuardedReader("phase2", set(), load_split())
    backbone = Fe.Backbone()
    out = {"machine": {"cpu": "Intel Core Ultra 5 322 (6 cores)", "threads": torch.get_num_threads(),
                       "python": platform.python_version(), "torch": torch.__version__},
           "categories": {}}
    for cat in CATS:
        train, _ = listing(cat)
        x = torch.stack([Fe.to_input(reader.image(p)) for p in train[:N_EXTRACT]])
        t0 = time.process_time()
        Fe.embed(backbone, x)
        t_feat = (time.process_time() - t0) / N_EXTRACT
        ftrain = torch.from_numpy(np.load(CACHE / cat / "train.npy"))
        ftest = torch.from_numpy(np.load(CACHE / cat / "test.npy"))
        t0 = time.process_time()
        model = P.PatchCore().fit(ftrain)
        t_core = time.process_time() - t0
        t0 = time.process_time()
        _, patch = model.score(ftest)
        t_score = (time.process_time() - t0) / len(ftest)
        same = bool(np.array_equal(model.coreset_index, np.load(CACHE / cat / "coreset_index.npy"))
                    and np.array_equal(patch.numpy(), np.load(CACHE / cat / "patch_scores.npy")))
        out["categories"][cat] = {"seconds_per_image_features": t_feat, "seconds_coreset": t_core,
                                  "seconds_per_image_scoring": t_score, "identical_to_first_run": same}
        print(f"{cat:11s} features {t_feat:.3f}s/img  coreset {t_core:.0f}s  scoring {t_score:.3f}s/img  identical {same}",
              flush=True)
        OUT.write_text(json.dumps(out, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
