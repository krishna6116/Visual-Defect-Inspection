"""Build and execute notebooks/04_pose.ipynb from the Phase 4 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase4
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/04_pose.ipynb")


def why_table() -> str:
    s = json.loads(Path("results/phase4/selection.json").read_text())
    a, b1, ch = s["all_settings"], s["b1"], s["chosen_settings"]
    winner = s["winner"]
    verdict = "PatchCore is kept" if winner == "B1" else f"{winner} ({s['winner_setting']}) wins"
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Implementation details and timing rule in an addendum, before any score | The criteria fixed the ideas; the details still had room to bend | Writing them first left nothing to adjust after seeing results | Phase 5 gets its own addendum before the calibration split opens |
| C1, DINOv2 features at 224 and 448 px | Features that change less with viewpoint might cut false alarms | 448 px: Burrs {a['c1_448']['image_auroc_Burrs']:.1f} vs {b1['image_auroc_Burrs']:.1f}, but weaker on Stains; 224 px is too coarse | Resolution matters as much as the backbone for tiny defects |
| C2, rotated and mirrored training views | Parts turned in the image plane | {a['c2_rot4']['image_auroc']:.1f} / {a['c2_rot8']['image_auroc']:.1f} vs {b1['image_auroc']:.1f}: renders are upright, rotations add poses that never occur | Augment only with variation the camera can produce |
| C3, compare with the most similar views only | Missing parts look normal when every angle is in the bank | Missing {a[ch['C3']]['image_auroc_Missing']:.1f} vs {b1['image_auroc_Missing']:.1f}; overall {a[ch['C3']]['image_auroc']:.1f} | Pose-aware matching is the idea that targets the right failure |
| C4, combine C1 with the better of C2 and C3 | Do the gains add up? | {a['c4']['image_auroc']:.1f} | — |
| Paired bootstrap + Holm, 2-second limit | Four comparisons on the same images: control false wins; keep it deployable | {verdict} | Phase 5 calibrates the frozen model with checksums; any test-split look at a rejected candidate would be post hoc |
| Breakdown by angle coverage (descriptive, added after the decision) | Does an idea help where training views are far away? | False alarms: DINOv2 better on far views (+7) but worse on near ones; C3 the reverse | Gains in one angle range cancel losses in another; a hint for future work, not a result |
| Timing pass and freeze with checksums | A model that cannot run on a CPU or cannot be pinned down is not deployable | See the timing table | Phases 5-7 must match the frozen checksums |
| Memory-bound runs, pauses and resumes | C2 scans a 1.3-million-row table 16,464 times | Runs paused and resumed three times; recomputed toys matched exactly | Plan long runs on mains power with free memory |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 4: make it robust to angles\n\n"
        "**Concept: why angles break PatchCore.** The memory bank mixes patches from every viewing angle. A good patch "
        "seen from a new angle can be far from everything stored (a false alarm), and a missing part can still look normal "
        "patch by patch, because some other angle had a similar patch (a miss).\n\n"
        "Four ideas, fixed in Phase 3 with small tuning grids, were each compared with PatchCore on the selection split: "
        "C1 DINOv2 features, C2 rotation augmentation, C3 angle-matched memory, C4 a combination. This notebook reads saved "
        "results only."))
    c.append(nbf.v4.new_code_cell(
        "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "doc = Path('docs/MODEL_SELECTION.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Decision')[1].split('## Every grid setting')[0]))"))
    c.append(nbf.v4.new_code_cell(
        "display(Image('docs/figures/phase4/candidates.png'))\ndisplay(Image('docs/figures/phase4/by_type.png'))\n"
        "display(Image('docs/figures/phase4/per_toy.png'))\ndisplay(Image('docs/figures/phase4/angle_coverage.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Every setting tried, and what each idea did"))
    c.append(nbf.v4.new_code_cell("display(Markdown(doc.split('## Every grid setting')[1].split('## Figures')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## Frozen model"))
    c.append(nbf.v4.new_code_cell(
        "f = json.loads(Path('models/frozen_phase4.json').read_text())\n"
        "print({k: f[k] for k in ('winner', 'setting', 'backbone', 'code_commit', 'seed')})"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase4', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
