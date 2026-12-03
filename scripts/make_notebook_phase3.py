"""Build and execute notebooks/03_baselines.ipynb from the Phase 3 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase3
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/03_baselines.ipynb")


def why_table() -> str:
    b = json.loads(Path("results/phase3/baselines.json").read_text())
    s, boot, san, fa = b["summary"], b["primary_bootstrap_B0_vs_B1"], b["sanity_vs_authors"], b["false_alarms"]
    types = {d: s["B1"][f"image_auroc_{d}"] for d in ("Burrs", "Missing", "Stains")}
    hardest = min(types, key=types.get)
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Commit every rule for Phases 3-7 first (`prereg/phase3_criteria.json`) | Choosing the metric, comparison or pass mark after seeing scores lets you talk yourself into any result | Writing the rules forced concrete choices: 1% miss rate, 10% review capacity, a 5% defect mix (an assumption), a 2-second limit | Phase 4 can only tune inside its declared grids; Phase 6 is fixed now |
| Reuse the Phase 1 split | One split, made before any test image was read, keeps the test half untouched | Selection has {b['n_selection_images']:,} images; calibration and test stay closed | Phase 5 opens calibration, then test once |
| B0, the naive baseline | A floor: is a smart method needed at all? | {100 * boot['a']:.1f}% image AUROC, no better than guessing | Whole-image pixel comparison is out; patch-level methods only |
| B1, PatchCore as reproduced | The method to beat, already proven on MVTec | {100 * boot['b']:.1f}% (interval {100 * boot['b_ci95'][0]:.1f} to {100 * boot['b_ci95'][1]:.1f}), {100 * boot['diff']:+.1f} points over B0 | B1 is the reference for every Phase 4 candidate |
| Sanity check against the MAD authors | A large gap would mean a bug | Gap {san['gap']:+.1f} points (limit 10); toy ranking agrees (Spearman {san['spearman_per_toy']:.2f}) | No pipeline bug; proceed to Phase 4 |
| Results per defect type | A mean can hide the hard cases | Hardest for B1: {hardest} ({types[hardest]:.1f}); Missing {types['Missing']:.1f} | Phase 4 reports every candidate per defect type |
| False alarms vs angle coverage | Test the Phase 1 idea that the 40° camera gap causes false alarms | Spearman {fa['spearman_rank_vs_distance']:.2f}: no link at low resolution; heatmaps glow along the whole outline instead | Angle robustness must act on patches (C1-C3), not on a coverage gap |
| `verify_phase3.py` | A second route catches bugs | See the output above | Phase 4's verifier re-ranks candidates the same way |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 3: baselines on MAD-Sim and pre-registration\n\n"
        "**Concept: fix the rules before you see results.** If you choose the metric, the split or the pass mark after "
        "seeing scores, you can talk yourself into any result. So every rule for Phases 3-7 was committed in "
        "`prereg/phase3_criteria.json` before the first toy was scored.\n\n"
        "Then two baselines on the selection split: **B0**, a naive one (compare with the most similar training view, "
        "pixel by pixel), and **B1**, PatchCore exactly as reproduced on MVTec AD in Phase 2. This notebook reads saved "
        "results only."))
    c.append(nbf.v4.new_code_cell(
        "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "crit = json.loads(Path('prereg/phase3_criteria.json').read_text())\n"
        "print('primary metric:', crit['evaluation']['primary_metric'])\n"
        "print('Phase 4 candidates:', list(crit['phase4']['candidates']))\n"
        "print('Phase 5 alpha:', crit['phase5']['miss_rate_target_alpha'], ' review capacity:', crit['phase5']['reviewer_capacity'])"))
    c.append(nbf.v4.new_markdown_cell("## Results"))
    c.append(nbf.v4.new_code_cell(
        "doc = Path('docs/BASELINES.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Headline')[1].split('## Do PatchCore')[0]))\n"
        "display(Image('docs/figures/phase3/per_toy.png'))\ndisplay(Image('docs/figures/phase3/heatmaps.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Do false alarms come from poorly covered angles?"))
    c.append(nbf.v4.new_code_cell(
        "display(Markdown(doc.split('## Do PatchCore')[1].split('## Per toy')[0]))\n"
        "display(Image('docs/figures/phase3/false_alarms.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase3', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
