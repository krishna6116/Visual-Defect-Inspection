"""Build and execute notebooks/02_reproduce.ipynb from the Phase 2 results (no raw data or features needed).

Run:  python -m scripts.make_notebook_phase2
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/02_reproduce.ipynb")


def why_table() -> str:
    m = json.loads(Path("results/phase2/metrics.json").read_text())
    pre = json.loads(Path("prereg/phase2_reproduction.json").read_text())
    cats = pre["targets_percent"]["categories"]
    mean = lambda k: sum(m[c][k] for c in cats) / len(cats)  # noqa: E731
    img, pix, pro = mean("image_auroc"), mean("pixel_auroc"), mean("pro")
    minutes = sum(m[c]["seconds_total"] for c in cats) / 60
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Copy the paper's targets and settings into `prereg/phase2_reproduction.json` first | A tolerance chosen after seeing the score proves nothing | The paper leaves some values open; the authors' released command fills them | Phase 3 criteria are written the same way, before any MAD-Sim score |
| Write features, coreset and scoring ourselves (`vdi/`) | Writing PatchCore teaches it; matching the paper proves it right | Image AUROC {img:.2f} vs 99.0, pixel AUROC {pix:.2f} vs 98.1, PRO {pro:.2f} vs 93.5 | PatchCore is now the trusted baseline B1 for MAD-Sim |
| Unit tests on hand-worked metric cases and a planted defect | A metric bug would silently shift every later number | One of my own hand calculations was wrong (PRO interpolation); the code was right | Each new metric gets a hand-worked test first |
| Two categories first, heatmaps by eye | Catch a broken pipeline cheaply before a long run | Heatmaps sat on the defects; one false alarm was a dust speck | No settings were changed after seeing scores |
| Time every step on this laptop | The browser demo and Phase 4 candidates must fit a CPU budget | {minutes:.0f} minutes for all 15 categories on 1 thread; coreset time grows with the square of the training set | MAD-Sim (210 training views per toy) costs about as much per toy as an MVTec category; cache features |
| `verify_phase2.py` | A second route catches bugs in the first | Rank-formula AUROC, NumPy distances and a threshold-grid PRO agree with the main code | Phase 3 reuses this independent AUROC for the baselines |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 2: reproduce PatchCore on MVTec AD\n\n"
        "**Concept: how PatchCore works.** A network pretrained on ImageNet turns every small patch of a good image "
        "into 1,024 numbers. All those vectors go into a memory bank; a greedy coreset keeps a well-spread 10%. For a "
        "new image, each patch's score is its distance to the nearest stored vector: far means \"never seen anything "
        "like this\". The heatmap is the patch scores; the image score is the highest one.\n\n"
        "**Why reproduce first.** If our PatchCore matches the paper on MVTec AD, every later MAD-Sim number rests on "
        "a pipeline known to be right. Targets, settings and the 1-point tolerance were committed before any score "
        "(`prereg/phase2_reproduction.json`). This notebook reads saved results only."))
    c.append(nbf.v4.new_code_cell(
        "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "m = json.loads(Path('results/phase2/metrics.json').read_text())\n"
        "pre = json.loads(Path('prereg/phase2_reproduction.json').read_text())\n"
        "t = pre['targets_percent']\n"
        "print(f\"{'category':11s} {'image':>7s} {'paper':>6s} {'pixel':>7s} {'paper':>6s} {'PRO':>7s} {'paper':>6s}\")\n"
        "for cat in t['categories']:\n"
        "    r = m[cat]\n"
        "    print(f\"{cat:11s} {r['image_auroc']:7.2f} {t['image_auroc'][cat]:6} {r['pixel_auroc']:7.2f} {t['pixel_auroc'][cat]:6} {r['pro']:7.2f} {t['pro'][cat]:6}\")"))
    c.append(nbf.v4.new_markdown_cell("## Result against the pre-registered rule"))
    c.append(nbf.v4.new_code_cell(
        "doc = Path('docs/REPRODUCTION.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Result')[1].split('## Per category')[0]))\n"
        "display(Image('docs/figures/phase2/ours_vs_paper.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Heatmaps\n\nFirst look (bottle and screw, checked by eye before the full run), then one row per category."))
    c.append(nbf.v4.new_code_cell(
        "display(Image('docs/figures/phase2/heatmaps_bottle_screw.png'))\ndisplay(Image('docs/figures/phase2/heatmaps_all.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Cost on this laptop"))
    c.append(nbf.v4.new_code_cell("display(Markdown(doc.split('## Cost on this laptop')[1].split('## Settings')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase2', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
