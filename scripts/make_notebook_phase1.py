"""Build and execute notebooks/01_eda.ipynb from the Phase 1 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase1
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/01_eda.ipynb")

WHY = """## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Split MAD-Sim's test images first (30/20/50, seeded, committed) | Phase 1 had to look at test images and masks, but the calibration and test parts must stay unseen | The guard and read log make "we did not look" checkable: 8,636 reads, none outside train and selection | Phase 3 reuses this split instead of making one; later phases read through the same guard |
| Fix the measurements in `prereg/phase1_plan.json` | Definitions chosen after seeing data can be bent toward a story | Writing them first kept every number comparable and checkable | Phase 3 criteria follow the same pattern |
| Read camera poses from `transforms.json` | PatchCore fails on angles; we needed to know which angles training covers | One shared 210-camera grid with a 40° blind gap between azimuth 80° and 120° | Phase 3 checks whether PatchCore's false alarms cluster there; a candidate in Phase 4 can target it |
| Compare each test image with its most similar training image | To see how far test views are from anything seen in training | Test views are 1.42 times farther than training neighbours, and good and defective images are equally far | Baseline B0 will be weak; pose matching must look at parts, not whole images |
| Measure defect areas from masks | Tiny defects need different resolution than big ones | Median defect is 0.30% of the image (Stains 0.07%), 5 times smaller than MVTec AD; 4 masks are empty | Phase 2 records resolution; Phase 3 states how empty masks are treated and considers cropping to the object |
| Count images per toy, type and split | A guarantee at level alpha needs about 1/alpha defective calibration images | 988 defective calibration images overall, 39 or more per toy; Missing is half the test set | A pooled 1% guarantee is feasible; results reported per defect type |
| Look at the renders | To know what the model sees besides the toy | 800 x 800, pure white background, toy fills 18% | Cropping is cheap on renders; real photos (Phase 6) will differ |
| `verify_phase1.py` | An independent second route catches bugs in the first | (see its output below) | Phase 2's verifier follows the same pattern |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 1: explore the data\n\n"
        "**Concept: look before you model.** In predictive maintenance, EDA showed which sensors carried signal. "
        "Here it shows why a fixed-angle method struggles on MAD-Sim and which defects will be hardest to catch.\n\n"
        "This notebook reads only the saved Phase 1 results (`results/phase1/`), so it runs without the datasets. "
        "The measurements come from `python -m scripts.run_phase1`, which read MAD-Sim training images and the "
        "**selection** split only, through a guard that refuses calibration and test images "
        "(`prereg/split_madsim.json`)."))
    c.append(nbf.v4.new_code_cell(
        "import json, gzip\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
        "import os\nos.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "eda = json.loads(Path('results/phase1/eda.json').read_text())\n"
        "with gzip.open('results/phase1/access_log.csv.gz', 'rt') as f:\n"
        "    log = [line.strip().split(',', 1) for line in list(f)[1:]]\n"
        "print(f'{len(log):,} files read in Phase 1')\n"
        "print('split sizes:', eda['balance']['split_sizes'])"))
    c.append(nbf.v4.new_markdown_cell("## 1. Camera poses: how training covers the sphere"))
    c.append(nbf.v4.new_code_cell(
        "p = eda['poses']\n"
        "print('same grid for all toys:', p['same_grid_all_toys'])\n"
        "print('elevation rings:', p['elevation_rings_deg'])\n"
        "print('azimuth gaps (deg):', p['azimuth_gaps_deg'])\n"
        "print(f\"nearest camera from any direction: median {p['median_deg']:.1f}, 95% {p['p95_deg']:.1f}, max {p['max_deg']:.1f} deg\")\n"
        "display(Image('docs/figures/phase1/fig1_angle_grid.png'))\ndisplay(Image('docs/figures/phase1/fig2_pose_coverage.png'))"))
    c.append(nbf.v4.new_markdown_cell("## 2. How far test views are from training views"))
    c.append(nbf.v4.new_code_cell(
        "for k, v in eda['test_vs_train'].items():\n    print(f'{k:40s} {v}')\n"
        "display(Image('docs/figures/phase1/fig4_nearest_train.png'))"))
    c.append(nbf.v4.new_markdown_cell("## 3. Defect sizes"))
    c.append(nbf.v4.new_code_cell(
        "for d, s in eda['defect_area_madsim_selection'].items():\n"
        "    print(f\"{d:8s} n={s['n']:4d} empty={s['n_empty']} median={100*s['median']:.3f}% below 0.1%: {100*s['share_below_0p1pct']:.0f}%\")\n"
        "print(f\"MVTec AD median {100*eda['defect_area_mvtec_all']['median']:.2f}%\")\n"
        "display(Image('docs/figures/phase1/fig3_defect_area.png'))"))
    c.append(nbf.v4.new_markdown_cell("## 4. Balance across toys, defect types and splits"))
    c.append(nbf.v4.new_code_cell(
        "print(json.dumps(eda['balance'], indent=1))\ndisplay(Image('docs/figures/phase1/fig5_balance.png'))"))
    c.append(nbf.v4.new_markdown_cell("## 5. Findings (generated, every claim asserted)"))
    c.append(nbf.v4.new_code_cell(
        "doc = Path('docs/EDA_FINDINGS.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Findings')[1].split('## Defect area')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## 6. Independent check (no-data part; the full check needs the datasets)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase1', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(WHY))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    OUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
