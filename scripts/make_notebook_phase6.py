"""Build and execute notebooks/06_sim_to_real.ipynb from the Phase 6 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase6
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/06_sim_to_real.ipynb")


def why_table() -> str:
    r = json.loads(Path("results/phase6_madreal.json").read_text())
    p, ref, sim, ks = r["primary"], r["reference"], r["madsim_same_toys"], r["drift_ks"]
    mr = p["miss_rate"]
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum and unpack script committed before unpacking | The final test only counts if nothing could be tuned on it | git log proves rules, frozen model and thresholds came first | Every later claim about real photos rests on this order |
| Unpack MAD-Real once, log it | One look at the final test, on the record | {r['n_good']} good and {r['n_defective']} defective test photos, counts match Phase 0 | MAD-Real is now spent as a test set |
| Primary run: frozen render model, Phase 5 thresholds | Measures what survives the move to a real camera | Pooled AUROC {100 * p['pooled_image_auroc']:.1f} vs {100 * sim['pooled_image_auroc']:.1f} on renders; every photo rejected, so 0/{mr['n']} misses but {100 * p['scrap_share_at_mix']:.0f}% of parts scrapped | Thresholds from renders cannot be used on photos |
| Reference run: bank from real good photos | Separates the render-to-photo gap from how hard the photos are | Pooled AUROC {100 * ref['pooled_image_auroc']:.1f}: real training photos do not fix the ranking | Better features or more real data are needed, not just recalibration |
| Per-defect-type table (from saved scores, no photo re-read) | The rules promised results per toy and per defect type | With real-photo banks stains are found ({100 * r['by_type']['Stains']['reference_pooled_image_auroc_vs_all_good']:.1f}) but missing parts are not ({100 * r['by_type']['Missing']['reference_pooled_image_auroc_vs_all_good']:.1f}) | Missing parts need a method that knows what should be there |
| Drift check (KS) | Would a monitor have warned? | D = {ks['statistic']:.2f}, p = {ks['p']:.0e}: good photos and good renders do not overlap | A score-distribution monitor belongs in any deployment |
| `verify_phase6.py` | A second route for every number | Rank-formula AUROC, redrawn bootstrap, beta-quantile interval, hand-written KS, Pillow masks and refitted reference scaling all agree | Phase 7 (ONNX INT8) is checked against these same scores |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 6: from renders to real photos\n\n"
        "**Concept: sim-to-real transfer.** Renders have perfect lighting and clean backgrounds; real photos have glare, "
        "shadows and clutter. A model that only learned renders may treat those differences as defects. Here the frozen "
        "model and the Phase 5 thresholds run once, unchanged, on real photos of 10 toys, and the result is reported as "
        "it came out. This notebook reads saved results only."))
    c.append(nbf.v4.new_code_cell(
        "from pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "doc = Path('docs/SIM_TO_REAL.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Result')[1].split('## Per toy')[0]))"))
    c.append(nbf.v4.new_code_cell(
        "display(Image('docs/figures/phase6/score_shift.png'))\ndisplay(Image('docs/figures/phase6/per_toy_auroc.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Per toy and what it means"))
    c.append(nbf.v4.new_code_cell("display(Markdown('## Per toy' + doc.split('## Per toy')[1].split('## Figures')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase6', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
