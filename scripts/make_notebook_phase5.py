"""Build and execute notebooks/05_trust.ipynb from the Phase 5 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase5
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/05_trust.ipynb")


def why_table() -> str:
    th = json.loads(Path("results/phase5/thresholds.json").read_text())
    te = json.loads(Path("results/phase5/test_results.json").read_text())
    b, c, d = te["b_miss_rate"], te["c_shares_at_mix"], te["d_cost_per_1000"]["miss_cost_100"]
    sim = th["coverage_simulation"]
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum (and an erratum) before reading calibration images | The rules had to be exact before any score could steer them | A unit test showed the pre-registered high-threshold wording could never send a part to a human; fixed openly before any data | Test every rule on toy cases before using it |
| Put each toy's scores on one scale (held-out training views) | One pair of thresholds must work for every toy | Held-out banks are smaller, so good parts' z is negative; harmless for ranking | Phase 6 uses the same per-toy scale on real photos |
| Conformal low threshold (alpha 1%) | A miss rate a quality manager can sign off | Calibration miss rate {100 * th['calibration_miss_rate']:.2f}%; simulation mean {100 * sim['mean_miss_rate']:.2f}% | The guarantee is on the average, not on every batch |
| High threshold within 10% reviewer capacity | People are the scarce resource | Only {100 * th['calibration_shares']['good_accept']:.1f}% of good parts can be accepted at a 1% miss rate | A 77% AUROC detector cannot carry a 1% guarantee cheaply |
| Open the test split once | The honest check of everything above | Miss rate {100 * b['rate']:.2f}% ({b['misses']}/{b['n']}); review share {100 * c['review_share']:.1f}%; scrap share {100 * c['scrap_share']:.1f}% | Phase 6 asks whether this survives real photos |
| Cost model with three policies | Turn rates into a decision a manager understands | Per 1,000 parts at an assumed miss cost of 100: three-way {d['three_way']['per_1000']:,.0f}, one threshold {d['single_threshold']['per_1000']:,.0f}, all by hand {d['human_all']['per_1000']:,.0f} | Better detection, not better thresholds, is what makes automation pay |
| `verify_phase5.py` | A second route | Thresholds by sorting, costs by hand, intervals from beta quantiles all agree | Phase 6's verifier reuses these routes |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 5: trust layer\n\n"
        "**Concept: two thresholds and a guarantee.** A part scoring below the low threshold is accepted, above the high "
        "threshold rejected, and in between sent to a person. The low threshold is the dangerous one: a defective part "
        "below it ships. Conformal risk control sets it from the calibration split so the miss rate stays at or below 1% "
        "on average, as long as new parts resemble the calibration parts. The high threshold keeps human reviews within "
        "10% of parts. This notebook reads saved results only."))
    c.append(nbf.v4.new_code_cell(
        "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "doc = Path('docs/DECISIONS.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Before the test split')[1].split('## What the guarantee assumes')[0]))"))
    c.append(nbf.v4.new_code_cell(
        "display(Image('docs/figures/phase5/thresholds.png'))\ndisplay(Image('docs/figures/phase5/coverage.png'))"))
    c.append(nbf.v4.new_markdown_cell("## What the guarantee assumes"))
    c.append(nbf.v4.new_code_cell("display(Markdown(doc.split('## What the guarantee assumes')[1].split('## Figures')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase5', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
