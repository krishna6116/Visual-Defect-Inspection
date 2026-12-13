"""Build and execute notebooks/08_demo.ipynb from the Phase 8 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase8
"""
import json
import statistics
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/08_demo.ipynb")


def why_table() -> str:
    ev = json.loads(Path("results/phase8/page_vs_python.json").read_text())
    cfg = json.loads(Path("web/results.json").read_text())
    f, u, m, t = ev["fixed"], ev["uploads"], ev["mobile"], ev["throttled"]
    worst = max(x["abs_diff"] for x in f)
    heat = max(x["heatmap_max_diff"] for x in f)
    uz = statistics.median(x["abs_diff_z"] for x in u)
    same = sum(x["same_decision"] for x in u)
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Plan before page code | Tolerances and the five test images had to be fixed before any browser score existed | The plan was applied as written | Changes after the first live check are labelled post hoc |
| Test hosts before choosing | A browser can only download model files from a host that allows cross-site requests | GitHub release files are blocked; Hugging Face allows them | Model files on Hugging Face, page on GitHub Pages |
| SHA-256 check in the page | A visitor should never run a corrupted or swapped model | The browser's built-in Web Crypto computes SHA-256, so no extra library is needed | The page refuses to run on a mismatch |
| Heatmap in JavaScript | Enlarging and smoothing are display steps outside the ONNX graph | Bilinear + Gaussian with mirrored edges match Python to {heat:.0e} | One model file serves Python and the browser |
| Generated results panel | No number typed by hand | Every displayed value traced to a results file and checked on the live page | The README can link the demo without copying numbers |
| Playwright verifier | A second route, on the real live page | Page vs Python worst score difference {worst:.0e} (limit 1e-3), same decisions | Future page changes are re-checked the same way |
| Uploads vs Pillow resizing | Browsers resize images differently | Median {uz:.2f} z difference; same decision {same}/{len(u)} | The page warns that uploads are approximate |
| Explain good samples showing Reject (post hoc) | The first live check rejected both good test images | The page was right: Phase 5's thresholds accept only {cfg['note']['good_accept']} of good parts | The page now says so; better thresholds need a better model |
| Phone and throttled runs | Most visitors open a portfolio link on a phone | First model load {m['load_s']:.0f} s on Wi-Fi, {t['first_model_load_s']:.0f} s at {t['network'].split(',')[0]} | The download size is stated up front; Phase 9 writes it up |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 8: the browser demo\n\n"
        "**Concept: running the model where the user is.** The Phase 7 ONNX model runs inside the visitor's browser with "
        "onnxruntime-web (WebAssembly). Nothing is uploaded to a server: the page downloads the model once, checks its "
        "fingerprint, and scores images on the device. The risk is that the browser computes something slightly different "
        "from Python, so the page is checked against Python on fixed images. This notebook reads saved results only."))
    c.append(nbf.v4.new_code_cell(
        "from pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "doc = Path('docs/DEMO.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Page vs Python')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## Does the page give the same answers as Python?"))
    c.append(nbf.v4.new_code_cell("display(Markdown('## Page vs Python' + doc.split('## Page vs Python')[1].split('## Phone')[0]))"))
    c.append(nbf.v4.new_markdown_cell("## On a phone-sized screen"))
    c.append(nbf.v4.new_code_cell("display(Image('docs/figures/phase8/mobile_result.png', width=320))\n"
                                  "display(Markdown('## Phone' + doc.split('## Phone')[1]))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase8', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
