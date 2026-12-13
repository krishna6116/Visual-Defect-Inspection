"""Build and execute notebooks/07_deployment.ipynb from the Phase 7 results (no raw data needed).

Run:  python -m scripts.make_notebook_phase7
"""
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path("notebooks/07_deployment.ipynb")


def why_table() -> str:
    s = json.loads(Path("results/phase7_speed.json").read_text())
    c, t, f = s["comparison_vs_float"]["deployed"], s["timing"], s["files"]
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Addendum before any export | The INT8 decision had to be fixed before seeing INT8 results | The rule (1% of decisions, 0.5 AUROC points) was applied as written | The demo model is chosen by the rule, not by taste |
| Rewrite the embedding for export | ONNX cannot express the uneven 4.5-wide pooling windows | The pooling simplifies exactly to 0.9 x 3x3 average + 0.1 x centre (layer2) and a channel-pair mean (layer3) | One small graph, identical to PyTorch to {s['float_check']['worst_float_patch_diff']:.0e} |
| Scoring inside the graph | One file from image to patch scores; the bank is a second input | The bank search is a large share of the time | A smaller bank would be the next speed-up, as a new model |
| INT8 with onnxruntime | 4 times smaller network ({f['inspector_fp32.onnx']['mb']:.0f} MB to {f['inspector_int8.onnx']['mb']:.0f} MB) and faster | Changes {c['decisions_changed']}/{c['n']} decisions ({100 * c['share_changed']:.2f}%), over the 1% limit, though AUROC rose | The float model ships; the write-up says why |
| Timing | What a user waits for | Float {t['float']['median_ms']:.0f} ms vs PyTorch {t['pytorch']['median_ms']:.0f} ms per image, one thread, on battery | Phase 8 measures the browser |
| `verify_phase7.py` + separate timing script | A second route | Rule re-derived from saved scores; graphs reproduce; files re-hashed | Phase 8 checks the page against these ONNX scores |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# Phase 7: fast and small\n\n"
        "**Concept: what has to ship.** The inspector is a feature network plus a memory bank with a nearest-neighbour "
        "search. Both are written into one ONNX graph so it runs outside Python. INT8 stores the network's weights as "
        "small integers: about 4 times smaller and faster, but every number is rounded, so the rule fixed in Phase 3 "
        "decides whether the rounding is acceptable. This notebook reads saved results only."))
    c.append(nbf.v4.new_code_cell(
        "from pathlib import Path\nfrom IPython.display import Image, Markdown, display\nimport os\n"
        "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\n"
        "doc = Path('docs/DEPLOYMENT.md').read_text(encoding='utf-8')\n"
        "display(Markdown(doc.split('## Does the exported model give the same answers?')[1].split('![INT8')[0]))"))
    c.append(nbf.v4.new_code_cell("display(Image('docs/figures/phase7/int8_vs_float.png'))"))
    c.append(nbf.v4.new_markdown_cell("## Size, speed and the demo"))
    c.append(nbf.v4.new_code_cell("display(Markdown('## Size' + doc.split('## Size')[1]))"))
    c.append(nbf.v4.new_markdown_cell("## Independent check (no-data part)"))
    c.append(nbf.v4.new_code_cell(
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase7', '--no-data'], capture_output=True, text=True)\n"
        "print(r.stdout)"))
    c.append(nbf.v4.new_markdown_cell(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
