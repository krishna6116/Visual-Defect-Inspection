"""Build and execute notebooks/09_writeup.ipynb from the Phase 9 files (no raw data needed).

Run:  python -m scripts.make_notebook_phase9
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from writeup.facts import facts

OUT = Path("notebooks/09_writeup.ipynb")


def why_table() -> str:
    f = {k: v.text for k, v in facts().items()}
    return f"""## Why we did these tasks

| Task | Why we did it | What we learned | What it changes next |
|---|---|---|---|
| Scorecard before writing | It is easy to call a write-up finished because it looks finished | Ten checks, including a ban on overclaims | The old first line promised a "guaranteed" miss rate; it was rewritten |
| `writeup/facts.py` | One place for every published number, with its source | {len(f)} facts feed five documents | A changed result updates every document at once |
| Generated README and case study | Hand-typed numbers go stale | The text can stay plain because the numbers are safe | Edit the renderer, never the README |
| Independent verifier | The renderer could be wrong in the same way as the facts file | It recomputes scores from per-image results. It found that the render score of {f['render']} leaves out burrs, which no document said | The rule is now stated where the number appears |
| Planted errors | A check that never fails proves nothing | Six deliberate errors, each caught | The verifier can be trusted on real edits |
| Second look at the Phase 8 check | Its claim was about to be published | The added toys had been checked on good parts only | One defective image per toy was added: {f['demo_images']} images now agree |
| Recorded demo | Many readers will not wait for a {f['mb_first']} download | The recording shows a good part rejected by mistake | The mistake opens the best interview question |
| README commands in CI | "Run locally" sections are rarely run | CI now types exactly what the README says | A broken instruction fails the build |
"""


def main() -> None:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    c.append(md("# Phase 9: the write-up\n\n"
                "**Concept: a write-up is a result too.** It can be wrong, out of date or too generous, so it gets the same treatment as a "
                "model: rules first, one source for every number, and a check by a second route.\n\n"
                "```\nresults files -> writeup/facts.py -> writeup/report_phase9.py -> README, case study, results, release notes\n"
                "results files -> scripts/verify_phase9.py (its own calculations) -> compares with the documents\n```"))
    c.append(code("import json, os, subprocess, sys\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
                  "os.chdir(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd())\nsys.path.insert(0, '.')\n"
                  "sc = json.loads(Path('prereg/phase9_scorecard.json').read_text(encoding='utf-8'))\n"
                  "display(Markdown('## The scorecard, fixed before writing\\n\\n| | Check | How |\\n|---|---|---|\\n' + "
                  "'\\n'.join(f\"| {x['id']} | {x['name']} | {x['kind']} |\" for x in sc['checks'])))"))
    c.append(md("## One fact, from file to sentence"))
    c.append(code("from writeup.facts import facts\nF = facts()\nfor k in ('test_auroc', 'miss', 'good_reject', 'real', 'int8_changed'):\n"
                  "    print(f'{k:14} {F[k].text:8} {F[k].source}')"))
    c.append(md("## The demo as the README shows it"))
    c.append(code("display(Image('docs/figures/phase9/demo.gif'))"))
    c.append(md("## Does the write-up match the results?"))
    c.append(code("r = subprocess.run([sys.executable, '-m', 'scripts.verify_phase9'], capture_output=True, text=True)\nprint(r.stdout)"))
    c.append(md(why_table()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    nbf.write(nb, OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
