"""Phase 9: the repository's social preview image (1280 x 640), with numbers from writeup/facts.py.

Run in the Playwright environment:  .venv-pw/Scripts/python -m scripts.social_preview
"""
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

from writeup.facts import ROOT, facts

OUT = ROOT / "docs" / "figures" / "phase9" / "social_preview.png"


def html() -> str:
    f = {k: v.text for k, v in facts().items()}
    hero = base64.b64encode((ROOT / "web" / "hero.png").read_bytes()).decode()
    stats = ((f["test_auroc"], "image AUROC from many angles"), (f["miss"], f"of defects missed, with {f['good_reject']} of good parts rejected"), (f["real"], "image AUROC on real photos"))
    cells = "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in stats)
    return f"""<style>*{{box-sizing:border-box;margin:0}}body{{width:1280px;height:640px;font-family:'Segoe UI',system-ui,sans-serif;color:#fff;
background:radial-gradient(900px 500px at 90% 0,#14504f,transparent 65%),linear-gradient(160deg,#0b1f2a,#12313f);padding:64px 70px;display:flex;gap:56px;align-items:center}}
h1{{font-size:66px;line-height:1.06;letter-spacing:-.02em}}p{{font-size:27px;line-height:1.4;color:#cbd5e1;margin:20px 0 38px}}.l{{flex:1}}
.s{{display:flex;gap:28px}}.s div{{flex:1;border-top:3px solid #14b8a6;padding-top:12px}}.s b{{display:block;font-size:38px}}.s span{{font-size:19px;line-height:1.3;color:#cbd5e1;display:block}}
img{{width:400px;border-radius:24px;box-shadow:0 24px 60px rgba(0,0,0,.4)}}</style>
<div class="l"><h1>Visual Defect Inspection</h1><p>Learns from good parts only. Accepts, rejects or asks a person. Runs in your browser.</p><div class="s">{cells}</div></div>
<img src="data:image/png;base64,{hero}">"""


if __name__ == "__main__":
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 640})
        page.set_content(html())
        page.wait_for_function("document.images[0].complete")
        page.screenshot(path=str(OUT))
        b.close()
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
