"""Phase 9: record the demo video (captioned, no sound) and the frames of the README GIF from the live page.

Run in the Playwright environment:  .venv-pw/Scripts/python scripts/record_demo.py [--url URL]
Then in the project environment:    python -m scripts.record_demo --gif
The video goes to data/phase9/demo.webm (not committed; attached to the release); the GIF to docs/figures/phase9/demo.gif.
Numbers in captions are read from the page's own results.json, never typed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "phase9"
FRAMES = OUT / "frames"
GIF = ROOT / "docs" / "figures" / "phase9" / "demo.gif"
LOAD_MS = 600_000

OVERLAY = """
() => {
  const c = document.createElement('div'); c.id = 'cap';
  c.style.cssText = 'position:fixed;left:50%;bottom:26px;transform:translateX(-50%);max-width:980px;padding:13px 24px;border-radius:12px;'
    + 'background:rgba(8,20,28,.93);color:#fff;font:600 22px/1.4 system-ui,Segoe UI,sans-serif;text-align:center;z-index:9999;transition:opacity .25s;opacity:0';
  const m = document.createElement('div'); m.id = 'cur';
  m.style.cssText = 'position:fixed;width:24px;height:24px;margin:-12px 0 0 -12px;border-radius:50%;background:rgba(20,184,166,.45);'
    + 'border:2px solid #0f766e;z-index:9998;transition:left .5s,top .5s;left:640px;top:360px;pointer-events:none';
  document.body.append(c, m);
}
"""


class Film:
    def __init__(self, page):
        self.p = page

    def say(self, text: str, seconds: float = 0):
        self.p.evaluate("t => { const c = document.getElementById('cap'); c.textContent = t; c.style.opacity = t ? 1 : 0; }", text)
        if seconds:
            time.sleep(seconds)

    def scroll(self, selector: str, offset: int = 20, wait: float = 1.0):
        self.p.evaluate("([s, o]) => window.scrollTo({top: document.querySelector(s).getBoundingClientRect().top + scrollY - o, behavior: 'smooth'})",
                        [selector, offset])
        time.sleep(wait)

    def point(self, selector: str):
        b = self.p.locator(selector).first.bounding_box()
        self.p.evaluate("([x, y]) => { const m = document.getElementById('cur'); m.style.left = x + 'px'; m.style.top = y + 'px'; }",
                        [b["x"] + b["width"] / 2, b["y"] + b["height"] / 2])
        time.sleep(0.6)

    def sample(self, file: str):
        sel = f'#samples button[data-file="{file}"]'
        self.point(sel)
        self.p.evaluate("document.body.dataset.ready = 'x'")
        self.p.click(sel)
        self.p.wait_for_function("document.body.dataset.ready === 'result' || /^Error/.test(document.getElementById('status').textContent)", timeout=LOAD_MS)
        if self.p.text_content("#status").startswith("Error"):
            raise RuntimeError(self.p.text_content("#status"))

    def badge(self) -> str:
        return self.p.evaluate("window.__lastResult.decision")


GOOD_ACCEPT = ("05Whale", "samples/05Whale/good_21.png")
GOOD_REVIEW = ("02Unicorn", "samples/02Unicorn/good_14.png")
MISSING = "samples/08Sabertooth/Missing_92.png"
GOOD_REJECT = "samples/08Sabertooth/good_8.png"


def need(film, want):
    if film.badge() != want:
        raise RuntimeError(f"expected {want}, page says {film.badge()}")


def video(browser, url) -> None:
    tmp = OUT / "video"
    shutil.rmtree(tmp, ignore_errors=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 720}, record_video_dir=str(tmp), record_video_size={"width": 1280, "height": 720})
    page = ctx.new_page()
    t0 = time.perf_counter()
    page.goto(url)
    page.wait_for_function("document.body.dataset.ready === 'page'", timeout=60_000)
    cfg = page.evaluate("fetch('results.json').then(r => r.json())")
    note = cfg["note"]
    page.evaluate(OVERLAY)
    f = Film(page)
    f.say("Factories have many images of good parts and very few of defects.", 3.5)
    f.say("This inspector learned from good parts only.", 3)
    f.say(f"{cfg['dataset']['toys']} toy assemblies, each seen from many angles. This is the one the model handles best.")
    f.scroll("#toys", 120, 4)
    f.say("Clicking a sample downloads the model once. It runs on this device; nothing is uploaded.")
    f.scroll("#samples", 130)

    # every result caption appears together with its result, and no caption outlives its scene
    def result(file, want, text, seconds):
        f.sample(file)
        need(f, want)
        f.say(text)
        f.scroll("#view", 20, seconds)
        f.point("#show-heat")

    result(MISSING, "reject", "A piece is missing here. The ring marks the most unusual spot, and the decision is reject.", 6)
    f.say("Now a good part of the same toy.")
    f.scroll("#samples", 130, 1.5)
    result(GOOD_REJECT, "reject", f"Also rejected, and that is wrong. Missing very few defects costs a lot: {note['good_reject']} of good test parts were rejected.", 7)
    for (toy, file), want, before, after, hold in (
            (GOOD_ACCEPT, "accept", "Another toy, also a good part.", "This one is accepted.", 3.5),
            (GOOD_REVIEW, "review", "One more toy, again a good part.", "The score falls between the two thresholds, so the part goes to a person.", 4.5)):
        f.say(before)
        f.scroll("#toy-select", 160, 0.8)
        page.select_option("#toy-select", toy)
        time.sleep(0.6)
        f.scroll("#samples", 130, 0.8)
        result(file, want, after, hold)
    f.say("Rules were committed before the data was opened. Four ideas for handling angles were tested; none beat the baseline.")
    f.scroll("#timeline", 100, 6)
    f.say("Every number on this page comes from the project's results files.")
    f.scroll("#headline", 100, 4)
    f.say(f"On real photos the score fell from {note['render_auroc']} to {note['real_auroc']}. A real line needs calibration on its own camera.")
    f.scroll("#honest", 160, 6)
    f.say("Visual Defect Inspection, by Krishnakumar Balasundaram. Code, case study and demo on GitHub.")
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    time.sleep(4)
    length = time.perf_counter() - t0
    path = page.video.path()
    ctx.close()
    shutil.move(path, OUT / "demo.webm")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Wrote {OUT / 'demo.webm'} ({length:.0f} s)")


def frames(browser, url) -> None:
    shutil.rmtree(FRAMES, ignore_errors=True)
    FRAMES.mkdir(parents=True)
    ctx = browser.new_context(viewport={"width": 1120, "height": 980})
    page = ctx.new_page()
    page.goto(url)
    page.wait_for_function("document.body.dataset.ready === 'page'", timeout=60_000)
    page.evaluate(OVERLAY)
    page.evaluate("document.getElementById('cur').style.display = 'none'")
    f, shots = Film(page), []

    def shoot(ms):
        time.sleep(0.5)
        name = f"{len(shots):02d}.png"
        page.screenshot(path=str(FRAMES / name))
        shots.append([name, ms])

    f.scroll("#step2", 30, 1.5)
    f.say("Pick a sample image")
    shoot(1600)
    for toy, file, want, text in ((None, MISSING, "reject", "Missing piece: found and rejected"),
                                  (None, GOOD_REJECT, "reject", "Good part: rejected by mistake (most are)"),
                                  (*GOOD_ACCEPT, "accept", "Good part of another toy: accepted"),
                                  (*GOOD_REVIEW, "review", "Unsure: sent to a person")):
        if toy:
            page.select_option("#toy-select", toy)
        f.say("")
        f.sample(file)
        need(f, want)
        f.scroll("#step2", 30, 1.5)
        f.say(text)
        shoot(2800)
    (FRAMES / "frames.json").write_text(json.dumps(shots))
    ctx.close()
    print(f"Wrote {len(shots)} frames")


def make_gif() -> None:
    from PIL import Image
    shots = json.loads((FRAMES / "frames.json").read_text())
    ims = [Image.open(FRAMES / n).convert("RGB") for n, _ in shots]
    w = 860
    ims = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS) for im in ims]
    strip = Image.new("RGB", (w, sum(im.height for im in ims)))  # one palette for all frames, so colours do not flicker
    y = 0
    for im in ims:
        strip.paste(im, (0, y))
        y += im.height
    pal = strip.quantize(160, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    GIF.parent.mkdir(parents=True, exist_ok=True)
    ims[0].save(GIF, save_all=True, append_images=ims[1:], duration=[ms for _, ms in shots], loop=0, optimize=True, disposal=1)
    print(f"Wrote {GIF} ({GIF.stat().st_size / 1e6:.2f} MB, {len(ims)} frames)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=(ROOT / "docs/app_url.txt").read_text().strip())
    ap.add_argument("--gif", action="store_true", help="assemble the GIF from saved frames (project environment)")
    ap.add_argument("--only", choices=("video", "frames"))
    a = ap.parse_args()
    if a.gif:
        make_gif()
        return 0
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        if a.only != "video":
            frames(b, a.url)
        if a.only != "frames":
            video(b, a.url)
        b.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
