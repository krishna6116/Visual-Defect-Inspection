"""Phase 8 browser run: drives the real demo page with Playwright (prereg/phase8_plan.json, checks).

Runs in the separate Playwright environment (.venv-pw: playwright only, not a project requirement); it is called by
scripts/verify_phase8.py, which does every comparison. Standard library + playwright only.

  .venv-pw/Scripts/python scripts/browser_phase8.py --url URL --plan plan.json --out run.json --shots docs/figures/phase8

plan.json: {"fixed": [sample file, ...], "uploads": [{"toy": id, "file": sample file, "path": full-size original}, ...]}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

LOAD_TIMEOUT = 900_000  # ms; first load downloads ~170 MB per context
THROTTLE = {"label": "20 Mbit/s down, 5 Mbit/s up, 40 ms latency", "down_bps": 20e6 / 8, "up_bps": 5e6 / 8, "latency_ms": 40}


def wait_ready(page, value):
    page.wait_for_function(f"document.body.dataset.ready === '{value}' || /^Error/.test(document.getElementById('status').textContent)",
                           timeout=LOAD_TIMEOUT)
    status = page.text_content("#status")
    if status.startswith("Error"):
        raise RuntimeError(f"page reported: {status}")


def load_toy(page, toy) -> float:
    if page.query_selector(f'#toys button[data-toy="{toy}"]'):
        page.click(f'#toys button[data-toy="{toy}"]')
    else:
        page.select_option("#toy-select", toy)
    t0 = time.perf_counter()
    page.click("#load")
    page.wait_for_function("/^(Ready|Error)/.test(document.getElementById('status').textContent)", timeout=LOAD_TIMEOUT)
    status = page.text_content("#status")
    if not status.startswith("Ready"):
        raise RuntimeError(status)
    return time.perf_counter() - t0


def result(page) -> dict:
    return page.evaluate("window.__lastResult")


def run_sample(page, file) -> dict:
    page.evaluate("document.body.dataset.ready = 'x'")
    page.click(f'#samples button[data-file="{file}"]')
    wait_ready(page, "result")
    return result(page)


def run_upload(page, path) -> dict:
    page.evaluate("document.body.dataset.ready = 'x'")
    page.set_input_files("#upload", path)
    wait_ready(page, "result")
    r = result(page)
    page.set_input_files("#upload", [])
    return r


def displayed(page) -> dict:
    return page.evaluate("""() => ({
      headline: [...document.querySelectorAll('#headline .metric')].map(m => [m.querySelector('.m-label').textContent, m.querySelector('.m-value').textContent]),
      note: [...document.querySelectorAll('#note li')].map(li => li.textContent),
      rule: document.getElementById('rule').textContent,
      download_note: document.getElementById('download-note').textContent,
      toys: [...document.querySelectorAll('#toys button')].map(b => [b.dataset.toy, b.textContent]),
      all_toys: [...document.querySelectorAll('#toy-select option')].map(o => [o.value, o.textContent]),
      samples: [...document.querySelectorAll('#samples button')].map(b => b.dataset.file),
      timeline: [...document.querySelectorAll('#timeline li')].map(li => [li.querySelector('strong').textContent, li.textContent.slice(li.querySelector('strong').textContent.length)]),
      dataset: [document.getElementById('d-toys').textContent, document.getElementById('d-views').textContent, document.getElementById('d-test').textContent],
      hero_chip: document.getElementById('hero-chip').textContent,
    })""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    shots = Path(a.shots)
    shots.mkdir(parents=True, exist_ok=True)
    out = {"url": a.url, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        out["browser"] = f"Chromium {browser.version} (Playwright, headless)"

        # 1. desktop: displayed numbers, the five fixed images, uploads of the full-size originals
        ctx = browser.new_context(viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        t0 = time.perf_counter()
        page.goto(a.url)
        wait_ready(page, "page")
        out["desktop"] = {"page_ready_s": time.perf_counter() - t0}
        out["displayed"] = displayed(page)
        by_toy: dict[str, list] = {}
        for f in plan["fixed"]:
            by_toy.setdefault(f.split("/")[1], []).append(f)
        for u in plan["uploads"]:
            by_toy.setdefault(u["toy"], [])
        fixed, uploads, loads = [], [], {}
        for toy in by_toy:
            loads[toy] = load_toy(page, toy)
            for f in by_toy[toy]:
                fixed.append({"file": f, **run_sample(page, f)})
            for u in (u for u in plan["uploads"] if u["toy"] == toy):
                r = run_upload(page, u["path"])
                uploads.append({"file": u["file"], "toy": toy, "score": r["score"], "decision": r["decision"], "ms": r["ms"]})
        page.screenshot(path=str(shots / "desktop_full.png"), full_page=True)
        retries = []
        per_toy = []  # post hoc: two images of each of the 17 toys added after the first live check
        for f in plan.get("per_toy", []):
            toy = f.split("/")[1]
            if toy not in loads:
                try:
                    loads[toy] = load_toy(page, toy)
                except RuntimeError as e:  # one retry per toy if a download breaks off, as a visitor would press again (recorded)
                    retries.append(f"{toy}: {e}")
                    loads[toy] = load_toy(page, toy)
            per_toy.append({"file": f, **run_sample(page, f)})
        out["desktop"].update({"load_s": loads, "download_retries": retries, "console_errors": errors})
        out["fixed"], out["uploads"], out["per_toy"] = fixed, uploads, per_toy
        ctx.close()

        # 2. phone-sized viewport, fresh browser profile (nothing cached)
        ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        page = ctx.new_page()
        page.goto(a.url)
        wait_ready(page, "page")
        page.screenshot(path=str(shots / "mobile_top.png"))
        toy = plan["fixed"][0].split("/")[1]
        load_s = load_toy(page, toy)
        r = run_sample(page, plan["fixed"][0])
        page.locator("#step3").scroll_into_view_if_needed()
        page.locator("section:has(#step3)").screenshot(path=str(shots / "mobile_result.png"))
        out["mobile"] = {"viewport": "390 x 844, scale 2, touch", "load_s": load_s, "file": plan["fixed"][0],
                         "score": r["score"], "decision": r["decision"], "ms": r["ms"],
                         "horizontal_scroll": page.evaluate("document.documentElement.scrollWidth > window.innerWidth")}
        ctx.close()

        # 3. throttled network, fresh profile; one retry if the download breaks off (recorded, not hidden)
        attempts = []
        for attempt in (1, 2):
            ctx = browser.new_context(viewport={"width": 1280, "height": 900})
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)
            cdp.send("Network.enable")
            cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": THROTTLE["latency_ms"],
                                                           "downloadThroughput": THROTTLE["down_bps"], "uploadThroughput": THROTTLE["up_bps"]})
            try:
                t0 = time.perf_counter()
                page.goto(a.url)
                wait_ready(page, "page")
                ready_s = time.perf_counter() - t0
                load_s = load_toy(page, toy)
                r = run_sample(page, plan["fixed"][0])
                attempts.append("ok")
                out["throttled"] = {"network": THROTTLE["label"], "page_ready_s": ready_s, "first_model_load_s": load_s,
                                    "score": r["score"], "decision": r["decision"], "attempts": attempts}
                break
            except Exception as e:  # noqa: BLE001
                attempts.append(f"failed: {e}")
                out["throttled"] = {"network": THROTTLE["label"], "attempts": attempts, "first_model_load_s": 0}
            finally:
                ctx.close()
        browser.close()
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(a.out).write_text(json.dumps(out))
    print("browser run written to", a.out)


if __name__ == "__main__":
    main()
