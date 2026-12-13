"""Local server for the Phase 8 page: web/ at /, data/export/ at /models/ (with CORS, like Hugging Face).

Run:  python scripts/serve_web.py [--port 8765] [--root <repo>]
Then open http://localhost:8765/?models=http://localhost:8765/models/
"""
from __future__ import annotations

import argparse
import http.server
import os
from pathlib import Path


def handler(root: Path):
    web, models = (root / "web").resolve(), (root / "data" / "export").resolve()

    class H(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            p = path.split("?", 1)[0].split("#", 1)[0]
            if p.startswith("/models/"):
                return str(models / os.path.basename(p))
            return str(web / p.lstrip("/")) if p != "/" else str(web / "index.html")

        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass
    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler(Path(a.root))).serve_forever()


if __name__ == "__main__":
    main()
