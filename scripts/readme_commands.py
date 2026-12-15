"""Print the first 'Run locally' bash block of README.md, so CI runs exactly what the README tells a reader to type.

Run:  python scripts/readme_commands.py > run.sh && bash -euo pipefail run.sh
"""
import re
import sys
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
block = re.search(r"## Run locally.*?```bash\n(.*?)```", text, flags=re.S)
if not block:
    sys.exit("README.md has no bash block under 'Run locally'")
sys.stdout.write(block.group(1))
