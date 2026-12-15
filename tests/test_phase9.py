import re
import subprocess
import sys

from scripts import verify_phase9 as V
from writeup import report_phase9 as R
from writeup.facts import facts
from writeup.labels import GROUPS, LABELS


def test_two_routes_agree_on_every_fact():
    mine, theirs = V.expected(), {k: f.text for k, f in facts().items()}
    differ = {k: (theirs[k], mine[k]) for k in mine if theirs.get(k) != mine[k]}
    assert differ == {}


def test_committed_documents_are_current():
    for rel, text in R.render().items():
        assert V.read(rel) == text, rel


def test_every_result_row_has_a_label_once():
    names = [n for _, g in GROUPS for n in g]
    assert len(names) == len(set(names)) and all(n in LABELS for n in names)


def test_number_scanner_sees_typed_numbers_but_not_structure():
    assert V.numbers("Step 2 of the plan, INT8, 78.9 (76.4 to 81.4) and 1,113 parts, +1.4 or -4.5, 37%.") == ["78.9", "76.4", "81.4", "1,113", "+1.4", "-4.5", "37%"]


def test_readme_commands_come_from_the_readme():
    out = subprocess.run([sys.executable, "scripts/readme_commands.py"], capture_output=True, text=True, encoding="utf-8").stdout
    assert out.startswith("python -m venv") and "pytest -q" in out and out in V.read("README.md")


def test_no_contact_details_in_the_write_up():
    for rel in R.FILES:
        assert not re.search(r"[\w.]+@[\w-]+\.\w+|\+?\d[\d\s()-]{9,}\d", re.sub(r"https?://\S+", "", V.read(rel))), rel
