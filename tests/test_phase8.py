import json
from pathlib import Path

from scripts import build_web as B
from scripts import verify_phase8 as V


def test_results_json_is_generated_from_results_files():
    cur = json.loads(Path("web/results.json").read_text())
    assert cur == B.build(cur["model_base_url"])


def test_two_routes_agree_on_samples_and_numbers():
    demo = json.loads(Path("results/phase7_speed.json").read_text())["demo"]["toys"]
    assert [s["file"] for s in B.samples(demo)] == V.sample_choice(demo)
    assert [h["value"] for h in B.headline()] == V.expected_display()["values"]


def test_fixed_five_are_distinct_and_stable():
    files = V.sample_choice(["08Sabertooth", "06Bird", "03Mallard"])
    a, b = V.fixed_five(files), V.fixed_five(list(reversed(files)))
    assert a == b and len(set(a)) == 5


def test_decision_bands():
    assert V.decide(-6, -5, -4) == "accept"
    assert V.decide(-5, -5, -4) == "review"
    assert V.decide(-4, -5, -4) == "reject"
