"""The exported demo (scripts/export_demo_assets.py): skipped when it has not been built."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo" / "build" / "assets"
pytestmark = pytest.mark.skipif(not (ASSETS / "manifest.json").exists(),
                                reason="demo not built (python scripts/export_demo_assets.py)")


@pytest.fixture(scope="module")
def app():
    sys.path.insert(0, str(ROOT / "demo"))
    import app as demo_app
    from demo_core import Demo

    return demo_app.build(Demo(ASSETS))


def test_every_tab_answers_its_presets(app):
    h = app.handlers
    presets = __import__("json").loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))["presets"]
    for s, rel, o in presets["roles"]:
        out = h["role"](s, rel, o)
        assert "Error" not in out and "| Domain/range model (axioms) |" in out
    for x, c in presets["membership"]:
        out = h["member"](x, c)
        assert "Error" not in out and "Membership model" in out
    for rel in presets["llm"]:
        assert "| Side | LLM class |" in h["llm"](rel)
    for s, o in presets["predict"]:
        out = h["predict"](s, o)
        assert "Error" not in out and "| 1 |" in out


def test_unknown_concepts_give_a_message_not_a_crash(app):
    assert "Error" in app.handlers["role"]("qwzx_not_a_concept", "ride", "horse")
    assert "Error" in app.handlers["predict"]("man", "qwzx_not_a_concept")


def test_axioms_separate_the_hard_negative():
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_core import Demo

    d = Demo(ASSETS)
    horse = {r["model"]: r for r in d.role_check("man", "ride", "horse")["rows"]}
    cat = {r["model"]: r for r in d.role_check("man", "ride", "cat")["rows"]}
    assert horse["dr"]["range"] > 0.5 > cat["dr"]["range"]
