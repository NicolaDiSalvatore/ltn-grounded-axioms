"""The static demo (demo/static/core.js, run in Node) gives the same answers
as the Gradio demo's Python core on the same checkpoints. Skipped unless both
demos are built (scripts/export_demo_assets.py, scripts/export_static_demo.py)
and Node is installed."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo" / "build" / "assets"
STATIC = ROOT / "demo" / "static_build"
TOL = 0.02  # float16 weights

pytestmark = pytest.mark.skipif(
    not (ASSETS / "manifest.json").exists() or not (STATIC / "data" / "data.json").exists()
    or shutil.which("node") is None, reason="demos not built or Node missing")


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_core import Demo

    py = Demo(ASSETS)
    p = py.manifest["presets"]
    queries = ([["role", *q] for q in p["roles"]] + [["role", "dog", "eat", "frisbee"]]
               + [["member", *q] for q in p["membership"]] + [["predict", *q] for q in p["predict"]]
               + [["llm", r] for r in p["llm"]] + [["role", "no_such_concept", "ride", "horse"]])
    path = tmp_path_factory.mktemp("static") / "queries.json"
    path.write_text(json.dumps(queries), encoding="utf-8")
    run = subprocess.run(["node", str(ROOT / "tests" / "static_demo_check.mjs"), str(STATIC), str(path)],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    js = json.loads(run.stdout)
    calls = {"role": py.role_check, "member": py.membership, "predict": py.predict, "llm": py.llm_axioms}
    out = []
    for (kind, *args), j in zip(queries, js):
        try:
            ref = calls[kind](*args)
        except ValueError as e:
            ref = {"error": str(e)}
        out.append((kind, args, ref, j))
    return out


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL


def test_roles(answers):
    for kind, args, ref, js in answers:
        if kind != "role" or "error" in ref:
            continue
        for key in ("domain_classes", "range_classes", "seen_in_training", "pair_relations",
                    "llm_subject", "llm_object"):
            assert ref[key] == js[key], (args, key)
        for r, j in zip(ref["rows"], js["rows"], strict=True):
            assert r["model"] == j["model"]
            for key in ("relation", "domain", "range"):
                assert close(r[key], j[key]), (args, r["model"], key, r[key], j[key])


def test_membership(answers):
    for kind, args, ref, js in answers:
        if kind != "member":
            continue
        for r, j in zip(ref["rows"], js["rows"], strict=True):
            assert close(r["truth"], j["truth"]), (args, r["model"], r["truth"], j["truth"])
            # Top classes: the same values; names may swap where values tie within float16 error.
            for (rv, _), (jv, _) in zip(r["top"], j["top"], strict=True):
                assert abs(rv - jv) <= TOL, (args, r["model"], r["top"], j["top"])
            assert r["top"][0][1] == j["top"][0][1] or abs(r["top"][0][0] - r["top"][1][0]) <= TOL


def test_predict(answers):
    for kind, args, ref, js in answers:
        if kind != "predict":
            continue
        assert ref["observed"] == js["observed"]
        assert [r for r, _ in ref["prior"]] == [r for r, _ in js["prior"]], args  # exact counts
        for (_, rv), (_, jv) in zip(ref["prior"], js["prior"], strict=True):
            assert abs(rv - jv) < 1e-6
        for key in ("ltn", "combined"):
            assert abs(ref[key][0][1] - js[key][0][1]) <= 0.05 * max(1, abs(ref[key][0][1])), (args, key)


def test_llm_and_errors(answers):
    for kind, args, ref, js in answers:
        if kind == "llm":
            assert ref == js
        if "error" in ref:
            assert "error" in js
