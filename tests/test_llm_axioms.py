import json
from collections import Counter

from scripts import llm_axioms as la
from scripts.llm_judge import GroqJudge


class FakeResponse:
    def __init__(self, content):
        self.status_code = 200
        self._content = content
        self.headers = {}
        self.text = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    def __init__(self, contents):
        self.contents = list(contents)
        self.payloads = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        return FakeResponse(self.contents.pop(0))


def test_parse_proposals_is_lenient_and_caps_the_classes():
    text = 'Sure: {"1": {"subject": ["person", "a", "b", "c", "d"], "object": ["horse"]}, "9": {}}'
    got = la.parse_proposals(text, 2)
    assert got == {1: {"subject": ["person", "a", "b", "c"], "object": ["horse"]}}
    assert la.parse_proposals("no json", 1) == {}


def test_generate_caches_by_relation_and_retries_skipped_ones(tmp_path):
    first = json.dumps({"1": {"subject": ["person"], "object": ["animal"]}})       # skips relation 2
    second = json.dumps({"1": {"subject": ["person"], "object": ["clothing"]}})
    s = FakeSession([first, second])
    client = GroqJudge("test-model", tmp_path / "c.json", rpm=0, api_key="k", session=s)
    out = la.generate(["ride", "wear"], {"ride": "riding"}, {"ride": "man riding horse",
                                                             "wear": "man wear shirt"}, client)
    assert out == {"ride": {"subject": ["person"], "object": ["animal"]},
                   "wear": {"subject": ["person"], "object": ["clothing"]}}
    assert '"riding"' in s.payloads[0]["messages"][1]["content"]
    assert json.loads((tmp_path / "c.json").read_text())["wear"]["object"] == ["clothing"]


def test_map_class_normalises_and_lemmatises():
    known = lambda t: t in {"person", "body_part", "dog"}
    assert la.map_class("The Person", known) == "person"
    assert la.map_class("body part", known) == "body_part"
    assert la.map_class("dogs", known) == "dog"
    assert la.map_class("xyzzy", known) is None


def test_symbolic_check_rejects_contradictions_but_not_broad_classes():
    thesis = {("wear", "PositiveDomain"): ["person"]}
    assert la.symbolic_check("vehicle", "wear", "PositiveDomain", thesis, set()) == "contradicts_thesis"
    assert la.symbolic_check("organism", "wear", "PositiveDomain", thesis, set()) == "ok"   # broad
    assert la.symbolic_check("man", "wear", "PositiveDomain", thesis, set()) == "ok"
    assert la.symbolic_check("vehicle", "ride", "PositiveDomain", thesis, set()) == "ok"  # no thesis axiom
    assert la.symbolic_check("qwzx", "wear", "PositiveDomain", thesis, set()) == "not_noun"
    assert la.clashes("cat", "dog", {("cat", "dog")})


class FakeHierarchy:
    def __init__(self, up):
        self._up = up

    def is_under(self, x, c):
        return c == x or c in self._up.get(x, ())


def test_coverage_and_truth_on_test_against_random_negatives():
    h = FakeHierarchy({"man": {"person"}, "woman": {"person"}, "horse": {"animal"}, "brie": {"food"}})
    assert la.coverage(Counter({"man": 3, "horse": 1}), "person", h) == 0.75
    test_pos = {"ride": {"s": Counter({"man": 4, "woman": 2}), "o": Counter()}}
    test_neg = {"ride": {"s": ["brie", "horse", "man"], "o": []}}
    holds, cp, cn = la.truth_on_test("person", "ride", "s", test_pos, test_neg, h)
    assert holds and cp == 1.0 and abs(cn - 1 / 3) < 1e-9
    assert la.truth_on_test("person", "ride", "o", test_pos, test_neg, h) == (None, None, None)


def test_precision_and_evaluate_count_the_funnel():
    rows = [
        {"term": "person", "symbolic": "ok", "keep_symbolic": True, "keep_evidence": True, "keep_ltn": True,
         "keep_all": True, "holds": True, "coverage": 0.9, "lift": 4.0, "ltn_auc": 0.9, "in_thesis": True},
        {"term": "food", "symbolic": "ok", "keep_symbolic": True, "keep_evidence": False, "keep_ltn": False,
         "keep_all": False, "holds": False, "coverage": 0.0, "lift": 0.0, "ltn_auc": 0.5, "in_thesis": False},
        {"term": None, "symbolic": "unmapped", "keep_symbolic": False, "keep_evidence": False,
         "keep_ltn": False, "keep_all": False, "holds": None, "coverage": None, "lift": None,
         "ltn_auc": None, "in_thesis": False},
    ]
    res = la.evaluate(rows)
    assert res["funnel"]["proposed"] == 3 and res["funnel"]["mapped"] == 2
    assert res["precision"]["keep_all"] == {"kept": (1.0, 1), "rejected": (0.0, 1)}
    assert res["score_auc"]["coverage"][0] == 1.0
    assert res["thesis_agreement"] == 0.5
