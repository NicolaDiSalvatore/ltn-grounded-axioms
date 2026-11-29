"""Round 4: LLM-judge baseline (no network: the Groq session is faked)."""
import json

from scripts import llm_judge as lj


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Answers 'true' statements (containing 'animal' or 'person') with 90, others with 10;
    skips the last statement of the first request and rate-limits once."""

    def __init__(self):
        self.calls = 0

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls += 1
        if self.calls == 1:
            return FakeResponse(429, headers={"retry-after": "0"})
        lines = json["messages"][1]["content"].split("\n")
        scores = {str(i + 1): (90 if ("animal" in l or "person" in l) else 10) for i, l in enumerate(lines)}
        if self.calls == 2:
            scores.pop(str(len(lines)))
        return FakeResponse(200, {"choices": [{"message": {"content": __import__("json").dumps({"scores": scores})}}]})


def test_statements_and_labels():
    assert lj.label("/c/en/tv_set") == "tv set"
    assert lj.statement("IsA", "dog", "animal") == "A dog is an animal."
    assert lj.statement("Synonym", "cab", "taxi") == '"cab" and "taxi" mean the same thing.'


def test_parse_is_lenient_and_clipped():
    assert lj.GroqJudge.parse('{"scores": {"1": 90, "2": 150, "9": 5}}', 2) == {1: 0.9, 2: 1.0}
    assert lj.GroqJudge.parse('sure: "1": 30, "2": 70', 2) == {1: 0.3, 2: 0.7}


def test_judge_scores_retries_and_caches(tmp_path):
    cache = tmp_path / "cache.json"
    judge = lj.GroqJudge("m", cache, rpm=0, api_key="k", session=FakeSession())
    sts = ["A dog is an animal.", "A dog is a vehicle.", "A man is a person.", "A cat is a person."]
    probs = judge.score(sts, batch=4)
    assert probs == {"A dog is an animal.": 0.9, "A dog is a vehicle.": 0.1,
                     "A man is a person.": 0.9, "A cat is a person.": 0.9}
    assert json.loads(cache.read_text(encoding="utf-8")) == probs
    again = lj.GroqJudge("m", cache, rpm=0, api_key="k", session=FakeSession())
    assert again.score(sts) == probs and again.requests == 0


def test_items_auc_and_paired_diff():
    axioms = [{"axiom_id": "t1", "split": "test", "relation_type": "IsA", "subject": "dog", "object": "animal"},
              {"axiom_id": "t2", "split": "train", "relation_type": "IsA", "subject": "cat", "object": "animal"}]
    corrupted = [{"axiom_id": "corrupt_t1", "corrupted_from": "t1", "relation_type": "IsA",
                  "subject": "dog", "object": "vehicle"}]
    items = lj.instance_items(axioms, corrupted)
    assert [(i[0], i[1]) for i in items] == [("t1", True), ("corrupt_t1", False)]
    sc = lj.item_scores(items, {"A dog is an animal.": 0.9, "A dog is a vehicle.": 0.2})
    a, ci = lj.auc_ci(*lj.split_scores(items, sc), b=50)
    assert a == 1.0 and ci[0] == 1.0
    d, lo, hi, n = lj.paired_diff(items, sc, {"t1": 0.1, "corrupt_t1": 0.8}, n_boot=20)
    assert (d, n) == (1.0, 2)


def test_dr_items_take_max_over_classes():
    facts = {"positive": [{"rel": "ride", "s": "man", "o": "horse"}],
             "negative": [{"rel": "ride", "s": "cat", "o": "horse", "corruption": "subject", "kind": "hard", "hard_source": "hard"}]}
    axioms = [{"relation_type": "PositiveDomain", "arity": 2, "subject": "ride", "objects": ["person", "animal"]}]
    dr = lj.dr_items(facts, axioms, 5)
    dom = dr["PositiveDomain"]
    assert [(i[1], i[2]) for i in dom] == [(True, ["A man is a person.", "A man is an animal."]),
                                           (False, ["A cat is a person.", "A cat is an animal."])]
    sc = lj.item_scores(dom, {"A man is a person.": 0.9, "A man is an animal.": 0.3,
                              "A cat is a person.": 0.1, "A cat is an animal.": 0.95})
    assert list(sc.values()) == [0.9, 0.95]
    assert dr["PositiveRange"] == []


def test_no_cache_and_empty_cache_file(tmp_path):
    assert lj.GroqJudge("m", None, api_key="k", session=FakeSession()).cache == {}
    empty = tmp_path / "cache.json"
    empty.write_text("", encoding="utf-8")
    assert lj.GroqJudge("m", empty, api_key="k", session=FakeSession()).cache == {}


def test_unknown_model_lists_the_available_ones(tmp_path):
    import pytest

    class S:
        def post(self, *a, **k):
            return FakeResponse(404, {"error": {"code": "model_not_found"}})

        def get(self, *a, **k):
            return FakeResponse(200, {"data": [{"id": "model-b"}, {"id": "model-a"}]})

    judge = lj.GroqJudge("gone", tmp_path / "c.json", rpm=0, api_key="k", session=S())
    with pytest.raises(SystemExit, match="model-a\n  model-b"):
        judge.score(["A dog is an animal."])


def test_reasoning_effort_only_for_gpt_oss(tmp_path):
    sent = []

    class S(FakeSession):
        def post(self, url, headers=None, json=None, timeout=None):
            sent.append(json)
            self.calls = max(self.calls, 2)   # skip the fake 429 / dropped answer
            return super().post(url, headers=headers, json=json, timeout=timeout)

    lj.GroqJudge("openai/gpt-oss-120b", None, rpm=0, api_key="k", session=S()).score(["A dog is an animal."])
    lj.GroqJudge("qwen/qwen3.8-27b", None, rpm=0, api_key="k", session=S()).score(["A dog is an animal."])
    assert sent[0]["reasoning_effort"] == "low" and "reasoning_effort" not in sent[1]


def test_role_items_keep_ids_and_drop_unclear_relations():
    facts = {"positive": [{"rel": "ride", "s": "man", "o": "horse"}, {"rel": "no", "s": "man", "o": "dog"}],
             "negative": [{"rel": "ride", "s": "cat", "o": "horse", "corruption": "subject",
                           "kind": "hard", "hard_source": "hard"}]}
    axioms = [{"relation_type": "PositiveDomain", "arity": 2, "subject": "ride", "objects": ["person"]},
              {"relation_type": "PositiveDomain", "arity": 2, "subject": "no", "objects": ["person"]}]
    dr = lj.dr_items(facts, axioms, 5)
    groups, ltn_group = lj.role_items(dr)
    role = groups["RoleDomain"]
    assert [i[0] for i in role] == [i[0] for i in dr["PositiveDomain"]]
    assert role[0][2] == ['A man can be the subject of "ride", as in "man ride …".']
    assert len(groups["RoleDomain_clear"]) == len(role) - 1 == len(groups["PositiveDomain_clear"])
    assert ltn_group["RoleDomain_clear"] == "PositiveDomain"
    assert lj.role_statement("ride", "horse", "object") == 'A horse can be the object of "ride", as in "… ride horse".'


def test_vg_role_items_use_original_predicates(tmp_path):
    table = tmp_path / "vg.json"
    table.write_text(json.dumps({"solve": {"total": 3, "top": [["licking a", 2], ["licks", 1]]},
                                 "ride": {"total": 1, "top": [["riding", 1]]}}), encoding="utf-8")
    vg = lj.load_vg_predicate_strings(table)
    assert vg == {"solve": "licking", "ride": "riding"}
    facts = {"positive": [{"rel": "solve", "s": "dog", "o": "plate"}], "negative": []}
    axioms = [{"relation_type": "PositiveDomain", "arity": 2, "subject": "solve", "objects": ["animal"]}]
    dr = lj.dr_items(facts, axioms, 5)
    groups, ltn_group = lj.vg_role_items(dr, vg)
    assert groups["RoleVGDomain"][0][2] == ['A dog can be the subject of "licking", as in "dog licking …".']
    assert groups["RoleVGDomain"][0][0] == dr["PositiveDomain"][0][0]
    assert ltn_group["RoleVGRange"] == "PositiveRange"
