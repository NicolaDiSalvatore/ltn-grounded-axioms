"""Tests for the robust splits: stratification, held-out concepts, excluded
KG pairs, pair-grouped relational split, hard negatives and bootstrap CIs."""
from collections import Counter

import numpy as np

from src import splits
from src import relational_grounding as rg
from scripts.evaluate import _auc, _auc_ci, _mean_ci


def _axioms():
    axs = []
    for i in range(100):
        axs.append({"axiom_id": f"isa_{i}", "relation_type": "IsA", "subject": f"c{i}",
                    "object": f"p{i % 7}", "objects": [f"p{i % 7}"], "arity": 1})
    for i in range(30):
        axs.append({"axiom_id": f"syn_{i}", "relation_type": "Synonym", "subject": f"s{i}",
                    "object": f"t{i}", "objects": [f"t{i}"], "arity": 1})
    for i in range(3):  # too few to split
        axs.append({"axiom_id": f"nd_{i}", "relation_type": "NegativeDomain", "subject": f"r{i}",
                    "object": "x", "objects": ["x", "y"], "arity": 2})
    return axs


def test_stratified_split_proportions_per_type():
    axs = _axioms()
    notes = splits.stratified_split(axs, 0.2, 0.1, seed=0, min_per_type=10)
    by = Counter((a["relation_type"], a["split"]) for a in axs)
    assert by[("IsA", "test")] == 20 and by[("IsA", "val")] == 8
    assert by[("Synonym", "test")] == 6 and by[("Synonym", "val")] == 2
    assert notes == {"NegativeDomain": "too_few"}
    assert by[("NegativeDomain", "train")] == 3


def test_split_is_deterministic():
    a, b = _axioms(), _axioms()
    splits.stratified_split(a, 0.2, 0.1, seed=5)
    splits.stratified_split(b, 0.2, 0.1, seed=5)
    assert [x["split"] for x in a] == [x["split"] for x in b]


def test_concept_split_keeps_the_same_excluded_pairs():
    """Main and concept-split runs must exclude the same KG pairs, so they can
    share one set of embeddings."""
    held = splits.choose_heldout_concepts(_axioms(), 0.1, seed=1)
    assert held
    main, conc = _axioms(), _axioms()
    splits.stratified_split(main, 0.2, 0.1, seed=3, heldout_concepts=held)
    splits.stratified_split(conc, 0.2, 0.1, seed=3, heldout_concepts=held, concept_split=True)
    assert splits.excluded_pairs(main) == splits.excluded_pairs(conc)
    ct = [a for a in conc if a["split"] == "concept_test"]
    assert ct and all(a["heldout_concept"] for a in ct)
    assert not any(a["split"] == "train" and a["heldout_concept"] for a in conc)


def test_excluded_pairs_cover_val_test_and_heldout():
    axs = _axioms()
    held = {"c0"}
    splits.stratified_split(axs, 0.2, 0.1, seed=0, heldout_concepts=held)
    ex = splits.excluded_pairs(axs)
    for a in axs:
        pair = frozenset((a["subject"], a["object"]))
        if a["split"] in ("val", "test") or a["subject"] in held:
            assert pair in ex
        elif a["arity"] == 1 and a["split"] == "train" and not a["heldout_concept"]:
            assert pair not in ex or any(
                b is not a and frozenset((b["subject"], b["object"])) == pair for b in axs)
    assert splits.pairs_hash(ex) == splits.pairs_hash(set(ex))


def test_pair_grouped_split_never_shares_a_pair():
    triples = [(p, f"s{i % 20}", f"o{i % 13}") for i, p in
               enumerate(["on", "holding", "carrying", "near"] * 50)]
    parts = splits.pair_grouped_split(sorted(set(triples)), 0.1, 0.1, seed=0)
    pairs = {k: {(s, o) for _, s, o in v} for k, v in parts.items()}
    assert not (pairs["train"] & pairs["test"]) and not (pairs["train"] & pairs["val"])
    assert not (pairs["val"] & pairs["test"])
    assert sum(len(v) for v in parts.values()) == len(set(triples))


def test_hard_negatives_are_siblings_never_seen_in_that_role():
    counts = Counter()
    for s in ["man", "woman", "boy"]:
        for o in ["horse", "elephant", "camel"]:
            counts[("ride", s, o)] = 3
    counts[("on", "cat", "table")] = 3
    counts[("on", "cup", "table")] = 3
    parents = {"horse": ["animal"], "elephant": ["animal"], "camel": ["animal"],
               "cat": ["animal"], "dog": ["animal"]}
    ents = {"man", "woman", "boy", "horse", "elephant", "camel", "cat", "dog", "table", "cup"}
    facts = rg.build_relational_facts(counts, ["ride"], ents, min_count=2, seed=0,
                                      val_fraction=0.0, test_fraction=0.0, parents=parents)
    hard_obj = [n for n in facts["train"]["negative"]
                if n["kind"] == "hard" and n["corruption"] == "object"]
    assert hard_obj
    ridden = {"horse", "elephant", "camel"}
    # siblings of horse that are never ridden: cat (dog is not in a VG triple)
    assert all(n["o"] not in ridden for n in hard_obj)
    assert {n["o"] for n in hard_obj if n["hard_source"] == "hard"} <= {"cat"}
    assert all((n["rel"], n["s"], n["o"]) not in counts for n in facts["train"]["negative"])
    kinds = Counter(n["kind"] for n in facts["train"]["negative"])
    assert kinds["hard"] and kinds["random"]


def test_to_fact_tuples_filters_kind_and_heldout():
    split = {"positive": [{"rel": "r", "s": "a", "o": "b", "heldout_concept": True},
                          {"rel": "r", "s": "b", "o": "a", "heldout_concept": False}],
             "negative": [{"rel": "r", "s": "a", "o": "a2", "kind": "hard", "heldout_concept": True},
                          {"rel": "r", "s": "b", "o": "a2", "kind": "random", "heldout_concept": False}]}
    ids = {"a": 0, "b": 1, "a2": 2}.get
    assert len(rg.to_fact_tuples(split, ids, negative_kind="hard")) == 3
    assert rg.to_fact_tuples(split, ids, heldout=False) == [("r", 1, 0, 1.0, 1.0),
                                                            ("r", 1, 2, 0.0, rg.NEG_WEIGHT)]


def test_auc_and_bootstrap_intervals():
    assert _auc([1, 2, 3], [0, 0.5]) == 1.0
    assert _auc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, 300), rng.normal(0, 1, 300)
    auc = _auc(pos, neg)
    lo, hi = _auc_ci(pos, neg, n=300)
    assert lo < auc < hi and 0.65 < lo and hi < 0.85
    lo, hi = _mean_ci([0.2, 0.4, 0.6, 0.8], n=300)
    assert lo <= 0.5 <= hi
    assert _auc_ci([1], [0], n=100) is None


def test_negative_kinds():
    assert rg.negative_kind_of({"kind": "hard", "hard_source": "hard"}) == "sibling"
    assert rg.negative_kind_of({"kind": "hard", "hard_source": "hard_fallback"}) == "role"
    assert rg.negative_kind_of({"kind": "random"}) == "random"
    split = {"positive": [], "negative": [
        {"rel": "r", "s": "a", "o": "b", "kind": "hard", "hard_source": "hard"},
        {"rel": "r", "s": "a", "o": "c", "kind": "hard", "hard_source": "hard_fallback"},
        {"rel": "r", "s": "b", "o": "c", "kind": "random"}]}
    ids = {"a": 0, "b": 1, "c": 2}.get
    assert len(rg.to_fact_tuples(split, ids, negative_kind="sibling")) == 1
    assert len(rg.to_fact_tuples(split, ids, negative_kind="role")) == 1
    assert len(rg.to_fact_tuples(split, ids, negative_kind="hard")) == 2
    assert len(rg.to_fact_tuples(split, ids, negative_kind="random")) == 1
