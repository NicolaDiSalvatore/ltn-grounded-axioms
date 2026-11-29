"""Tests for Visual Genome relational grounding (item 4) in steps 11-12."""
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src import relational_grounding as rg
from scripts.train_ltn import KGLTNModel, entity_id
from scripts.evaluate import domain_range_instance_scores


def _counts():
    c = Counter()
    for i in range(40):
        c[("carry", f"man{i % 5}", f"bag{i % 7}")] += 3
    c[("carry", "man0", "rare")] = 1          # below min_count
    c[("fly", "bird", "sky")] = 5             # predicate not in the axioms
    c[("carry", "ghost", "bag0")] = 4         # subject without an embedding
    return c


def test_synset_mapping_and_counting():
    objs = pd.DataFrame({"synsets": [["man.n.01"], ["bag.n.04"]],
                         "concept": ["/c/en/man", "/c/en/bag/n"]})
    m = rg.synset_concept_map(objs)
    rels = pd.DataFrame({"concept": ["/c/en/carry", "/c/en/carry", "/c/en/carry"],
                         "subject_synsets": [["man.n.01"], ["man.n.01"], ["unknown.n.01"]],
                         "object_synsets": [["bag.n.04"], ["bag.n.04"], ["bag.n.04"]]})
    assert rg.count_vg_triples(rels, m) == Counter({("carry", "man", "bag"): 2})


def test_build_relational_facts_filters_and_splits():
    ents = {f"man{i}" for i in range(5)} | {f"bag{i}" for i in range(7)} | {"rare", "bird", "sky"}
    facts = rg.build_relational_facts(_counts(), ["carry"], ents, min_count=2, seed=0)
    pos = {(f["rel"], f["s"], f["o"]) for split in ("train", "val", "test")
           for f in facts[split]["positive"]}
    assert ("carry", "man0", "rare") not in pos       # too rare
    assert not any(t[0] == "fly" for t in pos)         # predicate not in axioms
    assert not any(t[1] == "ghost" for t in pos)       # no embedding
    # splits are disjoint and cover every kept triple
    sets = [{(f["s"], f["o"]) for f in facts[s]["positive"]} for s in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, sets)) == facts["meta"]["n_kept_triples"] == len(pos)
    assert facts["test"]["positive"] and facts["val"]["positive"]


def test_negatives_are_never_observed_and_cover_both_sides():
    ents = {f"man{i}" for i in range(5)} | {f"bag{i}" for i in range(7)}
    counts = _counts()
    facts = rg.build_relational_facts(counts, ["carry"], ents, seed=1)
    negs = [n for s in ("train", "val", "test") for n in facts[s]["negative"]]
    assert negs
    assert all((n["rel"], n["s"], n["o"]) not in counts for n in negs)
    assert {n["corruption"] for n in negs} == {"subject", "object"}


def test_to_fact_tuples():
    split = {"positive": [{"rel": "carry", "s": "a", "o": "b"}, {"rel": "carry", "s": "a", "o": "zz"}],
             "negative": [{"rel": "carry", "s": "b", "o": "a"}]}
    ids = {"a": 0, "b": 1}
    with_neg = rg.to_fact_tuples(split, ids.get)
    assert with_neg == [("carry", 0, 1, 1.0, 1.0), ("carry", 1, 0, 0.0, rg.NEG_WEIGHT)]
    assert rg.to_fact_tuples(split, ids.get, include_negative=False) == [("carry", 0, 1, 1.0, 1.0)]


def _model(backend="native"):
    torch.manual_seed(0)
    m = KGLTNModel(4, ["container", "person"], ["carry"], hidden=8, backend=backend)
    m.load_embeddings(np.eye(4, dtype=np.float32), {"/c/en/man": 0, "/c/en/bag": 1,
                                                     "/c/en/sky": 2, "/c/en/car": 3})
    return m


def test_relation_facts_train_the_binary_predicate():
    m = _model()
    facts = [("carry", 0, 1, 1.0, 1.0), ("carry", 0, 2, 0.0, 0.5), ("carry", 3, 1, 0.0, 0.5)]
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    m.train()
    for _ in range(200):
        opt.zero_grad()
        (1 - m.relation_fact_satisfaction(facts)).backward()
        opt.step()
    m.eval()
    truths, keep = m.relation_truths(facts)
    assert keep.all()
    assert truths[0] > 0.8 and truths[1] < 0.2 and truths[2] < 0.2


def test_forward_combines_relational_facts_and_pairs():
    for backend in ("native", "ltntorch"):
        m = _model(backend)
        ax = {"axiom_id": "a", "relation_type": "PositiveRange", "subject": "carry",
              "object": "container", "objects": ["container"], "arity": 2}
        batch = m.entity_embeddings(torch.arange(4))
        pairs = {"carry": (m.entity_embeddings(torch.tensor([0])), m.entity_embeddings(torch.tensor([1])))}
        out = m(batch, [ax], facts=None, rel_facts=[("carry", 0, 1, 1.0, 1.0)], pairs=pairs)
        assert out["relation_fact_satisfaction"] is not None
        assert 0.0 <= float(out["loss"].detach()) <= 1.0
        out2 = m(batch, [ax])
        assert out2["relation_fact_satisfaction"] is None


def test_domain_range_instance_scores():
    m = _model()
    axioms = [{"axiom_id": "d", "relation_type": "PositiveDomain", "subject": "carry",
               "objects": ["person"], "arity": 2},
              {"axiom_id": "r", "relation_type": "PositiveRange", "subject": "carry",
               "objects": ["container"], "arity": 2}]
    e2i = {"/c/en/man": 0, "/c/en/bag": 1}
    out = domain_range_instance_scores(m, [{"rel": "carry", "s": "man", "o": "bag"},
                                           {"rel": "carry", "s": "man", "o": "nothing"}],
                                       axioms, e2i)
    assert len(out["PositiveDomain"]) == 1 and len(out["PositiveRange"]) == 1
    assert len(out["implication"]) == 2
    assert all(0.0 <= v <= 1.0 for v in out["implication"])
