import numpy as np

from scripts import predicate_ranking as pr


def test_filtered_rank_ignores_other_gold_relations_and_counts_ties_half():
    # one pair, gold {0, 1}; relation 2 ties with gold 1
    scores = np.array([[3.0, 1.0, 1.0, 0.0]])
    rk, pi, gj = pr.ranks(scores, [("a", "b", frozenset({0, 1}))])
    assert gj.tolist() == [0, 1]
    assert rk.tolist() == [1.0, 1.5]  # gold 0 is not counted above gold 1
    assert pi.tolist() == [0, 0]


def test_metric_matrix_matches_hand_values_and_bootstrap_weights():
    rk = np.array([1.0, 2.0, 10.0])
    gj = np.array([0, 0, 1])
    m = pr.metrics(rk, gj, head={0})
    assert np.isclose(m["MRR"], (1 + 0.5 + 0.1) / 3)
    assert np.isclose(m["R@1"], 1 / 3) and np.isclose(m["R@5"], 2 / 3)
    assert np.isclose(m["mR@5"], (1.0 + 0.0) / 2)  # predicate 0: 2/2, predicate 1: 0/1
    assert np.isclose(m["tail MRR"], 0.1)
    # weights: query 0 twice, query 2 dropped -> only predicate 0 present
    w = pr.metric_matrix(rk, gj, {0}, np.array([[2.0, 1.0, 0.0]]))[0]
    assert np.isclose(w[0], (2 * 1 + 0.5) / 3) and np.isclose(w[4], 1.0)


def test_prior_backs_off_to_relation_frequency_for_unseen_concepts():
    idx = {"on": 0, "ride": 1}
    train = [{"rel": "on", "s": "cup", "o": "table"}] * 3 + [{"rel": "ride", "s": "man", "o": "horse"}]
    p = pr.Prior(train, idx)
    seen = p.score([("man", "horse", frozenset())])[0]
    assert seen[1] > seen[0]  # man/horse were only seen with ride
    unseen = p.score([("zebra", "lamp", frozenset())])[0]
    assert np.allclose(unseen, np.log(p.p))  # p(r|s) = p(r|o) = P(r)
    assert unseen[0] > unseen[1]


def test_split_facts_concept_mode_keeps_heldout_triples_out_of_prior_and_tuning():
    f = lambda h: {"rel": "on", "s": "a", "o": "b", "heldout_concept": h}
    facts = {s: {"positive": [f(True), f(False)], "negative": []} for s in ("train", "val", "test")}
    train, tune, ev = pr.split_facts(facts, concepts=True)
    assert all(not t["heldout_concept"] for t in train + tune)
    assert len(ev) == 3 and all(t["heldout_concept"] for t in ev)
    train, tune, ev = pr.split_facts(facts, concepts=False)
    assert len(train) == len(tune) == len(ev) == 2


def test_tune_picks_the_weight_that_ranks_the_gold_relation_first():
    pairs = [("a", "b", frozenset({1}))]
    base = np.array([[1.0, 0.0]])
    dr = np.array([[0.0, 2.0]])
    a, b = pr.tune(base, pairs, None, dr, alphas=(0.0, 1.0))
    assert (a, b) == (1.0, 0.0)
