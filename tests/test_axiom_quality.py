"""F2: axiom quality filters (src/axiom_quality.py)."""
from collections import Counter

import pandas as pd
import pytest

pytest.importorskip("nltk")
from nltk.corpus import wordnet as wn  # noqa: E402

try:
    wn.synset("dog.n.01")
except LookupError:  # pragma: no cover
    pytest.skip("WordNet corpus not installed", allow_module_level=True)

from src.axiom_quality import (  # noqa: E402
    class_generality,
    domain_range_classes,
    filter_equivalence_axioms,
    restrict_hierarchy,
    specific_classes,
    strict_synonym,
    visual_genome_vocabulary,
    wordnet_antonym_disjointness,
)


class TestSynonyms:
    def test_aligned_sense_lemma_passes(self):
        assert strict_synonym("/c/en/chopper", "/c/en/helicopter", {"/c/en/chopper": "helicopter.n.01"})

    def test_related_but_not_synonymous_fails(self):
        for a, b in [("television", "television_program"), ("male", "human"), ("thin", "weak")]:
            assert not strict_synonym(a, b, {})

    def test_first_sense_used_without_alignment(self):
        assert strict_synonym("taxi", "cab", {})

    def test_filter_axioms(self):
        axioms = ["∀x (chopper(x) ↔ helicopter(x))", "∀x (male(x) ↔ human(x))", "garbage"]
        assert filter_equivalence_axioms(axioms, {}) == ["∀x (chopper(x) ↔ helicopter(x))"]


def test_antonym_disjointness():
    preds = pd.DataFrame({"concept": ["/c/en/above", "/c/en/below", "/c/en/wear"],
                          "synsets": [["above.r.02"], ["below.r.01"], ["wear.v.01"]]})
    out = wordnet_antonym_disjointness(preds)["negative_fol_axioms"].tolist()
    assert out == ["∀x,y (¬/c/en/above(x,y) ∨ ¬/c/en/below(x,y))"]


class TestDomainRange:
    hyp = {"man": ["person", "organism", "artifact_never"], "woman": ["person", "organism"],
           "dog": ["animal", "organism"], "shirt": ["clothing", "artifact"],
           "hat": ["clothing", "artifact"], "car": ["vehicle", "artifact"],
           "table": ["furniture", "artifact"]}

    def generality(self):
        occ = Counter({"man": 30, "woman": 20, "dog": 10, "shirt": 15, "hat": 10, "car": 10,
                       "table": 5})
        return class_generality(occ, self.hyp)

    def test_generality(self):
        g = self.generality()
        assert g["artifact"] == pytest.approx(40 / 100)
        assert g["person"] == pytest.approx(0.5)

    def test_most_specific_covering_class(self):
        g = self.generality()
        got = specific_classes({"shirt": 50, "hat": 40}, self.hyp, g, min_support=10,
                               max_generality=0.3)
        assert got == ["clothing"]  # artifact is too general (0.40)

    def test_too_general_classes_skipped(self):
        g = self.generality()
        got = specific_classes({"man": 60, "woman": 40}, self.hyp, g, min_support=10,
                               max_generality=0.3)
        assert got == ["man", "woman"]  # person (0.5) and organism (0.6) are too general

    def test_no_coherent_domain(self):
        g = self.generality()
        spread = {"man": 10, "dog": 10, "shirt": 10, "car": 10, "table": 10, "hat": 10}
        assert specific_classes(spread, self.hyp, g, min_support=10, max_generality=0.3,
                                max_classes=2, min_coverage=0.6) == []

    def test_min_support(self):
        g = self.generality()
        assert specific_classes({"shirt": 5}, self.hyp, g, min_support=20) == []

    def test_from_relationships(self):
        # "near"/"by" rows (each below the minimum support) dilute clothing's
        # generality so that it is not "true of most entities".
        rel = pd.DataFrame({
            "concept": ["wear"] * 30 + ["near"] * 19 + ["by"] * 19,
            "subject_concept": ["man"] * 20 + ["woman"] * 10 + ["car"] * 19 + ["dog"] * 19,
            "object_concept": ["shirt"] * 15 + ["hat"] * 15 + ["table"] * 19 + ["car"] * 19})
        out, _ = domain_range_classes(rel, self.hyp)
        assert out["wear"][1] == ["clothing"]
        assert out["near"] == ([], [])  # below the default minimum support


def test_restrict_hierarchy():
    hierarchies = pd.DataFrame({"concept": ["/c/en/dog"], "Hypernyms": [["/c/en/animal"]]})
    general = pd.DataFrame({
        "concept": ["/c/en/animal", "/c/en/calan_sr", "/c/en/animal/n"],
        "Hypernyms": [["/c/en/organism", "/c/en/dog", "/c/en/nice_friend"], ["/c/en/drug"],
                      ["/c/en/dog"]]})
    vocab = visual_genome_vocabulary(hierarchies) | {"/c/en/organism", "/c/en/nice_friend",
                                                     "/c/en/animal/n"}
    out = restrict_hierarchy(general, vocab)
    assert out["concept"].tolist() == ["/c/en/animal"]  # calan_sr and animal/n dropped
    # dog is not a WordNet ancestor of animal, nice_friend is not a WordNet word
    assert out["Hypernyms"].tolist() == [["/c/en/organism"]]


def test_binary_equivalence_filter():
    axioms = ["∀x ∀y (ahead(x, y) ↔ above(x, y))", "∀x ∀y (hold(x, y) ↔ take_hold(x, y))"]
    assert filter_equivalence_axioms(axioms, {"/c/en/hold": "hold.v.02"}) == [axioms[1]]
