"""F1: hypernyms from the WordNet path of each concept's aligned synset."""
import sqlite3

import pandas as pd
import pytest

pytest.importorskip("nltk")
from nltk.corpus import wordnet as wn  # noqa: E402

try:
    wn.synset("dog.n.01")
except LookupError:  # pragma: no cover - corpus not downloaded
    pytest.skip("WordNet corpus not installed", allow_module_level=True)

from src.hierarchies_generation import (  # noqa: E402
    concept_synset_map,
    find_hierarchical_concepts_batch,
    pick_synset,
    wordnet_hierarchy,
    wordnet_hypernym_uris,
)


@pytest.fixture
def empty_db(tmp_path):
    path = tmp_path / "assertions.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE conceptnet (start TEXT, relation TEXT, end TEXT)")
    conn.execute("INSERT INTO conceptnet VALUES ('/c/en/blue', '/r/IsA', '/c/en/color')")
    conn.commit()
    conn.close()
    return path


class TestPickSynset:
    def test_prefers_synset_with_concept_as_lemma(self):
        s = pick_synset("/c/en/glasses", ["man.n.01", "spectacles.n.01"])
        assert s.name() == "spectacles.n.01"

    def test_sole_synset_kept_when_word_differs(self):
        assert pick_synset("/c/en/table", ["mesa.n.01"]).name() == "mesa.n.01"

    def test_ambiguous_unrelated_synsets_rejected(self):
        assert pick_synset("/c/en/man", ["horse.n.01", "cow.n.01"]) is None

    def test_bad_names_ignored(self):
        assert pick_synset("/c/en/dog", ["not_a_synset", "dog.n.01"]).name() == "dog.n.01"


class TestWordnetHierarchy:
    def test_follows_the_aligned_sense(self):
        hyper, _ = wordnet_hierarchy("hat.n.01", 4)
        assert hyper[0] == "/c/en/headdress"  # nearest first
        assert "/c/en/clothing" in hyper

    def test_reaches_person_but_skips_abstract_nodes(self):
        hyper, _ = wordnet_hierarchy("man.n.01", 4)
        assert "/c/en/person" in hyper
        for top in ("/c/en/entity", "/c/en/physical_entity", "/c/en/object", "/c/en/whole"):
            assert top not in hyper

    def test_hyponyms_are_direct(self):
        _, hypo = wordnet_hierarchy("dog.n.01", 4)
        assert "/c/en/puppy" in hypo
        assert "/c/en/dog" not in hypo

    def test_depth_limit(self):
        assert len(wordnet_hierarchy("dog.n.01", 1)[0]) <= 2


class TestBatch:
    def test_wordnet_with_conceptnet_fallback(self, empty_db):
        objects = pd.DataFrame({"concept": ["/c/en/hat", "/c/en/blue"],
                                "synsets": [["hat.n.01"], ["blue.s.01"]],
                                "Frequency": [10, 5]})
        m = concept_synset_map(objects)
        out = find_hierarchical_concepts_batch(objects[["concept"]].copy(), db_path=empty_db,
                                               max_depth=4, pos="n", synset_map=m,
                                               filter_mode="none")
        rows = dict(zip(out["concept"], zip(out["Hypernyms"], out["Hierarchy_source"])))
        assert rows["/c/en/hat"][1] == "wordnet"
        assert "/c/en/clothing" in rows["/c/en/hat"][0]
        # adjectives have no WordNet hypernyms -> ConceptNet edge is used
        assert rows["/c/en/blue"] == (["/c/en/color"], "conceptnet")
        assert "/c/en/clothing" in wordnet_hypernym_uris(out)
        assert "/c/en/color" not in wordnet_hypernym_uris(out)

    def test_conceptnet_source_restores_old_behaviour(self, empty_db):
        df = pd.DataFrame({"concept": ["/c/en/hat"]})
        out = find_hierarchical_concepts_batch(df, db_path=empty_db, max_depth=4, pos="n",
                                               synset_map={"/c/en/hat": "hat.n.01"},
                                               source="conceptnet")
        assert out["Hypernyms"].iloc[0] == []
        assert "Hierarchy_source" not in out.columns

    def test_objects_win_over_attributes(self):
        objects = pd.DataFrame({"concept": ["/c/en/orange"], "synsets": [["orange.n.01"]],
                                "Frequency": [1]})
        attributes = pd.DataFrame({"concept": ["/c/en/orange"], "synsets": [["orange.s.01"]],
                                   "Frequency": [100]})
        assert concept_synset_map(objects, attributes)["/c/en/orange"] == "orange.n.01"
