"""Tests for the ConceptNet quality filters (item 2) and sibling disjointness (item 3)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.kg_filters import clean_concept_uri, clean_concept_list, head_term, keep_isa_edge
from src.fol_axioms import generate_sibling_disjoint_axioms


def test_clean_concept_uri():
    assert clean_concept_uri("/c/en/dog/n") == "/c/en/dog"
    assert clean_concept_uri("/c/en/need/v/wikt/en_2") == "/c/en/need"
    assert clean_concept_uri("/c/en") is None
    assert clean_concept_uri("/c/en/ain�t") is None
    assert clean_concept_uri("/c/en/123") is None
    assert clean_concept_uri("/c/fr/chat") is None
    assert clean_concept_list(["/c/en/dog/n", "/c/en/dog", "/c/en"]) == ["/c/en/dog"]


def test_head_term():
    assert head_term("architectural_structure") == "structure"
    assert head_term("group_of_tangible_things") == "group"
    assert head_term("dog") == "dog"


@pytest.mark.parametrize("child,parent,pos,expected", [
    ("puppy", "dog", "n", True),
    ("car", "vehicle", "n", True),
    ("arch", "architectural_structure", "n", True),     # head noun confirmed
    ("dog", "nice_friend", "n", False),                 # crowd-sourced joke
    ("prime_minister", "thief", "n", False),            # opinion
    ("sky", "blue_sometimes", "n", False),              # not a noun
    ("fact", "4_letter_word", "n", False),              # digits
    ("dress", "place", "n", False),                     # only via the verb sense
])
def test_keep_isa_edge(child, parent, pos, expected):
    assert keep_isa_edge(f"/c/en/{child}", f"/c/en/{parent}", mode="wordnet", pos=pos) is expected


def test_keep_isa_edge_none_mode_keeps_everything():
    assert keep_isa_edge("/c/en/dog", "/c/en/nice_friend", mode="none")


def _db(tmp_path, edges):
    db = tmp_path / "a.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE conceptnet (start TEXT, end TEXT, relation TEXT, metadata TEXT)")
    conn.executemany("INSERT INTO conceptnet VALUES (?, ?, ?, '{}')", edges)
    conn.commit()
    conn.close()
    return db


def test_sibling_disjointness(tmp_path):
    names = ["cat", "dog", "pet", "horse", "car", "bicycle", "animal", "vehicle"]
    rng = np.random.default_rng(0)
    emb = {f"/c/en/{n}": rng.standard_normal(16) for n in names}
    df = pd.DataFrame({
        "concept": [f"/c/en/{n}" for n in ["cat", "dog", "pet", "horse", "car", "bicycle"]],
        "Hypernyms": [["/c/en/animal"], ["/c/en/animal"], ["/c/en/animal"],
                      ["/c/en/animal"], ["/c/en/vehicle"], ["/c/en/vehicle/n"]],
    })
    # dog and pet overlap: ConceptNet links them, so they must not be disjoint.
    db = _db(tmp_path, [("/c/en/dog/n", "/c/en/pet", "/r/IsA")])
    out = generate_sibling_disjoint_axioms(df, emb, max_similarity=0.99, db_path=db)
    axioms = set(out["unique_axioms"])
    assert "∀x (¬/c/en/cat(x) ∨ ¬/c/en/dog(x))" in axioms
    assert "∀x (¬/c/en/bicycle(x) ∨ ¬/c/en/car(x))" in axioms
    assert not any("/c/en/dog(x)" in a and "/c/en/pet(x)" in a for a in axioms)
    # never across parents (cat / car share no parent)
    assert not any("/c/en/cat(x)" in a and "/c/en/car(x)" in a for a in axioms)


def test_sibling_disjointness_cap_and_similarity(tmp_path):
    emb = {"/c/en/cat": np.array([1.0, 0.0]), "/c/en/dog": np.array([1.0, 0.01]),
           "/c/en/horse": np.array([0.0, 1.0]), "/c/en/animal": np.array([1.0, 1.0])}
    df = pd.DataFrame({"concept": ["/c/en/cat", "/c/en/dog", "/c/en/horse"],
                       "Hypernyms": [["/c/en/animal"]] * 3})
    db = _db(tmp_path, [])
    out = generate_sibling_disjoint_axioms(df, emb, max_similarity=0.9, db_path=db)
    # cat and dog embed almost identically -> treated as near-synonyms, skipped
    assert not any("/c/en/cat(x)" in a and "/c/en/dog(x)" in a for a in out["unique_axioms"])
    capped = generate_sibling_disjoint_axioms(df, emb, max_similarity=0.9, db_path=db, max_axioms=1)
    assert len(capped) == 1


def test_sibling_disjointness_skips_person_roles(tmp_path):
    rng = np.random.default_rng(1)
    emb = {f"/c/en/{n}": rng.standard_normal(16) for n in ["pedestrian", "student", "person"]}
    df = pd.DataFrame({"concept": ["/c/en/pedestrian", "/c/en/student"],
                       "Hypernyms": [["/c/en/person"], ["/c/en/person"]]})
    out = generate_sibling_disjoint_axioms(df, emb, max_similarity=0.99, db_path=_db(tmp_path, []))
    assert len(out) == 0
