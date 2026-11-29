import pytest
from src.flattening import flatten_relationships


def test_flatten_relationships_keeps_image_id():
    """Step 9's per-image statistics group by image_id, so step 1 must keep it."""
    data = [
        {"image_id": 7, "relationships": [
            {"relationship_id": 1, "predicate": "on", "synsets": ["along.r.01"],
             "object": {"object_id": 10, "name": "table"},
             "subject": {"object_id": 11, "names": ["cup"]}},
        ]},
        {"image_id": 8, "relationships": [
            {"relationship_id": 2, "predicate": "has",
             "object": {"object_id": 12, "name": "wheel"},
             "subject": {"object_id": 13, "name": "car"}},
        ]},
        {"image_id": 9, "relationships": []},
    ]
    df = flatten_relationships(data)
    assert list(df["image_id"]) == [7, 8]
    assert list(df["relationship_id"]) == [1, 2]
    assert list(df["subject_name"]) == ["cup", "car"]


# ── F8: predicate synset remap ──────────────────────────────────────────────
import pandas as pd  # noqa: E402

from src.flattening import normalize_predicate, remap_predicate_synsets, remap_synsets  # noqa: E402


class TestPredicateRemap:
    def test_normalize(self):
        assert normalize_predicate("  On Top  Of a ") == "on top of"
        assert normalize_predicate(None) == ""

    def test_table_overrides_vg_synset(self):
        assert remap_synsets("on", ["along.r.01"]) == ["on.r.02"]
        assert remap_synsets("ON TOP OF", ["be.v.01"]) == ["on.r.02"]
        assert remap_synsets("riding", ["depend_on.v.01"]) == ["ride.v.02"]
        assert remap_synsets("in front of", ["in.r.01"]) == ["ahead.r.01"]

    def test_table_fills_missing_synset(self):
        assert remap_synsets("beside", []) == ["next.r.01"]
        assert remap_synsets("near", None) == ["near.r.01"]

    def test_synset_fixes_for_other_predicates(self):
        assert remap_synsets("sitting on top of", ["along.r.01"]) == ["on.r.02"]
        assert remap_synsets("walking along", ["along.r.01"]) == ["along.r.01"]
        assert remap_synsets("rides on", ["depend_on.v.01"]) == ["ride.v.02"]
        # keyword required: no match keeps VG's synset
        assert remap_synsets("depends on", ["depend_on.v.01"]) == ["depend_on.v.01"]

    def test_correct_synsets_untouched(self):
        assert remap_synsets("wearing", ["wear.v.01"]) == ["wear.v.01"]
        assert remap_synsets("of", []) == []

    def test_dataframe_keeps_originals(self):
        df = pd.DataFrame({"predicate": ["on", "wearing", "riding"],
                           "synsets": [["along.r.01"], ["wear.v.01"], ["depend_on.v.01"]]})
        out, changed = remap_predicate_synsets(df, enabled=True)
        assert changed == 2
        assert out["synsets"].tolist() == [["on.r.02"], ["wear.v.01"], ["ride.v.02"]]
        assert out["vg_synsets"].tolist() == df["synsets"].tolist()
        assert "vg_synsets" not in df.columns  # input not modified

    def test_disabled(self):
        df = pd.DataFrame({"predicate": ["on"], "synsets": [["along.r.01"]]})
        out, changed = remap_predicate_synsets(df, enabled=False)
        assert changed == 0 and out["synsets"].tolist() == [["along.r.01"]]

    def test_every_target_synset_exists(self):
        wn = pytest.importorskip("nltk.corpus").wordnet
        from src.flattening import PREDICATE_SYNSETS, SYNSET_FIXES

        for name in set(PREDICATE_SYNSETS.values()) | {n for v in SYNSET_FIXES.values() for _, n in v}:
            wn.synset(name)
