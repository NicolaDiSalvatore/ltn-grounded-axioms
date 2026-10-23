from src.axiom_cleaning import (
    clean_name,
    curate_demo_axioms,
    is_clean_isa_object,
    is_clean_synonym,
)


def _ax(rel, subj, obj, aid="a1"):
    return {
        "axiom_id": aid,
        "relation_type": rel,
        "subject": subj,
        "object": obj,
        "confidence": 0.85,
    }


class TestCleanName:
    def test_strips_c_en_prefix(self):
        assert clean_name("/c/en/building") == "building"

    def test_last_segment_of_deep_uri(self):
        assert clean_name("/c/en/norwegian_forest_cat") == "norwegian_forest_cat"

    def test_strips_wordnet_pos_tag(self):
        assert clean_name("/c/en/band/n") == "band"
        assert clean_name("/c/en/naturally_occurring_tangible_substance/n") == "naturally_occurring_tangible_substance"

    def test_empty_and_none(self):
        assert clean_name("") == ""
        assert clean_name(None) == ""


class TestIsCleanIsaObject:
    def test_simple_class_kept(self):
        assert is_clean_isa_object("house")
        assert is_clean_isa_object("condominium")

    def test_relation_phrase_rejected(self):
        assert not is_clean_isa_object("where_sex_happens")
        assert not is_clean_isa_object("where_king_stays")
        assert not is_clean_isa_object("good_investment")
        assert not is_clean_isa_object("very_large_house")

    def test_too_many_words_rejected(self):
        assert not is_clean_isa_object("naturally_occurring_tangible_substance")

    def test_numeric_rejected(self):
        assert not is_clean_isa_object("2")


class TestIsCleanSynonym:
    def test_tautology_rejected(self):
        assert not is_clean_synonym("phone", "phone")

    def test_direction_state_token_rejected(self):
        assert not is_clean_synonym("phone", "phone_up")
        assert not is_clean_synonym("phone_down", "phone")

    def test_real_synonym_kept(self):
        assert is_clean_synonym("dog", "canine")
        assert is_clean_synonym("spectacles", "pair_of_glasses")


class TestCurateDemoAxioms:
    def test_strips_uri_prefixes(self):
        axioms = [_ax("IsA", "/c/en/building", "/c/en/house")]
        out = curate_demo_axioms(axioms)
        assert out[0]["subject"] == "building"
        assert out[0]["object"] == "house"

    def test_drops_negative_relations(self):
        axioms = [_ax("Disjoint", "cat", "dog"), _ax("IsA", "dog", "animal", "a2")]
        out = curate_demo_axioms(axioms)
        assert len(out) == 1
        assert out[0]["relation_type"] == "IsA"

    def test_drops_tautologies(self):
        axioms = [_ax("IsA", "dog", "dog")]
        assert curate_demo_axioms(axioms) == []

    def test_drops_lost_pos_tag_labels(self):
        # train_ltn._clean keeps only the last URI segment, so the noun-sense
        # label "/c/en/band/n" arrives as bare "n" — no meaning, drop it.
        axioms = [
            _ax("IsA", "building", "n", "a1"),
            _ax("IsA", "building", "house", "a2"),
        ]
        out = curate_demo_axioms(axioms)
        assert [a["object"] for a in out] == ["house"]

    def test_drops_relation_phrase_isa_objects(self):
        axioms = [
            _ax("IsA", "building", "house", "a1"),
            _ax("IsA", "building", "where_sex_happens", "a2"),
        ]
        out = curate_demo_axioms(axioms)
        assert [a["object"] for a in out] == ["house"]

    def test_drops_pseudo_synonyms(self):
        axioms = [
            _ax("Synonym", "phone", "phone_up", "a1"),
            _ax("Synonym", "dog", "canine", "a2"),
        ]
        out = curate_demo_axioms(axioms)
        assert [a["axiom_id"] for a in out] == ["a2"]

    def test_keeps_generic_hypernyms_over_specifics(self):
        # 'house' and 'shelter' are frequent superclasses; 'castle',
        # 'very_large_house', 'where_sex_happens' are rare or relational.
        axioms = [
            _ax("IsA", "building", "castle", "a1"),
            _ax("IsA", "building", "house", "a2"),
            _ax("IsA", "building", "shelter", "a3"),
            _ax("IsA", "building", "very_large_house", "a4"),
            _ax("IsA", "building", "where_sex_happens", "a5"),
            _ax("IsA", "castle", "house", "a6"),
            _ax("IsA", "shelter", "house", "a7"),
            _ax("IsA", "place", "house", "a8"),
            _ax("IsA", "hut", "shelter", "a9"),
            _ax("IsA", "shack", "shelter", "a10"),
        ]
        out = curate_demo_axioms(axioms, max_isa_per_subject=2)
        building_objs = {a["object"] for a in out if a["subject"] == "building"}
        assert building_objs == {"house", "shelter"}
        assert "castle" not in building_objs
        out_objs = {a["object"] for a in out}
        assert "where_sex_happens" not in out_objs
        assert "very_large_house" not in out_objs

    def test_deduplicates_repeated_axioms(self):
        axioms = [
            _ax("IsA", "dog", "animal", "a1"),
            _ax("IsA", "dog", "animal", "a2"),
        ]
        out = curate_demo_axioms(axioms)
        assert len(out) == 1

    def test_empty_input(self):
        assert curate_demo_axioms([]) == []
