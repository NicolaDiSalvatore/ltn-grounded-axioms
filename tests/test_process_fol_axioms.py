from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import pytest

from src.fol_axioms import (
    get_concept_name,
    generate_equivalence_fol_axioms_for_predicates,
    generate_equivalence_fol_axioms_for_objects_and_attributes,
    generate_negative_axioms_with_objects_and_attributes,
    generate_negative_axioms_with_predicates_antonyms,
    generate_negative_axioms_with_predicates,
    generate_hypernyms_fol_axioms,
    generate_positive_domain_fol_axioms,
    generate_positive_range_fol_axioms,
    generate_negative_domain_fol_axioms,
    generate_negative_range_fol_axioms,
    _generate_domain_range_fol_axioms,
    generate_hypernyms_fol_axioms_extended,
    check_negative_fol_axioms_for_predicates,
    check_equivalence_fol_axioms_for_predicates,
)


# ===========================================================================
# get_concept_name
# ===========================================================================


class TestGetConceptName:
    def test_uri(self):
        assert get_concept_name("/c/en/dog") == "dog"

    def test_short_name(self):
        assert get_concept_name("dog") == "dog"

    def test_multi_part(self):
        assert get_concept_name("/c/en/domestic_dog") == "domestic_dog"

    def test_empty_string(self):
        assert get_concept_name("") == ""


# ===========================================================================
# generate_equivalence_fol_axioms_for_predicates
# ===========================================================================


class TestGenerateEquivalenceFOLAxiomsForPredicates:
    def test_basic_equivalence(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/run", "/c/en/sit"],
            "extended_synonyms": [["/c/en/sit"], ["/c/en/run"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict, threshold=0.0)
        assert len(result) == 1
        assert "run(x, y) ↔ sit(x, y)" in result[0] or "sit(x, y) ↔ run(x, y)" in result[0]

    def test_below_threshold(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/table"],
            "extended_synonyms": [["/c/en/table"], ["/c/en/dog"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict, threshold=0.99)
        assert len(result) == 0

    def test_synonym_not_in_concept_column(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [["/c/en/cat"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict)
        assert len(result) == 0

    def test_concept_not_in_embeddings(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/unknown"],
            "extended_synonyms": [["/c/en/dog"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict)
        assert len(result) == 0

    def test_no_duplicates(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "extended_synonyms": [["/c/en/cat"], ["/c/en/dog"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict, threshold=0.0)
        assert len(result) == 1

    def test_empty_synonyms(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [[]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict)
        assert result == []

    def test_self_synonym_ignored(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [["/c/en/dog"]],
        })
        result = generate_equivalence_fol_axioms_for_predicates(df, embeddings_dict)
        assert result == []


# ===========================================================================
# generate_equivalence_fol_axioms_for_objects_and_attributes
# ===========================================================================


class TestGenerateEquivalenceFOLAxiomsForObjectsAndAttributes:
    def test_basic_equivalence(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/canis_familiaris"],
            "extended_synonyms": [["/c/en/canis_familiaris"], ["/c/en/dog"]],
            "Hypernyms": [["/c/en/object"], ["/c/en/object"]],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.0
        )
        assert len(result) == 1

    def test_synonym_in_hypernyms_excluded(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [["/c/en/object"]],
            "Hypernyms": [["/c/en/object"]],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(df, embeddings_dict)
        assert result == []

    def test_below_threshold(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [["/c/en/table"]],
            "Hypernyms": [[]],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.99
        )
        assert result == []

    def test_concept_not_in_embeddings(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/missing"],
            "extended_synonyms": [["/c/en/dog"]],
            "Hypernyms": [[]],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.0
        )
        assert result == []

    def test_no_duplicates(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/domestic_dog"],
            "extended_synonyms": [["/c/en/domestic_dog"], ["/c/en/dog"]],
            "Hypernyms": [[], []],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.0
        )
        assert len(result) == 1

    def test_synonym_not_in_concept_column(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "extended_synonyms": [["/c/en/chair"]],
            "Hypernyms": [[]],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.0
        )
        assert result == []

    def test_axiom_format_unary(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/domestic_dog"],
            "extended_synonyms": [["/c/en/domestic_dog"], ["/c/en/dog"]],
            "Hypernyms": [[], []],
        })
        result = generate_equivalence_fol_axioms_for_objects_and_attributes(
            df, embeddings_dict, threshold=0.0
        )
        assert "∀x (dog(x) ↔ domestic_dog(x))" in result
        assert "∀x (domestic_dog(x) ↔ dog(x))" not in result


# ===========================================================================
# generate_negative_axioms_with_objects_and_attributes
# ===========================================================================


class TestGenerateNegativeAxiomsWithObjectsAndAttributes:
    def test_basic(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/table"],
            "Hypernyms": [["/c/en/object"], ["/c/en/object"]],
        })
        result = generate_negative_axioms_with_objects_and_attributes(
            df, embeddings_dict, similarity_threshold=1.0, batch_size=1000
        )
        assert len(result) == 1
        axiom = result["unique_axioms"].iloc[0]
        assert "¬/c/en/dog(x) ∨ ¬/c/en/table(x)" in axiom

    def test_high_similarity_no_axiom(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/domestic_dog"],
            "Hypernyms": [["/c/en/object"], ["/c/en/object"]],
        })
        result = generate_negative_axioms_with_objects_and_attributes(
            df, embeddings_dict, similarity_threshold=-1.0, batch_size=1000
        )
        assert len(result) == 0

    def test_all_nan_hypernyms(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "Hypernyms": [None, None],
        })
        result = generate_negative_axioms_with_objects_and_attributes(
            df, embeddings_dict, similarity_threshold=1.0, batch_size=1000
        )
        assert len(result) == 1

    def test_hypernym_blocks_axiom(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/object"],
            "Hypernyms": [["/c/en/object"], []],
        })
        result = generate_negative_axioms_with_objects_and_attributes(
            df, embeddings_dict, similarity_threshold=1.0, batch_size=1000
        )
        assert len(result) == 0

    def test_no_concepts_with_embeddings(self):
        df = pd.DataFrame({
            "concept": ["/c/en/missing"],
            "Hypernyms": [[]],
        })
        empty_emb = {}
        result = generate_negative_axioms_with_objects_and_attributes(
            df, empty_emb, similarity_threshold=1.0, batch_size=1000
        )
        assert len(result) == 0
        assert "unique_axioms" in result.columns


# ===========================================================================
# generate_negative_axioms_with_predicates_antonyms
# ===========================================================================


class TestGenerateNegativeAxiomsWithPredicatesAntonyms:
    def test_basic(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/run", "/c/en/sit"],
            "extended_antonyms": [["/c/en/sit"], ["/c/en/run"]],
        })
        result = generate_negative_axioms_with_predicates_antonyms(
            df, embeddings_dict, similarity_threshold=1.0
        )
        assert len(result) == 1
        axiom = result["negative_fol_axioms"].iloc[0]
        assert "¬/c/en/run(x,y) ∨ ¬/c/en/sit(x,y)" in axiom

    def test_high_similarity_no_axiom(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "extended_antonyms": [["/c/en/cat"], ["/c/en/dog"]],
        })
        result = generate_negative_axioms_with_predicates_antonyms(
            df, embeddings_dict, similarity_threshold=-1.0
        )
        assert len(result) == 0

    def test_no_antonym_relation(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", "/c/en/cat"],
            "extended_antonyms": [[], []],
        })
        result = generate_negative_axioms_with_predicates_antonyms(df, embeddings_dict)
        assert len(result) == 0

    def test_concept_not_in_embeddings(self, embeddings_dict):
        df = pd.DataFrame({
            "concept": ["/c/en/unknown", "/c/en/dog"],
            "extended_antonyms": [["/c/en/dog"], ["/c/en/unknown"]],
        })
        result = generate_negative_axioms_with_predicates_antonyms(
            df, embeddings_dict, similarity_threshold=1.0
        )
        assert len(result) == 0

    def test_empty_dataframe(self, embeddings_dict):
        df = pd.DataFrame({"concept": pd.Series(dtype="object"), "extended_antonyms": pd.Series(dtype="object")})
        result = generate_negative_axioms_with_predicates_antonyms(df, embeddings_dict)
        assert len(result) == 0


# ===========================================================================
# generate_negative_axioms_with_predicates
# ===========================================================================


class TestGenerateNegativeAxiomsWithPredicates:
    def test_basic(self, embeddings_dict):
        df = pd.DataFrame({"concept": ["/c/en/run", "/c/en/sit"]})
        result = generate_negative_axioms_with_predicates(
            df, embeddings_dict, similarity_threshold=1.0
        )
        assert len(result) == 1
        axiom = result["negative_fol_axioms"].iloc[0]
        assert "¬/c/en/run(x,y) ∨ ¬/c/en/sit(x,y)" in axiom

    def test_high_similarity_no_axiom(self, embeddings_dict):
        df = pd.DataFrame({"concept": ["/c/en/dog", "/c/en/domestic_dog"]})
        result = generate_negative_axioms_with_predicates(
            df, embeddings_dict, similarity_threshold=-1.0
        )
        assert len(result) == 0

    def test_concept_not_in_embeddings(self, embeddings_dict):
        df = pd.DataFrame({"concept": ["/c/en/unknown", "/c/en/dog"]})
        result = generate_negative_axioms_with_predicates(
            df, embeddings_dict, similarity_threshold=1.0
        )
        assert len(result) == 0

    def test_single_concept(self, embeddings_dict):
        df = pd.DataFrame({"concept": ["/c/en/dog"]})
        result = generate_negative_axioms_with_predicates(df, embeddings_dict)
        assert len(result) == 0

    def test_empty_dataframe(self, embeddings_dict):
        df = pd.DataFrame({"concept": pd.Series(dtype="object")})
        result = generate_negative_axioms_with_predicates(df, embeddings_dict)
        assert len(result) == 0


# ===========================================================================
# generate_hypernyms_fol_axioms
# ===========================================================================


class TestGenerateHypernymsFOLAxioms:
    def test_basic(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal", "/c/en/mammal"]],
        })
        result = generate_hypernyms_fol_axioms(
            df, admissible_hypernyms=["/c/en/animal", "/c/en/mammal", "/c/en/object"]
        )
        assert len(result) == 1
        assert "/c/en/dog(z) → /c/en/animal(z)" in result["FOL_axioms_list"].iloc[0]
        assert "/c/en/dog(z) → /c/en/mammal(z)" in result["FOL_axioms_list"].iloc[0]

    def test_filters_non_admissible(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal", "/c/en/unknown"]],
        })
        result = generate_hypernyms_fol_axioms(
            df, admissible_hypernyms=["/c/en/animal"]
        )
        assert len(result["FOL_axioms_list"].iloc[0]) == 1

    def test_custom_column_names(self):
        df = pd.DataFrame({
            "my_concept": ["/c/en/dog"],
            "my_hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms(
            df,
            left_side_axioms_column="my_concept",
            right_side_axioms_column="my_hypernyms",
            admissible_hypernyms=["/c/en/animal"],
        )
        assert result["my_concept"].iloc[0] == "/c/en/dog"
        assert result["FOL_axioms_list"].iloc[0] == ["/c/en/dog(z) → /c/en/animal(z)"]

    def test_empty_hypernyms(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [[]],
        })
        result = generate_hypernyms_fol_axioms(
            df, admissible_hypernyms=["/c/en/animal"]
        )
        assert result["FOL_axioms_list"].iloc[0] == []

    def test_empty_admissible(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms(df, admissible_hypernyms=[])
        assert result["FOL_axioms_list"].iloc[0] == []


# ===========================================================================
# _generate_domain_range_fol_axioms (and the 4 public wrappers)
# ===========================================================================


class TestGenerateDomainRangeFOLAxioms:
    def test_positive_domain(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [["/c/en/animal", "/c/en/object"]],
        })
        result = generate_positive_domain_fol_axioms(df, "hyp_col", rhs_predicates_counts=4)
        assert result["axiom"].iloc[0] == "/c/en/see(x, y) → /c/en/animal(x) ∨ /c/en/object(x)"

    def test_positive_range(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [["/c/en/animal"]],
        })
        result = generate_positive_range_fol_axioms(df, "hyp_col")
        assert result["axiom"].iloc[0] == "/c/en/see(x, y) → /c/en/animal(y)"

    def test_negative_domain(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [["/c/en/animal"]],
        })
        result = generate_negative_domain_fol_axioms(df, "hyp_col")
        assert result["axiom"].iloc[0] == "/c/en/see(x, y) → ¬ /c/en/animal(x)"

    def test_negative_range(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [["/c/en/animal"]],
        })
        result = generate_negative_range_fol_axioms(df, "hyp_col")
        assert result["axiom"].iloc[0] == "/c/en/see(x, y) → ¬ /c/en/animal(y)"

    def test_truncates_to_rhs_predicates_counts(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [["/c/en/a", "/c/en/b", "/c/en/c", "/c/en/d", "/c/en/e"]],
        })
        result = generate_positive_domain_fol_axioms(df, "hyp_col", rhs_predicates_counts=2)
        axiom = result["axiom"].iloc[0]
        assert "/c/en/a(x)" in axiom
        assert "/c/en/b(x)" in axiom
        assert "/c/en/c(x)" not in axiom

    def test_handles_string_column(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": ["/c/en/animal, /c/en/object"],
        })
        result = generate_positive_domain_fol_axioms(df, "hyp_col")
        assert "animal(x)" in result["axiom"].iloc[0]
        assert "object(x)" in result["axiom"].iloc[0]

    def test_empty_list_returns_no_axiom(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [[]],
        })
        result = generate_positive_domain_fol_axioms(df, "hyp_col")
        assert not result["has_axiom"].iloc[0]
        assert pd.isna(result["axiom"].iloc[0])

    def test_nan_column_returns_no_axiom(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [None],
        })
        result = generate_positive_domain_fol_axioms(df, "hyp_col")
        assert not result["has_axiom"].iloc[0]
        assert pd.isna(result["axiom"].iloc[0])

    def test_invalid_type_returns_no_axiom(self):
        df = pd.DataFrame({
            "concept": ["/c/en/see"],
            "hyp_col": [42],
        })
        result = _generate_domain_range_fol_axioms(df, "hyp_col", " ∨ ", False, "x")
        assert not result["has_axiom"].iloc[0]
        assert pd.isna(result["axiom"].iloc[0])


# ===========================================================================
# generate_hypernyms_fol_axioms_extended
# ===========================================================================


class TestGenerateHypernymsFOLAxiomsExtended:
    def test_basic(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        axiom_list = [
            "∀x (dog(x) ↔ canine(x))",
            "∀x (cat(x) → feline(x))",
        ]
        result = generate_hypernyms_fol_axioms_extended(
            df, axiom_list, "my_axiom_col", admissible_hypernyms=["/c/en/animal"]
        )
        assert result["FOL_ontological_axioms"].iloc[0] == ["/c/en/dog(z) → /c/en/animal(z)"]
        assert any("dog(x) ↔ canine(x)" in ax for ax in result["my_axiom_col"].iloc[0])
        assert result["matching_my_axiom_col_count"].iloc[0] == 1

    def test_matches_by_hypernym_name(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        axiom_list = [
            "∀x (animal(x) ↔ creature(x))",
        ]
        result = generate_hypernyms_fol_axioms_extended(
            df, axiom_list, "col", admissible_hypernyms=["/c/en/animal"]
        )
        assert any("animal(x) ↔ creature(x)" in ax for ax in result["col"].iloc[0])

    def test_no_matches(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, ["∀x (table(x) → furniture(x))"], "col",
            admissible_hypernyms=["/c/en/animal"]
        )
        assert result["col"].iloc[0] == []

    def test_empty_axiom_list(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, [], "col", admissible_hypernyms=["/c/en/animal"]
        )
        assert result["FOL_ontological_axioms"].iloc[0] == ["/c/en/dog(z) → /c/en/animal(z)"]
        assert result["col"].iloc[0] == []

    def test_admissible_hypernyms_none(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, [], "col", admissible_hypernyms=None
        )
        assert result["FOL_ontological_axioms"].iloc[0] == []

    def test_drops_nan_concept(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog", None],
            "Hypernyms": [["/c/en/animal"], []],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, [], "col", admissible_hypernyms=["/c/en/animal"]
        )
        assert len(result) == 1

    def test_preserves_other_columns(self):
        df = pd.DataFrame({
            "concept": ["/c/en/dog"],
            "Hypernyms": [["/c/en/animal"]],
            "extra": [42],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, [], "col", admissible_hypernyms=["/c/en/animal"]
        )
        assert result["extra"].iloc[0] == 42

    def test_custom_column_names(self):
        df = pd.DataFrame({
            "my_concept": ["/c/en/dog"],
            "my_hypernyms": [["/c/en/animal"]],
        })
        result = generate_hypernyms_fol_axioms_extended(
            df, [], "col", admissible_hypernyms=["/c/en/animal"],
            left_side_axioms_column="my_concept",
            right_side_axioms_column="my_hypernyms",
        )
        assert result["my_concept"].iloc[0] == "/c/en/dog"


# ===========================================================================
# check_negative_fol_axioms_for_predicates
# ===========================================================================


class TestCheckNegativeFOLAxiomsForPredicates:
    def test_basic(self):
        df = pd.DataFrame({"concept": ["/c/en/run", "/c/en/sit"]})
        axiom_list = [
            "∀x,y (¬/c/en/run(x,y) ∨ ¬/c/en/sit(x,y))",
            "∀x,y (¬/c/en/climb(x,y) ∨ ¬/c/en/fly(x,y))",
        ]
        result = check_negative_fol_axioms_for_predicates(
            df, axiom_list, "neg_col"
        )
        assert result["neg_col"].iloc[0] == ["∀x,y (¬/c/en/run(x,y) ∨ ¬/c/en/sit(x,y))"]
        assert result["matching_neg_col_count"].iloc[0] == 1

    def test_no_matches(self):
        df = pd.DataFrame({"concept": ["/c/en/dog"]})
        result = check_negative_fol_axioms_for_predicates(
            df, ["∀x,y (¬cat(x,y) ∨ ¬bird(x,y))"], "neg_col"
        )
        assert result["neg_col"].iloc[0] == []

    def test_preserves_extra_columns(self):
        df = pd.DataFrame({"concept": ["/c/en/run"], "extra": [99]})
        result = check_negative_fol_axioms_for_predicates(
            df, ["∀x,y (¬run(x,y) ∨ ¬sit(x,y))"], "neg_col"
        )
        assert result["extra"].iloc[0] == 99

    def test_drops_nan_concept(self):
        df = pd.DataFrame({"concept": ["/c/en/run", None]})
        result = check_negative_fol_axioms_for_predicates(
            df, ["∀x,y (¬run(x,y) ∨ ¬sit(x,y))"], "neg_col"
        )
        assert len(result) == 1

    def test_empty_axiom_list(self):
        df = pd.DataFrame({"concept": ["/c/en/run"]})
        result = check_negative_fol_axioms_for_predicates(
            df, [], "neg_col"
        )
        assert result["neg_col"].iloc[0] == []


# ===========================================================================
# check_equivalence_fol_axioms_for_predicates
# ===========================================================================


class TestCheckEquivalenceFOLAxiomsForPredicates:
    def test_matches_by_name(self):
        df = pd.DataFrame({"concept": ["/c/en/run"]})
        axiom_list = [
            "∀x ∀y (run(x, y) ↔ sprint(x, y))",
        ]
        result = check_equivalence_fol_axioms_for_predicates(
            df, axiom_list, "eq_col"
        )
        assert result["eq_col"].iloc[0] == axiom_list

    def test_matches_reverse(self):
        df = pd.DataFrame({"concept": ["/c/en/run"]})
        axiom_list = [
            "∀x ∀y (sprint(x, y) ↔ run(x, y))",
        ]
        result = check_equivalence_fol_axioms_for_predicates(
            df, axiom_list, "eq_col"
        )
        assert result["eq_col"].iloc[0] == axiom_list

    def test_no_match(self):
        df = pd.DataFrame({"concept": ["/c/en/dog"]})
        result = check_equivalence_fol_axioms_for_predicates(
            df, ["∀x ∀y (cat(x, y) ↔ feline(x, y))"], "eq_col"
        )
        assert result["eq_col"].iloc[0] == []

    def test_preserves_extra_columns(self):
        df = pd.DataFrame({"concept": ["/c/en/run"], "extra": [42]})
        result = check_equivalence_fol_axioms_for_predicates(
            df, ["∀x ∀y (run(x, y) ↔ sprint(x, y))"], "eq_col"
        )
        assert result["extra"].iloc[0] == 42

    def test_empty_axiom_list(self):
        df = pd.DataFrame({"concept": ["/c/en/run"]})
        result = check_equivalence_fol_axioms_for_predicates(
            df, [], "eq_col"
        )
        assert result["eq_col"].iloc[0] == []


# ===========================================================================
# main — integration test
# ===========================================================================


# The similarity-based negative axioms are the NEGATIVE_AXIOMS=similarity path
# (the default is sibling disjointness, tested in test_kg_filters.py).
@patch.dict("os.environ", {"NEGATIVE_AXIOMS": "similarity"})
@patch("src.concept_embeddings.fol_thresholds")
@patch("scripts.process_fol_axioms.generate_equivalence_fol_axioms_for_predicates")
@patch("scripts.process_fol_axioms.generate_equivalence_fol_axioms_for_objects_and_attributes")
@patch("scripts.process_fol_axioms.generate_negative_axioms_with_objects_and_attributes")
@patch("scripts.process_fol_axioms.generate_negative_axioms_with_predicates_antonyms")
@patch("scripts.process_fol_axioms.generate_negative_axioms_with_predicates")
@patch("scripts.process_fol_axioms.generate_hypernyms_fol_axioms")
@patch("scripts.process_fol_axioms.generate_positive_domain_fol_axioms")
@patch("scripts.process_fol_axioms.generate_positive_range_fol_axioms")
@patch("scripts.process_fol_axioms.generate_negative_domain_fol_axioms")
@patch("scripts.process_fol_axioms.generate_negative_range_fol_axioms")
@patch("scripts.process_fol_axioms.generate_hypernyms_fol_axioms_extended")
@patch("scripts.process_fol_axioms.check_negative_fol_axioms_for_predicates")
@patch("scripts.process_fol_axioms.check_equivalence_fol_axioms_for_predicates")
@patch("scripts.process_fol_axioms.joblib.load")
@patch("scripts.process_fol_axioms.joblib.dump")
@patch("scripts.process_fol_axioms.load_numberbatch")
@patch("src.axiom_quality.STRICT_AXIOMS", False)  # original generation path (F2 off)
def test_main_integration(
    mock_load_numberbatch,
    mock_dump,
    mock_load,
    mock_check_equivalence,
    mock_check_negative,
    mock_gen_hyper_ext,
    mock_gen_neg_range,
    mock_gen_neg_domain,
    mock_gen_pos_range,
    mock_gen_pos_domain,
    mock_gen_hyper_axioms,
    mock_gen_neg_preds,
    mock_gen_neg_ant,
    mock_gen_neg_oa,
    mock_gen_eq_oa,
    mock_gen_eq_preds,
    mock_fol_thresholds,
):
    mock_fol_thresholds.return_value = {
        "equivalence_predicates": 0.81,
        "equivalence_objects_and_attributes": 0.93,
        "negative_objects_and_attributes": 0.41,
        "negative_predicates": 0.42,
    }
    dummy_oa_hier = pd.DataFrame({
        "concept": ["/c/en/dog"],
        "Hypernyms": [["/c/en/animal"]],
    })
    dummy_range_domain = pd.DataFrame({
        "concept": ["/c/en/see"],
        "positive_domain_with_filtered_hypernyms": [["/c/en/animal"]],
        "positive_range_with_filtered_hypernyms": [["/c/en/animal"]],
        "negative_domain_with_filtered_hypernyms": [[]],
        "negative_range_with_filtered_hypernyms": [[]],
        "capable_of": ["/c/en/dog"],
    })
    dummy_pos_domain_range = pd.DataFrame({
        "concept": ["/c/en/see"],
        "positive_domain_with_filtered_hypernyms": [["/c/en/animal"]],
        "positive_range_with_filtered_hypernyms": [["/c/en/animal"]],
    })
    dummy_general_hyper = pd.DataFrame({"Hypernyms": ["/c/en/animal", "/c/en/object"]})
    dummy_general_hier = pd.DataFrame({
        "concept": ["/c/en/animal"],
        "Hypernyms": [["/c/en/object"]],
    })
    dummy_sem_func_preds = pd.DataFrame({
        "concept": ["/c/en/see"],
        "extended_synonyms": [[]],
        "extended_antonyms": [[]],
    })
    dummy_sem_func_preds_hier = pd.DataFrame({
        "concept": ["/c/en/see"],
        "filtered_capable_of_hypernyms": [["/c/en/animal"]],
        "filtered_not_capable_of_hypernyms": [[]],
    })
    dummy_concepts_sem_rel = pd.DataFrame({
        "concept": ["/c/en/dog"],
        "extended_synonyms": [["/c/en/canis_familiaris"]],
    })

    load_registry = {
        "objects_and_attributes_hierarchies3": dummy_oa_hier,
        "range_and_domain_classes_for_general_predicates2": dummy_range_domain,
        "positive_domain_and_range_for_predicates": dummy_pos_domain_range,
        "general_hypernyms_count": dummy_general_hyper,
        "general_hypernyms_hierarchies": dummy_general_hier,
        "semantic_and_functional_relations_general_predicates3": dummy_sem_func_preds,
        "semantic_and_functional_relations_general_predicates_with_hierarchies": dummy_sem_func_preds_hier,
        "concepts_semantically_related_to_objects_and_attributes": dummy_concepts_sem_rel,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect
    mock_load_numberbatch.return_value = {}

    eq_preds_list = ["∀x ∀y (run(x, y) ↔ sprint(x, y))"]
    eq_oa_list = ["∀x (dog(x) ↔ canine(x))"]
    neg_oa_df = pd.DataFrame({"unique_axioms": ["¬dog(x) ∨ ¬cat(x)"]})
    neg_ant_df = pd.DataFrame({"negative_fol_axioms": ["¬run(x,y) ∨ ¬sit(x,y)"]})
    neg_preds_df = pd.DataFrame({"negative_fol_axioms": ["¬walk(x,y) ∨ ¬swim(x,y)"]})
    hyper_df = pd.DataFrame({
        "concept": ["/c/en/dog"],
        "FOL_axioms_list": [["/c/en/dog(z) → /c/en/animal(z)"]],
    })
    dom_range_df = pd.DataFrame({
        "concept": ["/c/en/see"],
        "has_axiom": [True],
        "axiom": ["/c/en/see(x, y) → animal(x)"],
    })
    hyper_ext_df = pd.DataFrame({
        "concept": ["/c/en/dog"],
        "Hypernyms": [["/c/en/animal"]],
        "FOL_ontological_axioms": [["/c/en/dog(z) → /c/en/animal(z)"]],
        "some_col": [["some axiom"]],
        "matching_some_col_count": [1],
    })
    check_neg_df = pd.DataFrame({
        "concept": ["/c/en/see"],
        "neg_col": [["¬run(x,y) ∨ ¬sit(x,y)"]],
    })
    check_eq_df = pd.DataFrame({
        "concept": ["/c/en/see"],
        "eq_col": [["∀x ∀y (run(x, y) ↔ sprint(x, y))"]],
    })

    mock_gen_eq_preds.return_value = eq_preds_list
    mock_gen_eq_oa.return_value = eq_oa_list
    mock_gen_neg_oa.return_value = neg_oa_df
    mock_gen_neg_ant.return_value = neg_ant_df
    mock_gen_neg_preds.return_value = neg_preds_df
    mock_gen_hyper_axioms.return_value = hyper_df
    mock_gen_pos_domain.return_value = dom_range_df
    mock_gen_pos_range.return_value = dom_range_df
    mock_gen_neg_domain.return_value = dom_range_df
    mock_gen_neg_range.return_value = dom_range_df

    hyper_ext_calls = []

    def _hyper_ext_side_effect(df, axiom_list, **kwargs):
        col_name = kwargs.get("axioms_with_hypernyms_column_name", "fallback_col")
        result = df.copy()
        if "FOL_ontological_axioms" not in result.columns:
            result["FOL_ontological_axioms"] = pd.Series([[]] * len(df), dtype="object")
        result[col_name] = result.get(col_name, pd.Series([[]] * len(df), dtype="object"))
        result["matching_" + col_name + "_count"] = result.get(
            "matching_" + col_name + "_count", pd.Series([0] * len(df), dtype="int")
        )
        hyper_ext_calls.append(col_name)
        return result

    mock_gen_hyper_ext.side_effect = _hyper_ext_side_effect

    mock_check_negative.return_value = check_neg_df
    mock_check_equivalence.return_value = check_eq_df

    from scripts.process_fol_axioms import main

    main()

    # 8 load calls + 1 load_numberbatch
    assert mock_load.call_count == 8
    assert mock_load_numberbatch.call_count == 1

    # Generator call counts
    mock_gen_eq_preds.assert_called_once()
    mock_gen_eq_oa.assert_called_once()
    # Thresholds on the active embedding scale are passed to every generator
    assert mock_gen_eq_preds.call_args.kwargs["threshold"] == 0.81
    assert mock_gen_eq_oa.call_args.kwargs["threshold"] == 0.93
    assert mock_gen_neg_oa.call_args.kwargs["similarity_threshold"] == 0.41
    assert mock_gen_neg_preds.call_args.kwargs["similarity_threshold"] == 0.42
    mock_gen_neg_oa.assert_called_once()
    mock_gen_neg_ant.assert_called_once()
    mock_gen_neg_preds.assert_called_once()
    assert mock_gen_hyper_axioms.call_count == 2
    assert mock_gen_pos_domain.call_count == 2
    assert mock_gen_pos_range.call_count == 1
    assert mock_gen_neg_domain.call_count == 2
    assert mock_gen_neg_range.call_count == 1
    # 1 (range) + 5 (loop) = 6 calls
    assert mock_gen_hyper_ext.call_count == 6
    mock_check_negative.assert_called_once()
    mock_check_equivalence.assert_called_once()

    assert mock_dump.call_count == 21
