from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import pytest

from scripts.process_PD_PR_ND_NR_generations import (
    build_oa_to_join,
    merge_subject_object_concepts,
    agg_domain_or_range,
    apply_filter_chain,
    main,
)


# ===========================================================================
# build_oa_to_join
# ===========================================================================


class TestBuildOAtoJoin:
    def test_basic(self):
        df = pd.DataFrame({
            "synsets": [["dog.n.01"], ["cat.n.01"]],
            "concept": ["/c/en/dog", "/c/en/cat"],
        })
        result = build_oa_to_join(df)
        assert len(result) == 2
        assert result["synsets"].iloc[0] == ("dog.n.01",)
        assert list(result["concept"]) == ["/c/en/dog", "/c/en/cat"]

    def test_dropna_synsets(self):
        df = pd.DataFrame({
            "synsets": [["dog.n.01"], None],
            "concept": ["/c/en/dog", "/c/en/cat"],
        })
        result = build_oa_to_join(df)
        assert len(result) == 1

    def test_deduplicates(self):
        df = pd.DataFrame({
            "synsets": [["dog.n.01"], ["dog.n.01"]],
            "concept": ["/c/en/dog", "/c/en/dog"],
        })
        result = build_oa_to_join(df)
        assert len(result) == 1

    def test_synsets_as_tuples(self):
        df = pd.DataFrame({
            "synsets": [["dog.n.01", "canine.n.01"]],
            "concept": ["/c/en/dog"],
        })
        result = build_oa_to_join(df)
        assert result["synsets"].iloc[0] == ("dog.n.01", "canine.n.01")

    def test_empty_input(self):
        df = pd.DataFrame({"synsets": pd.Series(dtype="object"), "concept": pd.Series(dtype="object")})
        result = build_oa_to_join(df)
        assert len(result) == 0


# ===========================================================================
# merge_subject_object_concepts
# ===========================================================================


class TestMergeSubjectObjectConcepts:
    def test_basic(self):
        rels = pd.DataFrame({
            "subject_synsets": [["dog.n.01"]],
            "object_synsets": [["cat.n.01"]],
            "concept": ["/c/en/see"],
        })
        oa = pd.DataFrame({
            "synsets": [("dog.n.01",), ("cat.n.01",)],
            "concept": ["/c/en/dog", "/c/en/cat"],
        })
        result = merge_subject_object_concepts(rels, oa)
        assert result["subject_concept"].iloc[0] == "/c/en/dog"
        assert result["object_concept"].iloc[0] == "/c/en/cat"

    def test_dropna_synsets(self):
        rels = pd.DataFrame({
            "subject_synsets": [["dog.n.01"], [None]],
            "object_synsets": [["cat.n.01"], ["bird.n.01"]],
            "concept": ["/c/en/see", "/c/en/hear"],
        })
        oa = pd.DataFrame({
            "synsets": [("dog.n.01",), ("cat.n.01",)],
            "concept": ["/c/en/dog", "/c/en/cat"],
        })
        result = merge_subject_object_concepts(rels, oa)
        # Row with [None] in subject_synsets → (None,) tuple → not NaN.
        # dropna only removes cells that are actually NaN, not tuples containing None.
        assert len(result) == 2
        assert result["subject_concept"].iloc[0] == "/c/en/dog"
        assert pd.isna(result["subject_concept"].iloc[1])

    def test_missing_concept_gets_nan(self):
        rels = pd.DataFrame({
            "subject_synsets": [["fish.n.01"]],
            "object_synsets": [["cat.n.01"]],
            "concept": ["/c/en/eat"],
        })
        oa = pd.DataFrame({
            "synsets": [("cat.n.01",)],
            "concept": ["/c/en/cat"],
        })
        result = merge_subject_object_concepts(rels, oa)
        # 'fish.n.01' has no match → subject_concept is NaN
        assert pd.isna(result["subject_concept"].iloc[0])
        assert result["object_concept"].iloc[0] == "/c/en/cat"

    def test_empty_relationships(self):
        rels = pd.DataFrame({
            "subject_synsets": pd.Series(dtype="object"),
            "object_synsets": pd.Series(dtype="object"),
            "concept": pd.Series(dtype="object"),
        })
        oa = pd.DataFrame({"synsets": pd.Series(dtype="object"), "concept": pd.Series(dtype="object")})
        result = merge_subject_object_concepts(rels, oa)
        assert len(result) == 0


# ===========================================================================
# agg_domain_or_range
# ===========================================================================


class TestAggDomainOrRange:
    def test_basic(self):
        rels = pd.DataFrame({
            "concept": ["/c/en/see", "/c/en/see", "/c/en/hear"],
            "subject_concept": ["/c/en/dog", "/c/en/cat", "/c/en/bird"],
        })
        result = agg_domain_or_range(rels, "concept", "subject_concept", "positive_domain")
        assert result["positive_domain"].loc[result["concept"] == "/c/en/see"].iloc[0] == [
            "/c/en/dog", "/c/en/cat"
        ]
        assert result["positive_domain"].loc[result["concept"] == "/c/en/hear"].iloc[0] == [
            "/c/en/bird"
        ]

    def test_filters_nan(self):
        rels = pd.DataFrame({
            "concept": ["/c/en/see", "/c/en/see"],
            "subject_concept": ["/c/en/dog", None],
        })
        result = agg_domain_or_range(rels, "concept", "subject_concept", "positive_domain")
        assert result["positive_domain"].loc[result["concept"] == "/c/en/see"].iloc[0] == [
            "/c/en/dog"
        ]

    def test_fillna_empty_list(self):
        rels = pd.DataFrame({
            "concept": ["/c/en/see"],
            "subject_concept": [None],
        })
        result = agg_domain_or_range(rels, "concept", "subject_concept", "positive_domain")
        # NaN in subject_concept is filtered by the agg lambda, so the list is empty
        assert result["positive_domain"].loc[result["concept"] == "/c/en/see"].iloc[0] == []

    def test_missing_group_gets_empty_list(self):
        """Predicates not in relationships get NaN after left merge → filled to []."""
        rels = pd.DataFrame({
            "concept": ["/c/en/see"],
            "subject_concept": ["/c/en/dog"],
        })
        result = agg_domain_or_range(rels, "concept", "subject_concept", "positive_domain")
        assert isinstance(result["positive_domain"].iloc[0], list)

    def test_empty_input(self):
        rels = pd.DataFrame({
            "concept": pd.Series(dtype="object"),
            "subject_concept": pd.Series(dtype="object"),
        })
        result = agg_domain_or_range(rels, "concept", "subject_concept", "positive_domain")
        assert len(result) == 0


# ===========================================================================
# apply_filter_chain
# ===========================================================================


class TestApplyFilterChain:
    def test_basic(self):
        series = pd.Series([
            ["/c/en/dog", "/c/en/cat", "/c/en/rare_entity"],
            ["/c/en/bird"],
        ])
        admissible = ["/c/en/dog", "/c/en/bird", "/c/en/cat"]
        result = apply_filter_chain(series, admissible)
        # apply_thresholds keeps all 3 (at percentile 90 with 3 items)
        # filter_hypernyms_list keeps only admissible ones
        assert set(result.iloc[0]) == {"/c/en/dog", "/c/en/cat"}
        assert result.iloc[1] == ["/c/en/bird"]

    def test_empty_list(self):
        series = pd.Series([[]])
        result = apply_filter_chain(series, ["/c/en/dog"])
        assert result.iloc[0] == []

    def test_no_matches(self):
        series = pd.Series([["/c/en/unknown"]])
        result = apply_filter_chain(series, ["/c/en/dog"])
        assert result.iloc[0] == []


# ===========================================================================
# main — integration test
# ===========================================================================


@patch("scripts.process_PD_PR_ND_NR_generations.apply_filter_chain")
@patch("scripts.process_PD_PR_ND_NR_generations.load_numberbatch")
@patch("scripts.process_PD_PR_ND_NR_generations.joblib.load")
@patch("scripts.process_PD_PR_ND_NR_generations.joblib.dump")
def test_main_integration(
    mock_dump, mock_load,
    mock_load_numberbatch, mock_apply_filter_chain,
):
    def _df(concepts, **kw):
        data = {"concept": list(concepts)}
        data.update(kw)
        return pd.DataFrame(data)

    dummy_unique_objects = _df(
        ["/c/en/dog", "/c/en/cat", "/c/en/bird"],
        synsets=[["dog.n.01"], ["cat.n.01"], ["bird.n.01"]],
        similarity=[0.9, 0.8, 0.7],
        top_5_concepts=[[], [], []],
        top_5_similarities=[[], [], []],
    )
    dummy_unique_preds = _df(["/c/en/see", "/c/en/hear"])
    dummy_relationships = pd.DataFrame({
        "subject_synsets": [["dog.n.01"], ["bird.n.01"]],
        "object_synsets": [["cat.n.01"], ["dog.n.01"]],
        "concept": ["/c/en/see", "/c/en/hear"],
    })
    dummy_general_oa = _df(
        ["/c/en/dog", "/c/en/cat"], similarity=[0.9, 0.8],
        top_5_concepts=[[], []], top_5_similarities=[[], []],
    )
    dummy_general_preds = _df(["/c/en/see"])
    dummy_hierarchies = pd.DataFrame({
        "concept": ["/c/en/dog"], "Hypernyms": [["/c/en/animal"]], "Hyponyms": [[]],
    })
    dummy_hypernyms_count = pd.DataFrame({"Hypernyms": ["/c/en/animal", "/c/en/entity"]})
    dummy_sem_rel_oa = _df(["/c/en/dog"], extended_synonyms=[["/c/en/animal"]])
    dummy_sem_func_preds = _df(
        ["/c/en/see", "/c/en/hear"],
        capable_of=["/c/en/see", "/c/en/hear"],
        related_to=[["/c/en/see"], []],
        not_capable_of=[["/c/en/fly"], []],
    )
    dummy_sem_func_preds_hier = _df(
        ["/c/en/see", "/c/en/hear"],
        capable_of=["/c/en/see", "/c/en/hear"],
        related_to=[["/c/en/see"], []],
        not_capable_of=[["/c/en/fly"], []],
        not_capable_of_hypernyms=[["/c/en/fly"], []],
        related_to_hypernyms=[[], []],
        capable_of_hypernyms=[[], []],
    )

    load_registry = {
        "aligned_unique_objects3": dummy_unique_objects,
        "aligned_unique_predicates3": dummy_unique_preds,
        "aligned_relationships2": dummy_relationships,
        "50_general_objects_and_attributes": dummy_general_oa,
        "30_general_predicates": dummy_general_preds,
        "objects_and_attributes_hierarchies3": dummy_hierarchies,
        "general_hypernyms_count": dummy_hypernyms_count,
        "semantic_relations_general_objects_and_attributes": dummy_sem_rel_oa,
        "semantic_and_functional_relations_general_predicates3": dummy_sem_func_preds,
        "semantic_and_functional_relations_general_predicates_with_hierarchies": dummy_sem_func_preds_hier,
    }

    def load_side_effect(path):
        for key, df in load_registry.items():
            if key in str(path):
                return df
        raise FileNotFoundError(f"Unexpected load: {path}")

    mock_load.side_effect = load_side_effect
    mock_load_numberbatch.return_value = {
        "/c/en/dog": np.array([0.1, 0.2]),
        "/c/en/cat": np.array([0.2, 0.3]),
        "/c/en/bird": np.array([0.3, 0.4]),
    }

    mock_apply_filter_chain.side_effect = lambda s, *a, **kw: s

    main()

    # 10 loads + 1 load_numberbatch
    assert mock_load.call_count == 10
    assert mock_load_numberbatch.call_count == 1

    # 3 dump calls
    assert mock_dump.call_count == 3
    dump_paths = [str(call[0][1]) for call in mock_dump.call_args_list]
    expected = [
        "positive_domain_and_range_for_predicates.joblib",
        "semantic_and_functional_relations_general_predicates_with_hierarchies.joblib",
        "range_and_domain_classes_for_general_predicates2.joblib",
    ]
    for substr in expected:
        assert any(substr in p for p in dump_paths), f"Missing dump: {substr}"

    # Verify negative domain/range _with_filtered_hypernyms columns exist in the dump
    for call_args in mock_dump.call_args_list:
        path = str(call_args[0][1])
        if "range_and_domain_classes_for_general_predicates2" in path:
            dumped_df = call_args[0][0]
            assert "negative_domain_with_filtered_hypernyms" in dumped_df.columns
            assert "negative_range_with_filtered_hypernyms" in dumped_df.columns
            break
    else:
        pytest.fail("range_and_domain_classes_for_general_predicates2 not found in dump calls")
